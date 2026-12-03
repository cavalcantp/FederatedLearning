"""Transactional coordinator domain backed by typed SQLModel records."""

from __future__ import annotations

import json
import time
from enum import StrEnum
from pathlib import Path
from sqlite3 import Connection

from sqlalchemy import Column, UniqueConstraint, event, func, update
from sqlalchemy import Enum as SqlEnum
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.pool import ConnectionPoolEntry
from sqlmodel import Field, Session, SQLModel, create_engine, select

from .config import SITES, Config
from .learning import Strategy, Update, initial_state, model_hash
from .protocol import (
    bind_topic,
    canonical,
    decode,
    envelope,
    pack_tensors,
    unpack_tensors,
    validate_metrics,
)


class RoundPhase(StrEnum):
    CREATED = "CREATED"
    DISPATCHED = "DISPATCHED"
    COLLECTING = "COLLECTING"
    AGGREGATED = "AGGREGATED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class ExperimentRecord(SQLModel, table=True):
    __tablename__ = "experiment"

    id: int = Field(default=1, primary_key=True)
    config: str


class RoundRecord(SQLModel, table=True):
    __tablename__ = "rounds"

    id: int = Field(primary_key=True)
    phase: RoundPhase = Field(
        sa_column=Column(SqlEnum(RoundPhase, native_enum=False), nullable=False)
    )
    input: str
    output: str | None = None
    deadline: float
    started: float


class UpdateRecord(SQLModel, table=True):
    __tablename__ = "updates"
    __table_args__ = (UniqueConstraint("message_id"),)

    round_id: int = Field(primary_key=True)
    client: str = Field(primary_key=True)
    message_id: str
    body: bytes


class EvaluationRecord(SQLModel, table=True):
    __tablename__ = "evaluations"

    round_id: int = Field(primary_key=True)
    client: str = Field(primary_key=True)
    body: bytes


class EventRecord(SQLModel, table=True):
    __tablename__ = "events"

    kind: str = Field(primary_key=True)
    timestamp: float = Field(primary_key=True)


class RoundStore:
    def __init__(self, path: str | Path, config: Config, strategy: Strategy) -> None:
        self.strategy = strategy
        self.config = config
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._engine = create_engine(f"sqlite:///{path}")

        @event.listens_for(self._engine, "connect")
        def configure_sqlite(
            dbapi_connection: Connection, _connection_record: ConnectionPoolEntry
        ) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=FULL")
            cursor.close()

        SQLModel.metadata.create_all(self._engine)
        encoded = canonical(config.to_dict()).decode()
        with Session(self._engine) as session:
            existing = session.get(ExperimentRecord, 1)
            if existing and existing.config != encoded:
                raise ValueError("state belongs to a different configuration; use a new database")
            if existing is None:
                session.add(ExperimentRecord(config=encoded))
                session.commit()

    def event(self, kind: str) -> str:
        with Session(self._engine) as session:
            session.add(EventRecord(kind=kind, timestamp=time.time()))
            session.commit()
        return kind

    def latest(self) -> RoundRecord | None:
        with Session(self._engine) as session:
            return session.exec(select(RoundRecord).order_by(RoundRecord.id.desc())).first()

    def start(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        with Session(self._engine) as session, session.begin():
            previous = session.exec(select(RoundRecord).order_by(RoundRecord.id.desc())).first()
            if previous and previous.phase != RoundPhase.COMPLETED:
                raise ValueError("previous round is not complete")
            round_id = previous.id + 1 if previous else 1
            if round_id > self.config.rounds:
                raise ValueError("experiment is complete")
            state = (
                json.loads(previous.output)
                if previous
                else pack_tensors(initial_state(self.config.seed))
            )
            session.add(
                RoundRecord(
                    id=round_id,
                    phase=RoundPhase.CREATED,
                    input=canonical(state).decode(),
                    deadline=now + self.config.timeout_seconds,
                    started=now,
                )
            )
        return round_id

    def dispatch(self) -> None:
        row = self.latest()
        with Session(self._engine) as session, session.begin():
            session.exec(
                update(RoundRecord)
                .where(RoundRecord.id == row.id, RoundRecord.phase == RoundPhase.CREATED)
                .values(phase=RoundPhase.DISPATCHED)
            )
        with Session(self._engine) as session, session.begin():
            session.exec(
                update(RoundRecord)
                .where(RoundRecord.id == row.id, RoundRecord.phase == RoundPhase.DISPATCHED)
                .values(phase=RoundPhase.COLLECTING)
            )

    def commands(self) -> dict[str, bytes]:
        row = self.latest()
        kind = "evaluate" if row.phase in {RoundPhase.AGGREGATED, RoundPhase.COMPLETED} else "train"
        state = unpack_tensors(json.loads(row.output if kind == "evaluate" else row.input))
        return {
            site: envelope(
                self.config,
                row.id,
                site,
                model_hash(state),
                kind,
                {"tensors": pack_tensors(state)},
            )
            for site in SITES
        }

    def accept(self, raw: bytes, received_topic: str, now: float | None = None) -> str:
        now = time.time() if now is None else now
        try:
            message = decode(raw)
            bind_topic(message, received_topic, "updates")
            row = self.latest()
            if (
                message["experiment_id"] != self.config.experiment_id
                or message["config_id"] != self.config.digest
            ):
                raise ValueError("wrong experiment/config")
            if (
                not row
                or message["round_id"] != row.id
                or row.phase != RoundPhase.COLLECTING
                or now > row.deadline
            ):
                return self.event("stale")
            if message["payload_type"] != "update":
                raise ValueError("wrong payload type")
            if message["model_hash"] != model_hash(unpack_tensors(json.loads(row.input))):
                raise ValueError("wrong model")
            payload = message["payload"]
            unpack_tensors(payload["tensors"])
            if (
                payload["samples"] != int(self.config.samples_per_site * 0.6)
                or type(payload["samples"]) is not int
            ):
                raise ValueError("sample count disagrees with registered synthetic dataset")
            steps = 1 if self.config.algorithm == "fedsgd" else self.config.local_steps
            if type(payload["steps"]) is not int or payload["steps"] != steps:
                raise ValueError("invalid step count")
            if type(payload["examples"]) is not int or payload["examples"] != steps * min(
                self.config.batch_size, payload["samples"]
            ):
                raise ValueError("invalid example count")
            statement = (
                insert(UpdateRecord)
                .values(
                    round_id=row.id,
                    client=message["client_id"],
                    message_id=message["message_id"],
                    body=raw,
                )
                .on_conflict_do_nothing()
            )
            with Session(self._engine) as session, session.begin():
                result = session.exec(statement)
            return self.event("accepted" if result.rowcount else "duplicate")
        except (ValueError, KeyError, TypeError):
            return self.event("invalid")

    def count(self, round_id: int) -> int:
        with Session(self._engine) as session:
            statement = (
                select(func.count())
                .select_from(UpdateRecord)
                .where(UpdateRecord.round_id == round_id)
            )
            return session.exec(statement).one()

    def aggregate(self, now: float | None = None) -> RoundPhase:
        now = time.time() if now is None else now
        row = self.latest()
        if row.phase != RoundPhase.COLLECTING:
            return row.phase
        count = self.count(row.id)
        if count < len(SITES) and now < row.deadline:
            return RoundPhase.COLLECTING
        if count < self.config.min_clients:
            with Session(self._engine) as session, session.begin():
                session.exec(
                    update(RoundRecord)
                    .where(RoundRecord.id == row.id, RoundRecord.phase == RoundPhase.COLLECTING)
                    .values(phase=RoundPhase.FAILED)
                )
            return RoundPhase.FAILED
        state = unpack_tensors(json.loads(row.input))
        updates = []
        with Session(self._engine) as session:
            records = session.exec(
                select(UpdateRecord)
                .where(UpdateRecord.round_id == row.id)
                .order_by(UpdateRecord.client)
            ).all()
        for record in records:
            payload = decode(record.body)["payload"]
            updates.append(
                Update(
                    unpack_tensors(payload["tensors"]),
                    payload["samples"],
                    payload["steps"],
                    payload["examples"],
                )
            )
        output = self.strategy.aggregate(state, updates, self.config)
        with Session(self._engine) as session, session.begin():
            session.exec(
                update(RoundRecord)
                .where(RoundRecord.id == row.id, RoundRecord.phase == RoundPhase.COLLECTING)
                .values(
                    phase=RoundPhase.AGGREGATED,
                    output=canonical(pack_tensors(output)).decode(),
                )
            )
        return RoundPhase.AGGREGATED

    def complete(self) -> None:
        row = self.latest()
        with Session(self._engine) as session, session.begin():
            session.exec(
                update(RoundRecord)
                .where(RoundRecord.id == row.id, RoundRecord.phase == RoundPhase.AGGREGATED)
                .values(phase=RoundPhase.COMPLETED)
            )

    def accept_evaluation(self, raw: bytes, received_topic: str) -> str:
        try:
            message = decode(raw)
            bind_topic(message, received_topic, "metrics")
            row = self.latest()
            if not row or row.phase not in {RoundPhase.AGGREGATED, RoundPhase.COMPLETED}:
                raise ValueError("no committed model")
            expected = (
                self.config.experiment_id,
                self.config.digest,
                row.id,
                model_hash(unpack_tensors(json.loads(row.output))),
                "metrics",
            )
            if (
                tuple(
                    message[key]
                    for key in (
                        "experiment_id",
                        "config_id",
                        "round_id",
                        "model_hash",
                        "payload_type",
                    )
                )
                != expected
            ):
                raise ValueError("wrong evaluation context")
            validate_metrics(message["payload"])
            statement = (
                insert(EvaluationRecord)
                .values(round_id=row.id, client=message["client_id"], body=raw)
                .on_conflict_do_nothing()
            )
            with Session(self._engine) as session, session.begin():
                result = session.exec(statement)
            return self.event("accepted" if result.rowcount else "duplicate")
        except (ValueError, TypeError, KeyError):
            return self.event("invalid")

    def validation_summaries(self, round_id: int) -> dict[str, dict[str, float | int | None]]:
        with Session(self._engine) as session:
            records = session.exec(
                select(UpdateRecord).where(UpdateRecord.round_id == round_id)
            ).all()
        return {record.client: decode(record.body)["payload"]["validation"] for record in records}

    def evaluation_summaries(self, round_id: int) -> dict[str, dict[str, float | int | None]]:
        with Session(self._engine) as session:
            records = session.exec(
                select(EvaluationRecord).where(EvaluationRecord.round_id == round_id)
            ).all()
        return {record.client: decode(record.body)["payload"] for record in records}

    def evaluation_count(self, round_id: int) -> int:
        with Session(self._engine) as session:
            statement = (
                select(func.count())
                .select_from(EvaluationRecord)
                .where(EvaluationRecord.round_id == round_id)
            )
            return session.exec(statement).one()

    def round_history(self) -> list[dict[str, int | float | str]]:
        with Session(self._engine) as session:
            records = session.exec(select(RoundRecord).order_by(RoundRecord.id)).all()
        return [
            {
                "id": record.id,
                "phase": record.phase,
                "deadline": record.deadline,
                "started": record.started,
            }
            for record in records
        ]

    def event_counts(self) -> dict[str, int]:
        with Session(self._engine) as session:
            rows = session.exec(
                select(EventRecord.kind, func.count()).group_by(EventRecord.kind)
            ).all()
        return dict(rows)

    def close(self) -> None:
        self._engine.dispose()
