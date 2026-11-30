"""Transactional coordinator domain. Model and committed round share one SQLite row."""

import json
from pathlib import Path
import sqlite3
import time
from .config import SITES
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


class RoundStore:
    def __init__(self, path, config, strategy: Strategy):
        self.strategy = strategy
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS experiment (id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS rounds (id INTEGER PRIMARY KEY, phase TEXT NOT NULL,
                input TEXT NOT NULL, output TEXT, deadline REAL NOT NULL, started REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS updates (round_id INTEGER NOT NULL, client TEXT NOT NULL,
                message_id TEXT NOT NULL UNIQUE, body BLOB NOT NULL, PRIMARY KEY(round_id,client));
            CREATE TABLE IF NOT EXISTS evaluations (round_id INTEGER NOT NULL, client TEXT NOT NULL,
                body BLOB NOT NULL, PRIMARY KEY(round_id,client));
            CREATE TABLE IF NOT EXISTS events (kind TEXT NOT NULL, timestamp REAL NOT NULL);
        """)
        encoded = canonical(config.to_dict()).decode()
        row = self.db.execute("SELECT config FROM experiment WHERE id=1").fetchone()
        if row and row[0] != encoded:
            raise ValueError("state belongs to a different configuration; use a new database")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO experiment VALUES(1,?)", (encoded,))

    def event(self, kind):
        with self.db:
            self.db.execute("INSERT INTO events VALUES(?,?)", (kind, time.time()))
        return kind

    def latest(self):
        self.db.row_factory = sqlite3.Row
        return self.db.execute("SELECT * FROM rounds ORDER BY id DESC LIMIT 1").fetchone()

    def start(self, now=None):
        now = time.time() if now is None else now
        previous = self.latest()
        if previous and previous["phase"] != "COMPLETED":
            raise ValueError("previous round is not complete")
        round_id = previous["id"] + 1 if previous else 1
        if round_id > self.config.rounds:
            raise ValueError("experiment is complete")
        state = (
            json.loads(previous["output"])
            if previous
            else pack_tensors(initial_state(self.config.seed))
        )
        with self.db:
            self.db.execute(
                "INSERT INTO rounds VALUES(?, 'CREATED', ?, NULL, ?, ?)",
                (round_id, canonical(state).decode(), now + self.config.timeout_seconds, now),
            )
        return round_id

    def dispatch(self):
        row = self.latest()
        with self.db:
            self.db.execute(
                "UPDATE rounds SET phase='DISPATCHED' WHERE id=? AND phase='CREATED'", (row["id"],)
            )
        with self.db:
            self.db.execute(
                "UPDATE rounds SET phase='COLLECTING' WHERE id=? AND phase='DISPATCHED'",
                (row["id"],),
            )

    def commands(self):
        row = self.latest()
        kind = "evaluate" if row["phase"] in {"AGGREGATED", "COMPLETED"} else "train"
        state = unpack_tensors(json.loads(row["output"] if kind == "evaluate" else row["input"]))
        return {
            site: envelope(
                self.config,
                row["id"],
                site,
                model_hash(state),
                kind,
                {"tensors": pack_tensors(state)},
            )
            for site in SITES
        }

    def accept(self, raw, received_topic, now=None):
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
                or message["round_id"] != row["id"]
                or row["phase"] != "COLLECTING"
                or now > row["deadline"]
            ):
                return self.event("stale")
            if message["payload_type"] != "update":
                raise ValueError("wrong payload type")
            if message["model_hash"] != model_hash(unpack_tensors(json.loads(row["input"]))):
                raise ValueError("wrong model")
            payload = message["payload"]
            if set(payload) != {
                "tensors",
                "samples",
                "steps",
                "examples",
                "train_seconds",
                "validation",
            }:
                raise ValueError("invalid update fields")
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
            if (
                type(payload["train_seconds"]) not in (int, float)
                or not 0 <= payload["train_seconds"] < 86400
            ):
                raise ValueError("invalid duration")
            validate_metrics(payload["validation"])
            with self.db:
                cursor = self.db.execute(
                    "INSERT OR IGNORE INTO updates VALUES(?,?,?,?)",
                    (row["id"], message["client_id"], message["message_id"], raw),
                )
            return self.event("accepted" if cursor.rowcount else "duplicate")
        except (ValueError, KeyError, TypeError):
            return self.event("invalid")

    def count(self, round_id):
        return self.db.execute(
            "SELECT COUNT(*) FROM updates WHERE round_id=?", (round_id,)
        ).fetchone()[0]

    def aggregate(self, now=None):
        now = time.time() if now is None else now
        row = self.latest()
        if row["phase"] != "COLLECTING":
            return row["phase"]
        count = self.count(row["id"])
        if count < len(SITES) and now < row["deadline"]:
            return "COLLECTING"
        if count < self.config.min_clients:
            with self.db:
                self.db.execute("UPDATE rounds SET phase='FAILED' WHERE id=?", (row["id"],))
            return "FAILED"
        state = unpack_tensors(json.loads(row["input"]))
        updates = []
        for (raw,) in self.db.execute(
            "SELECT body FROM updates WHERE round_id=? ORDER BY client", (row["id"],)
        ):
            payload = decode(raw)["payload"]
            updates.append(
                Update(
                    unpack_tensors(payload["tensors"]),
                    payload["samples"],
                    payload["steps"],
                    payload["examples"],
                )
            )
        output = self.strategy.aggregate(state, updates, self.config)
        # A crash before commit rolls back BOTH checkpoint and transition; after commit
        # recovery sees AGGREGATED and cannot apply this round again.
        with self.db:
            self.db.execute(
                "UPDATE rounds SET phase='AGGREGATED', output=? WHERE id=? AND phase='COLLECTING'",
                (canonical(pack_tensors(output)).decode(), row["id"]),
            )
        return "AGGREGATED"

    def complete(self):
        with self.db:
            self.db.execute(
                "UPDATE rounds SET phase='COMPLETED' WHERE id=? AND phase='AGGREGATED'",
                (self.latest()["id"],),
            )

    def accept_evaluation(self, raw, received_topic):
        try:
            message = decode(raw)
            bind_topic(message, received_topic, "metrics")
            row = self.latest()
            if not row or row["phase"] not in {"AGGREGATED", "COMPLETED"}:
                raise ValueError("no committed model")
            expected = (
                self.config.experiment_id,
                self.config.digest,
                row["id"],
                model_hash(unpack_tensors(json.loads(row["output"]))),
                "metrics",
            )
            if (
                tuple(
                    message[k]
                    for k in (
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
            with self.db:
                cursor = self.db.execute(
                    "INSERT OR IGNORE INTO evaluations VALUES(?,?,?)",
                    (row["id"], message["client_id"], raw),
                )
            return self.event("accepted" if cursor.rowcount else "duplicate")
        except (ValueError, TypeError, KeyError):
            return self.event("invalid")

    def close(self):
        self.db.close()
