"""Versioned bounded JSON, canonical tensor representation and topic identity binding."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, Self, TypedDict, cast

import torch
from pydantic import Field, model_validator

from .config import Config, ExperimentId, Number, StrictModel
from .learning import State, initial_state, validate

MAX_BYTES = 131072
Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Nonnegative = Annotated[Number, Field(ge=0)]
UnitInterval = Annotated[Number, Field(ge=0, le=1)]


class TensorData(TypedDict):
    dtype: str
    shape: list[int]
    values: list[int | float]


class MessageData(TypedDict):
    version: int
    experiment_id: str
    round_id: int
    client_id: str
    message_id: str
    config_id: str
    model_hash: str
    payload_type: str
    declared_size: int
    payload: dict[str, Any]


class TensorSpec(StrictModel):
    dtype: Literal["float32"]
    shape: list[Annotated[int, Field(ge=0)]]
    values: list[Number]


class Metrics(StrictModel):
    n: int = Field(gt=0)
    roc_auc: UnitInterval | None
    pr_auc: UnitInterval | None
    log_loss: Nonnegative
    brier: UnitInterval


class CommandPayload(StrictModel):
    tensors: dict[str, TensorSpec]


class UpdatePayload(CommandPayload):
    samples: int = Field(gt=0)
    steps: int = Field(gt=0)
    examples: int = Field(gt=0)
    train_seconds: Number = Field(ge=0, lt=86400)
    validation: Metrics


class Envelope(StrictModel):
    # An integer constraint also rejects True and 1.0, unlike Literal[1] alone.
    version: int = Field(ge=1, le=1)
    experiment_id: ExperimentId
    round_id: int = Field(ge=1)
    client_id: Literal["vault1", "vault2", "vault3"]
    message_id: str = Field(min_length=1, max_length=200)
    config_id: Hash
    model_hash: Hash
    payload_type: Literal["train", "update", "evaluate", "metrics"]
    declared_size: int = Field(ge=0)
    payload: dict[str, Any]

    @model_validator(mode="after")
    def validate_payload(self) -> Self:
        if self.declared_size != len(canonical(self.payload)):
            raise ValueError("incorrect declared size")
        schema = {
            "train": CommandPayload,
            "evaluate": CommandPayload,
            "update": UpdatePayload,
            "metrics": Metrics,
        }[self.payload_type]
        schema.model_validate(self.payload)
        return self


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def pack_tensors(state: State) -> dict[str, TensorData]:
    validate(state, initial_state())
    return {
        key: {"dtype": "float32", "shape": list(t.shape), "values": t.flatten().tolist()}
        for key, t in state.items()
    }


def unpack_tensors(value: object) -> State:
    reference = initial_state()
    if not isinstance(value, dict) or value.keys() != reference.keys():
        raise ValueError("invalid tensor names")
    result = {}
    for key, spec in value.items():
        spec = TensorSpec.model_validate(spec)
        if spec.shape != list(reference[key].shape):
            raise ValueError("invalid tensor shape/dtype")
        values = spec.values
        if len(values) != reference[key].numel():
            raise ValueError("invalid tensor length")
        result[key] = torch.tensor(values, dtype=torch.float32).reshape(reference[key].shape)
    validate(result, reference)
    return result


def envelope(
    config: Config, round_id: int, site: str, model_hash: str, kind: str, payload: dict[str, Any]
) -> bytes:
    message = {
        "version": 1,
        "experiment_id": config.experiment_id,
        "round_id": round_id,
        "client_id": site,
        "message_id": f"{config.experiment_id}:{round_id}:{site}:{kind}",
        "config_id": config.digest,
        "model_hash": model_hash,
        "payload_type": kind,
        "declared_size": len(canonical(payload)),
        "payload": payload,
    }
    encoded = canonical(Envelope.model_validate(message).model_dump())
    if len(encoded) > MAX_BYTES:
        raise ValueError("message too large")
    return encoded


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def decode(raw: bytes) -> MessageData:
    if len(raw) > MAX_BYTES:
        raise ValueError("message too large")
    try:
        message = json.loads(
            raw,
            object_pairs_hook=_unique,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")),
        )
        return cast(MessageData, Envelope.model_validate(message).model_dump())
    except (TypeError, KeyError, UnicodeError, RecursionError, OverflowError) as exc:
        raise ValueError("malformed message") from exc


def topic(config: Config, site: str, channel: str) -> str:
    return f"experiments/{config.experiment_id}/clients/{site}/{channel}"


def bind_topic(message: MessageData, received_topic: str, channel: str) -> None:
    expected = f"experiments/{message['experiment_id']}/clients/{message['client_id']}/{channel}"
    if received_topic != expected:
        raise ValueError("topic identity mismatch")


def validate_metrics(metrics: object) -> None:
    Metrics.model_validate(metrics)
