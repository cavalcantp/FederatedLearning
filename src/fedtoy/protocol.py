"""Versioned bounded JSON, canonical tensor representation and topic identity binding."""

import json
import math
import re
import torch
from .config import SITES
from .learning import initial_state, validate

MAX_BYTES = 131072
FIELDS = {
    "version",
    "experiment_id",
    "round_id",
    "client_id",
    "message_id",
    "config_id",
    "model_hash",
    "payload_type",
    "declared_size",
    "payload",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def pack_tensors(state):
    validate(state, initial_state())
    return {
        key: {"dtype": "float32", "shape": list(t.shape), "values": t.flatten().tolist()}
        for key, t in state.items()
    }


def unpack_tensors(value):
    reference = initial_state()
    if not isinstance(value, dict) or value.keys() != reference.keys():
        raise ValueError("invalid tensor names")
    result = {}
    for key, spec in value.items():
        if not isinstance(spec, dict) or set(spec) != {"dtype", "shape", "values"}:
            raise ValueError("invalid tensor schema")
        if spec["dtype"] != "float32" or spec["shape"] != list(reference[key].shape):
            raise ValueError("invalid tensor shape/dtype")
        values = spec["values"]
        if not isinstance(values, list) or len(values) != reference[key].numel():
            raise ValueError("invalid tensor length")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            raise ValueError("invalid tensor value")
        result[key] = torch.tensor(values, dtype=torch.float32).reshape(reference[key].shape)
    validate(result, reference)
    return result


def envelope(config, round_id, site, model_hash, kind, payload):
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
    encoded = canonical(message)
    if len(encoded) > MAX_BYTES:
        raise ValueError("message too large")
    return encoded


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def decode(raw):
    if len(raw) > MAX_BYTES:
        raise ValueError("message too large")
    try:
        message = json.loads(
            raw,
            object_pairs_hook=_unique,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")),
        )
        if not isinstance(message, dict) or set(message) != FIELDS:
            raise ValueError("invalid envelope fields")
        if type(message["version"]) is not int or message["version"] != 1:
            raise ValueError("unsupported version")
        if type(message["round_id"]) is not int or message["round_id"] < 1:
            raise ValueError("invalid round")
        if message["client_id"] not in SITES:
            raise ValueError("invalid client")
        if not isinstance(message["experiment_id"], str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,64}", message["experiment_id"]
        ):
            raise ValueError("invalid experiment")
        if not isinstance(message["message_id"], str) or not 1 <= len(message["message_id"]) <= 200:
            raise ValueError("invalid message ID")
        for key in ("config_id", "model_hash"):
            if not isinstance(message[key], str) or not re.fullmatch(r"[0-9a-f]{64}", message[key]):
                raise ValueError("invalid hash")
        if message["payload_type"] not in {"train", "update", "evaluate", "metrics"}:
            raise ValueError("invalid payload type")
        if type(message["declared_size"]) is not int or message["declared_size"] != len(
            canonical(message["payload"])
        ):
            raise ValueError("incorrect declared size")
        if not isinstance(message["payload"], dict):
            raise ValueError("payload must be object")
        return message
    except (TypeError, KeyError, UnicodeError, RecursionError, OverflowError) as exc:
        raise ValueError("malformed message") from exc


def topic(config, site, channel):
    return f"experiments/{config.experiment_id}/clients/{site}/{channel}"


def bind_topic(message, received_topic, channel):
    expected = f"experiments/{message['experiment_id']}/clients/{message['client_id']}/{channel}"
    if received_topic != expected:
        raise ValueError("topic identity mismatch")


def validate_metrics(metrics):
    if not isinstance(metrics, dict) or set(metrics) != {
        "n",
        "roc_auc",
        "pr_auc",
        "log_loss",
        "brier",
    }:
        raise ValueError("invalid evaluation schema")
    if type(metrics["n"]) is not int or metrics["n"] <= 0:
        raise ValueError("invalid evaluation size")
    for key in ("roc_auc", "pr_auc", "log_loss", "brier"):
        value = metrics[key]
        if value is None and key in {"roc_auc", "pr_auc"}:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid evaluation value")
        if key != "log_loss" and value > 1:
            raise ValueError("metric out of range")
