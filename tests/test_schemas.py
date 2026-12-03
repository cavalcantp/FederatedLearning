"""Boundary validation and compatibility with persisted pre-Pydantic data."""

import json

import pytest
from pydantic import ValidationError

from fedtoy.config import Config
from fedtoy.data import DatasetManifest
from fedtoy.protocol import canonical, decode, envelope, unpack_tensors, pack_tensors
from fedtoy.learning import initial_state


@pytest.mark.parametrize(
    "changes,digest",
    [
        ({}, "85890a6cc5ccf9b27a78f3d6a516cc05aea20ccc4e1071c1a30df798bd7294a7"),
        (
            {"mu": 0, "timeout_seconds": 10},
            "b438ccc56fd46a29b042e6c71232cd20c68bac778657ea9e934b3e3386ed69f3",
        ),
    ],
)
def test_legacy_config_hash_and_file_roundtrip(changes, digest, tmp_path):
    config = Config(**changes)
    assert config.digest == digest
    path = tmp_path / "config.json"
    path.write_text(config.model_dump_json())
    assert Config.read(path).digest == digest
    with pytest.raises(ValidationError):
        config.seed = 8
    with pytest.raises(ValidationError):
        config.with_updates(rounds=0)
    assert config.with_updates(seed=8).seed == 8
    assert config.seed == 7


@pytest.mark.parametrize(
    "changes",
    [
        {"rounds": "5"},
        {"rounds": 5.0},
        {"mu": True},
        {"unknown": 1},
        {"learning_rate": float("inf")},
        {"experiment_id": "demo\n"},
    ],
)
def test_config_rejects_coercion_and_unknown_fields(changes):
    with pytest.raises(ValidationError):
        Config(**changes)


@pytest.fixture
def metrics_message():
    payload = {"n": 2, "roc_auc": None, "pr_auc": 1, "log_loss": 0.5, "brier": 0}
    return {
        "version": 1,
        "experiment_id": "demo",
        "round_id": 1,
        "client_id": "vault1",
        "message_id": "demo:1:vault1:metrics",
        "config_id": Config().digest,
        "model_hash": "a" * 64,
        "payload_type": "metrics",
        "declared_size": len(canonical(payload)),
        "payload": payload,
    }


def test_legacy_wire_bytes(metrics_message):
    expected = canonical(metrics_message)
    assert (
        envelope(Config(), 1, "vault1", "a" * 64, "metrics", metrics_message["payload"]) == expected
    )
    assert canonical(decode(expected)) == expected
    # Noncanonical input whitespace/key ordering remains accepted.
    assert decode(json.dumps(metrics_message).encode()) == metrics_message


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", True),
        ("version", 1.0),
        ("round_id", "1"),
        ("declared_size", True),
        ("extra", 1),
        ("model_hash", "a" * 64 + "\n"),
        ("payload_type", "train"),
    ],
)
def test_envelope_rejects_invalid_fields(metrics_message, field, value):
    metrics_message[field] = value
    with pytest.raises(ValueError):
        decode(canonical(metrics_message))


@pytest.mark.parametrize(
    "field,value",
    [("n", True), ("n", "2"), ("brier", 2), ("log_loss", -1), ("roc_auc", True), ("extra", 1)],
)
def test_metrics_rejected_at_decode(metrics_message, field, value):
    metrics_message["payload"][field] = value
    metrics_message["declared_size"] = len(canonical(metrics_message["payload"]))
    with pytest.raises(ValueError):
        decode(canonical(metrics_message))


@pytest.mark.parametrize("replacement", ['"n":2,"n":2', '"n":NaN', '"n":Infinity'])
def test_nested_duplicate_and_nonfinite_json(metrics_message, replacement):
    raw = canonical(metrics_message).replace(b'"n":2', replacement.encode())
    with pytest.raises(ValueError):
        decode(raw)


@pytest.mark.parametrize("value", [True, "1", float("inf"), 1e100])
def test_tensor_values_reject_coercion_and_float32_overflow(value):
    tensors = pack_tensors(initial_state())
    tensors["0.weight"]["values"][0] = value
    with pytest.raises(ValueError):
        unpack_tensors(tensors)


def test_manifest_schema():
    manifest = DatasetManifest(seed=7, partition="iid", samples_per_site=300)
    assert DatasetManifest.model_validate_json(manifest.model_dump_json()) == manifest
    for changes in ({"seed": "7"}, {"preprocessing": "other"}, {"unknown": 1}):
        with pytest.raises(ValidationError):
            DatasetManifest.model_validate({**manifest.model_dump(), **changes})
