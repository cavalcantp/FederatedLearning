from dataclasses import replace
import sqlite3
import pytest
from sqlalchemy.exc import IntegrityError
from fedtoy.config import Config, SITES
from fedtoy.data import generate
from fedtoy.vault import DataVault
from fedtoy.protocol import canonical, decode, pack_tensors, unpack_tensors, topic, MAX_BYTES
from fedtoy.learning import FedAvg, initial_state
from fedtoy.state import RoundStore


@pytest.fixture
def federation(tmp_path):
    config = Config(rounds=2, timeout_seconds=10)
    store = RoundStore(tmp_path / "state.db", config, FedAvg())
    vaults = {s: DataVault(s, config, splits, FedAvg()) for s, splits in generate(config).items()}
    store.start(now=100)
    store.dispatch()
    yield config, store, vaults
    store.close()


def reply(config, store, vaults, site):
    return vaults[site].handle(store.commands()[site], topic(config, site, "commands"))


def test_recovery_and_exactly_one_commit(federation, tmp_path):
    config, store, vaults = federation
    raw = reply(config, store, vaults, SITES[0])
    assert store.accept(raw, topic(config, SITES[0], "updates"), now=101) == "accepted"
    assert store.accept(raw, topic(config, SITES[0], "updates"), now=102) == "duplicate"
    recovered = RoundStore(tmp_path / "state.db", config, FedAvg())
    assert recovered.count(1) == 1
    raw2 = reply(config, recovered, vaults, SITES[1])
    assert recovered.accept(raw2, topic(config, SITES[1], "updates"), now=103) == "accepted"
    assert recovered.aggregate(now=105) == "COLLECTING"
    assert recovered.aggregate(now=111) == "AGGREGATED"
    checkpoint = recovered.latest().output
    recovered.close()
    recovered = RoundStore(tmp_path / "state.db", config, FedAvg())
    assert recovered.aggregate(now=112) == "AGGREGATED"
    assert recovered.latest().output == checkpoint
    assert recovered.accept(raw, topic(config, SITES[0], "updates"), now=112) == "stale"
    recovered.complete()
    recovered.start(now=120)
    recovered.dispatch()
    assert recovered.accept(raw, topic(config, SITES[0], "updates"), now=121) == "stale"
    # Previously unavailable vault can participate in subsequent work.
    raw3 = reply(config, recovered, vaults, SITES[2])
    assert recovered.accept(raw3, topic(config, SITES[2], "updates"), now=121) == "accepted"
    recovered.close()


def test_timeout_failure_and_configuration_binding(federation, tmp_path):
    config, store, vaults = federation
    assert store.aggregate(now=111) == "FAILED"
    with pytest.raises(ValueError, match="not complete"):
        store.start(now=112)
    with pytest.raises(ValueError, match="different configuration"):
        RoundStore(tmp_path / "state.db", replace(config, seed=8), FedAvg())


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_hash", "0" * 64),
        ("experiment_id", "other"),
        ("config_id", "0" * 64),
        ("payload_type", "train"),
        ("client_id", "vault2"),
    ],
)
def test_reject_wrong_context(federation, field, value):
    config, store, vaults = federation
    message = decode(reply(config, store, vaults, SITES[0]))
    message[field] = value
    assert (
        store.accept(canonical(message), topic(config, SITES[0], "updates"), now=101) == "invalid"
    )
    assert store.count(1) == 0


@pytest.mark.parametrize(
    "field,value",
    [("samples", -1), ("steps", 55), ("examples", 2), ("train_seconds", -1), ("validation", {})],
)
def test_reject_malformed_update(federation, field, value):
    config, store, vaults = federation
    message = decode(reply(config, store, vaults, SITES[0]))
    message["payload"][field] = value
    message["declared_size"] = len(canonical(message["payload"]))
    assert (
        store.accept(canonical(message), topic(config, SITES[0], "updates"), now=101) == "invalid"
    )


def test_evaluations_and_vault_idempotency(federation):
    config, store, vaults = federation
    for site in SITES:
        raw = reply(config, store, vaults, site)
        assert raw == reply(config, store, vaults, site)
        store.accept(raw, topic(config, site, "updates"), now=101)
    assert store.aggregate(now=102) == "AGGREGATED"
    for site in SITES:
        raw = reply(config, store, vaults, site)
        assert store.accept_evaluation(raw, topic(config, site, "metrics")) == "accepted"
        assert store.accept_evaluation(raw, topic(config, site, "metrics")) == "duplicate"
    assert store.accept_evaluation(raw, topic(config, "vault1", "metrics")) == "invalid"


@pytest.mark.parametrize(
    "raw", [b"{", b"[]", b'{"x":1,"x":2}', b'{"x":NaN}', b"x" * (MAX_BYTES + 1)]
)
def test_bad_envelopes(raw):
    with pytest.raises(ValueError):
        decode(raw)


def test_tensor_schema_and_envelope_size(federation):
    config, store, vaults = federation
    tensors = pack_tensors(initial_state())
    for key in tensors:
        tensors[key]["values"][0] = float("inf")
        break
    with pytest.raises(ValueError):
        unpack_tensors(tensors)
    message = decode(reply(config, store, vaults, SITES[0]))
    message["declared_size"] += 1
    with pytest.raises(ValueError):
        decode(canonical(message))
    with pytest.raises(ValueError):
        vaults[SITES[1]].handle(store.commands()[SITES[0]], topic(config, SITES[0], "commands"))


def test_checkpoint_transition_rolls_back_together(federation, tmp_path):
    config, store, vaults = federation
    for site in SITES:
        store.accept(reply(config, store, vaults, site), topic(config, site, "updates"), now=101)
    connection = sqlite3.connect(tmp_path / "state.db")
    connection.execute("""CREATE TRIGGER abort_checkpoint BEFORE UPDATE OF output ON rounds
                        BEGIN SELECT RAISE(ABORT, 'injected storage failure'); END""")
    connection.commit()
    with pytest.raises(IntegrityError, match="injected"):
        store.aggregate(now=102)
    assert store.latest().phase == "COLLECTING"
    assert store.latest().output is None
    connection.execute("DROP TRIGGER abort_checkpoint")
    connection.commit()
    connection.close()
    assert store.aggregate(now=103) == "AGGREGATED"
    assert store.latest().output is not None
