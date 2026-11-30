"""Application-level tests use a deterministic in-memory transport adapter."""

from collections import deque
import json
from types import SimpleNamespace
import pytest
from fedtoy import runtime
from fedtoy.learning import FedAvg
from fedtoy.config import Config
from fedtoy.data import generate, save
from fedtoy.vault import DataVault
from fedtoy.protocol import decode, topic
from fedtoy.state import RoundStore


def test_coordinator_runs_and_resumes_without_reaggregation(tmp_path, monkeypatch):
    config = Config(rounds=2)
    vaults = {
        site: DataVault(site, config, splits, FedAvg()) for site, splits in generate(config).items()
    }

    class InMemoryTransport:
        def __init__(self, *args):
            self.queue = deque()

        def start(self):
            pass

        def publish(self, received_topic, raw):
            message = decode(raw)
            site = message["client_id"]
            response = vaults[site].handle(raw, received_topic)
            channel = "updates" if message["payload_type"] == "train" else "metrics"
            self.queue.append((topic(config, site, channel), response))

        def receive(self):
            return self.queue.popleft() if self.queue else None

        def close(self):
            pass

    monkeypatch.setattr(runtime, "MQTTTransport", InMemoryTransport)
    args = SimpleNamespace(
        metrics_port=0,
        state=tmp_path / "state.db",
        tracking_uri="",
        host="unused",
        port=8883,
        certs="unused",
        serve=False,
    )
    runtime.coordinator(config, args)
    result = json.loads((tmp_path / "result.json").read_text())
    assert len(result["test_metrics"]) == 3
    with RoundStore(args.state, config, FedAvg()).db as db:
        checkpoint = db.execute("SELECT output FROM rounds WHERE id=2").fetchone()[0]
    runtime.coordinator(config, args)
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["events"]["recovery"] == 1
    with RoundStore(args.state, config, FedAvg()).db as db:
        assert db.execute("SELECT output FROM rounds WHERE id=2").fetchone()[0] == checkpoint


def test_coordinator_failed_state_is_explicit(tmp_path, monkeypatch):
    config = Config()
    store = RoundStore(tmp_path / "state.db", config, FedAvg())
    store.start(now=1)
    store.dispatch()
    store.aggregate(now=100)
    store.close()

    class NullTransport:
        def __init__(self, *args):
            pass

        def start(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(runtime, "MQTTTransport", NullTransport)
    args = SimpleNamespace(
        metrics_port=0,
        state=tmp_path / "state.db",
        tracking_uri="",
        host="unused",
        port=8883,
        certs="unused",
        serve=False,
    )
    with pytest.raises(RuntimeError, match="minimum participation"):
        runtime.coordinator(config, args)


@pytest.mark.parametrize("fault", ["none", "duplicate", "stale", "slow", "disconnect"])
def test_vault_runtime_and_faults(tmp_path, monkeypatch, fault):
    config = Config(rounds=2)
    save(generate(config), tmp_path, config)
    store = RoundStore(tmp_path / "state.db", config, FedAvg())
    store.start()
    store.dispatch()
    command = store.commands()["vault1"]
    messages = deque(
        [
            (topic(config, "vault1", "commands"), command),
            (topic(config, "vault1", "commands"), b"bad"),
        ]
    )
    sent = []

    class InMemoryTransport:
        def __init__(self, *args):
            pass

        def start(self):
            pass

        def close(self):
            pass

        def receive(self):
            if messages:
                return messages.popleft()
            raise KeyboardInterrupt

        def publish(self, target, raw):
            sent.append(raw)

    monkeypatch.setattr(runtime, "MQTTTransport", InMemoryTransport)
    monkeypatch.setattr(runtime.time, "sleep", lambda seconds: None)
    args = SimpleNamespace(
        site="vault1",
        data=tmp_path / "vault1",
        metrics_port=0,
        host="unused",
        port=8883,
        certs="unused",
        fault=fault,
    )
    with pytest.raises(KeyboardInterrupt):
        runtime.vault(config, args)
    assert len(sent) == (2 if fault == "duplicate" else 1)
    store.close()
