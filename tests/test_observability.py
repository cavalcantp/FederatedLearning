from prometheus_client import generate_latest
from fedtoy.observability import Metrics, Tracker
from fedtoy.config import Config
from fedtoy.learning import initial_state
from fedtoy.protocol import pack_tensors


def test_metrics_are_exposed_without_experiment_labels():
    metrics = Metrics()
    metrics.messages.labels("duplicate").inc()
    metrics.bytes.labels("sent").inc(123)
    metrics.recoveries.inc()
    rendered = generate_latest(metrics.registry).decode()
    assert 'fedtoy_messages_total{outcome="duplicate"} 1.0' in rendered
    assert 'fedtoy_payload_bytes_total{direction="sent"} 123.0' in rendered
    assert "experiment_id" not in rendered


def test_mlflow_checkpoint_and_resume(tmp_path):
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    config = Config()
    tracker = Tracker(config, uri, tmp_path / "state")
    tracker.checkpoint(
        1, pack_tensors(initial_state()), {"hospital1": {"roc_auc": 0.75, "pr_auc": None}}
    )
    resumed = Tracker(config, uri, tmp_path / "state")
    assert resumed.run_id == tracker.run_id
    run = resumed.client.get_run(resumed.run_id)
    assert run.data.params["seed"] == "7"
    assert run.data.metrics["hospital1.roc_auc"] == 0.75
    resumed.finish()
    assert resumed.client.get_run(resumed.run_id).info.status == "FINISHED"
