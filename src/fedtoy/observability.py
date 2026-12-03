"""Bounded-label process metrics and an optional MLflow tracking adapter."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, start_http_server

from .config import Config
from .protocol import TensorData
from .provenance import code_revision, source_hash


class Metrics:
    def __init__(self, port: int | None = None) -> None:
        self.registry = CollectorRegistry()
        args = {"registry": self.registry}
        self.messages = Counter(
            "fedtoy_messages", "Application message decisions", ["outcome"], **args
        )
        self.bytes = Counter(
            "fedtoy_payload_bytes", "JSON application bytes (not wire bytes)", ["direction"], **args
        )
        self.rounds = Counter("fedtoy_rounds", "Round outcomes", ["outcome"], **args)
        self.round_duration = Histogram(
            "fedtoy_round_duration_seconds", "Time from dispatch to decision", **args
        )
        self.training = Histogram("fedtoy_training_seconds", "Local training durations", **args)
        self.participants = Gauge(
            "fedtoy_participants", "Accepted participants in latest round", **args
        )
        self.missing = Gauge("fedtoy_missing_clients", "Missing clients in latest round", **args)
        self.timed_out = Counter(
            "fedtoy_timed_out_clients", "Clients missing at round timeout", **args
        )
        self.connected = Gauge("fedtoy_connected", "Broker connection state", **args)
        self.recoveries = Counter("fedtoy_recoveries", "Coordinator state recovery events", **args)
        if port:
            start_http_server(port, registry=self.registry)


class Tracker:
    def __init__(self, config: Config, uri: str | None, directory: str | Path) -> None:
        self.client = None
        if not uri:
            return
        from mlflow import MlflowClient, set_tracking_uri

        # MLflow 3.6's mlflow-artifacts resolver also consults the process tracking URI.
        set_tracking_uri(uri)
        self.client = MlflowClient(tracking_uri=uri)
        experiment = self.client.get_experiment_by_name("fedtoy")
        experiment_id = (
            experiment.experiment_id if experiment else self.client.create_experiment("fedtoy")
        )
        run_file = Path(directory) / "mlflow-run.json"
        if run_file.exists():
            saved = json.loads(run_file.read_text())
            if saved["config_id"] != config.digest:
                raise ValueError("tracking directory belongs to another configuration")
            self.run_id = saved["run_id"]
        else:
            run = self.client.create_run(
                experiment_id, tags={"mlflow.runName": config.experiment_id}
            )
            self.run_id = run.info.run_id
            run_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = run_file.with_suffix(".tmp")
            temporary.write_text(json.dumps({"config_id": config.digest, "run_id": self.run_id}))
            temporary.replace(run_file)
        # These writes are idempotent, including recovery after partial tracking setup.
        for key, value in config.to_dict().items():
            self.client.log_param(self.run_id, key, value)
        self.client.set_tag(self.run_id, "code_revision", code_revision())
        self.client.set_tag(self.run_id, "source_sha256", source_hash())
        self.client.set_tag(self.run_id, "preprocessing", "clip[-5,5]/5; no fitted statistics")

    def checkpoint(
        self,
        round_id: int,
        tensors: dict[str, TensorData],
        summaries: dict[str, dict[str, float | int | None]],
    ) -> None:
        if self.client is None:
            return
        for site, metrics in summaries.items():
            for key, value in metrics.items():
                if value is not None:
                    self.client.log_metric(self.run_id, f"{site}.{key}", value, step=round_id)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"round-{round_id}.json"
            path.write_text(json.dumps(tensors, allow_nan=False))
            self.client.log_artifact(self.run_id, str(path), "checkpoints")

    def finish(self, success: bool = True) -> None:
        if self.client:
            self.client.set_terminated(self.run_id, "FINISHED" if success else "FAILED")
