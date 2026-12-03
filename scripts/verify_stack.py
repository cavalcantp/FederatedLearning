#!/usr/bin/env python3
"""Check final results, MLflow artifacts and live Prometheus targets; save evidence."""

from __future__ import annotations

import argparse
import json
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def get(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-dir", default="runtime/coordinator")
    parser.add_argument("--output", default="reports/compose")
    args = parser.parse_args()
    state = Path(args.state_dir)
    deadline = time.monotonic() + 120
    while not (state / "result.json").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("coordinator did not produce a final result; inspect Compose logs")
        time.sleep(1)
    result = json.loads((state / "result.json").read_text())
    assert len(result["rounds"]) == result["config"]["rounds"]
    assert all(r["phase"] == "COMPLETED" for r in result["rounds"])
    assert len(result["test_metrics"]) == 3 and not result["missing_evaluation_sites"]
    run_id = json.loads((state / "mlflow-run.json").read_text())["run_id"]
    run = get(f"http://localhost:5000/api/2.0/mlflow/runs/get?run_id={run_id}")["run"]
    assert run["info"]["status"] == "FINISHED"
    metrics = {m["key"]: m["value"] for m in run["data"]["metrics"]}
    assert all(f"test_vault{i}.roc_auc" in metrics for i in (1, 2, 3))
    artifacts = get(
        f"http://localhost:5000/api/2.0/mlflow/artifacts/list?run_id={run_id}&path=checkpoints"
    )
    assert len(artifacts["files"]) == result["config"]["rounds"]
    query = urllib.parse.urlencode({"query": 'up{job="federation"}'})
    while True:
        targets = get(f"http://localhost:9090/api/v1/query?{query}")["data"]["result"]
        if len(targets) == 4 and all(target["value"][1] == "1" for target in targets):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("not all four Prometheus targets are up")
        time.sleep(2)
    evidence = {
        "status": "passed",
        "rounds": len(result["rounds"]),
        "evaluated_sites": list(result["test_metrics"]),
        "mlflow_run_id": run_id,
        "mlflow_status": run["info"]["status"],
        "checkpoint_artifacts": [f["path"] for f in artifacts["files"]],
        "prometheus_targets": [t["metric"]["instance"] for t in targets],
        "application_payload_bytes": result["application_payload_bytes"],
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(state / "result.json", output / "result.json")
    (output / "verification.json").write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
