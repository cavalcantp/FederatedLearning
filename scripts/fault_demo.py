#!/usr/bin/env python3
"""Run real MQTT application processes against the Compose broker; save fault evidence."""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fedtoy.config import SITES, Config
from fedtoy.data import generate, save
from fedtoy.learning import model_hash
from fedtoy.protocol import unpack_tensors

ROOT = Path(__file__).resolve().parents[1]


def wait_until(predicate: Callable[[], object], seconds: float = 30) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.1)
    raise TimeoutError("fault scenario condition not reached")


def run(scenario: str, root: Path) -> dict[str, Any]:
    directory = root / scenario
    directory.mkdir(parents=True, exist_ok=False)
    config = Config(experiment_id=f"fault-{scenario}", rounds=3, timeout_seconds=5)
    (directory / "config.json").write_text(json.dumps(config.to_dict()))
    save(generate(config), directory / "data", config)
    processes, files = [], []
    prefix = [sys.executable, "-m", "fedtoy.cli"]

    def launch(name: str, command: list[str]) -> subprocess.Popen[bytes]:
        log = (directory / f"{name}.log").open("a")
        files.append(log)
        process = subprocess.Popen(prefix + command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        processes.append(process)
        return process

    common = ["--config", str(directory / "config.json"), "--metrics-port", "0"]
    coordinator_cmd = [
        "coordinator",
        *common,
        "--certs",
        str(ROOT / "certs/coordinator"),
        "--state",
        str(directory / "coordinator.db"),
    ]
    try:
        for site in SITES:
            fault = ("slow" if scenario == "restart" else scenario) if site == "vault3" else "none"
            if fault == "baseline":
                fault = "none"
            launch(
                site,
                [
                    "vault",
                    *common,
                    "--site",
                    site,
                    "--certs",
                    str(ROOT / f"certs/{site}"),
                    "--data",
                    str(directory / f"data/{site}"),
                    "--fault",
                    fault,
                ],
            )
        # Clients complete imports and establish subscriptions before the deadline starts.
        time.sleep(4)
        coordinator = launch("coordinator", coordinator_cmd)
        if scenario == "restart":

            def collecting() -> bool | None:
                try:
                    with sqlite3.connect(directory / "coordinator.db") as db:
                        phase = db.execute(
                            "SELECT phase FROM rounds ORDER BY id DESC LIMIT 1"
                        ).fetchone()
                        count = db.execute("SELECT COUNT(*) FROM updates").fetchone()[0]
                        return phase and phase[0] == "COLLECTING" and count >= 1
                except sqlite3.OperationalError:
                    return False

            wait_until(collecting)
            coordinator.kill()  # intentional crash, not a graceful shutdown
            coordinator.wait(timeout=5)
            coordinator = launch("coordinator", coordinator_cmd)
        if coordinator.wait(timeout=65) != 0:
            raise RuntimeError(f"scenario {scenario} failed; inspect {directory}/coordinator.log")
        result = json.loads((directory / "result.json").read_text())
        assert len(result["rounds"]) == 3 and all(
            r["phase"] == "COMPLETED" for r in result["rounds"]
        )
        with sqlite3.connect(directory / "coordinator.db") as db:
            last = json.loads(db.execute("SELECT output FROM rounds WHERE id=3").fetchone()[0])
            participants = [
                row[0]
                for row in db.execute(
                    "SELECT COUNT(*) FROM updates GROUP BY round_id ORDER BY round_id"
                )
            ]
            unique_rounds = db.execute("SELECT COUNT(*) FROM rounds").fetchone()[0]
        if scenario == "duplicate":
            # A duplicate arriving after the third reply closes the round is stale.
            assert result["events"].get("duplicate", 0) + result["events"].get("stale", 0) > 0
        if scenario == "stale":
            assert result["events"].get("stale", 0) > 0
        if scenario == "restart":
            assert result["events"].get("recovery", 0) == 1
        if scenario in {"slow", "disconnect", "restart"}:
            assert participants[0] == 2 and participants[-1] == 3
        return {
            "scenario": scenario,
            "participants": participants,
            "committed_rounds": unique_rounds,
            "checkpoint_hash": model_hash(unpack_tensors(last)),
            "events": result["events"],
            "evaluated_sites": sorted(result["test_metrics"]),
            "status": "passed",
        }
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        for log in files:
            log.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/faults")
    parser.add_argument("--workdir", default=f"runtime/faults-{int(time.time())}")
    args = parser.parse_args()
    root = Path(args.workdir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for scenario in ("baseline", "duplicate", "stale", "slow", "disconnect", "restart"):
        result = run(scenario, root)
        results.append(result)
        print(json.dumps(result), flush=True)
    hashes = {
        r["checkpoint_hash"] for r in results if r["scenario"] in {"baseline", "duplicate", "stale"}
    }
    assert len(hashes) == 1, "duplicates/stale messages changed the committed result"
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
