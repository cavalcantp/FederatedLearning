import json
import sys
from fedtoy.cli import main
from fedtoy.config import Config
from fedtoy.benchmark import benchmark


def test_benchmark_creates_report_and_held_out_results(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    rows = benchmark(Config(samples_per_site=60, rounds=1, local_steps=1), [7], tmp_path)
    assert len(rows) == 21
    assert (tmp_path / "comparison.png").stat().st_size > 1000
    assert (tmp_path / "convergence.png").exists()
    assert (tmp_path / "REPORT.md").stat().st_size > 1000
    assert len(json.loads((tmp_path / "results.json").read_text())["runs"]) == 21


def test_cli_generate_and_simulate(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(Config(rounds=1).to_dict()))
    monkeypatch.setattr(
        sys,
        "argv",
        ["fedtoy", "generate", "--config", str(config), "--data", str(tmp_path / "data")],
    )
    main()
    assert (tmp_path / "data/hospital1/test.npz").exists()
    monkeypatch.setattr(
        sys,
        "argv",
        ["fedtoy", "simulate", "--config", str(config), "--output", str(tmp_path / "out")],
    )
    main()
    assert (tmp_path / "out/checkpoint.json").exists()
