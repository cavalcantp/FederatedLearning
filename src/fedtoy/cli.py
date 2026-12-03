from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from .config import SITES, Config


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic federated learning laboratory")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("generate", "simulate", "benchmark", "coordinator", "vault"):
        p = sub.add_parser(command)
        p.add_argument("--config", default="configs/smoke.json")
        if command in {"generate", "vault"}:
            p.add_argument("--data", default="data")
        if command in {"simulate", "benchmark"}:
            p.add_argument("--output", default=f"reports/{command}")
        if command == "benchmark":
            p.add_argument("--seeds", default="7,17,27")
        if command in {"coordinator", "vault"}:
            p.add_argument("--host", default="localhost")
            p.add_argument("--port", type=int, default=8883)
            p.add_argument("--certs", required=True)
            p.add_argument("--metrics-port", type=int, default=9100)
        if command == "coordinator":
            p.add_argument("--state", default="runtime/coordinator/coordinator.db")
            p.add_argument("--tracking-uri", default="")
            p.add_argument(
                "--serve", action="store_true", help="keep metrics available after completion"
            )
        if command == "vault":
            p.add_argument("--site", choices=SITES, required=True)
            p.add_argument(
                "--fault",
                choices=["none", "slow", "disconnect", "duplicate", "stale"],
                default="none",
            )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = Config.read(args.config)
    if args.command == "generate":
        from .data import generate, save

        save(generate(config), args.data, config)
    elif args.command == "simulate":
        from .learning import STRATEGIES
        from .protocol import pack_tensors
        from .simulator import simulate

        state, result = simulate(config, strategy=STRATEGIES[config.algorithm])
        directory = Path(args.output)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "result.json").write_text(json.dumps(result, indent=2))
        (directory / "checkpoint.json").write_text(json.dumps(pack_tensors(state)))
        print(json.dumps(result["macro_site_mean"], indent=2))
    elif args.command == "benchmark":
        from .benchmark import benchmark

        benchmark(config, [int(s) for s in args.seeds.split(",")], args.output)
    else:
        from .runtime import coordinator, vault

        (coordinator if args.command == "coordinator" else vault)(config, args)


if __name__ == "__main__":
    main()
