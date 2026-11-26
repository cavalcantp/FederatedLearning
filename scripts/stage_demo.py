#!/usr/bin/env python3
"""Copy only the demo's required files to a Docker-shareable directory."""

import argparse
import os
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = Path(args.output).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("Dockerfile", ".dockerignore", "compose.yaml", "pyproject.toml", "uv.lock"):
        shutil.copy2(root / name, destination / name)
    for name in ("src", "configs", "deploy", "data"):
        shutil.copytree(
            root / name, destination / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    for identity in ("broker", "coordinator", "hospital1", "hospital2", "hospital3"):
        shutil.copytree(root / "certs" / identity, destination / "certs" / identity)
    (destination / "runtime/coordinator").mkdir(parents=True)
    (destination / ".env").write_text(f"HOST_UID={os.getuid()}\nHOST_GID={os.getgid()}\n")
    print(destination)


if __name__ == "__main__":
    main()
