"""Source provenance works in a checkout or a minimal runtime image without Git."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path


def code_revision() -> str:
    if os.getenv("SOURCE_REVISION"):
        return os.environ["SOURCE_REVISION"]
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        return revision.stdout.strip() or "uncommitted"
    except FileNotFoundError:
        return "unavailable-in-image"


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
