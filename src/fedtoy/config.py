"""Validated, hashable experiment configuration shared by both execution adapters."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re

SITES = ("hospital1", "hospital2", "hospital3")


@dataclass(frozen=True)
class Config:
    experiment_id: str = "demo"
    algorithm: str = "fedavg"
    partition: str = "iid"
    seed: int = 7
    samples_per_site: int = 300
    rounds: int = 5
    local_steps: int = 5
    batch_size: int = 32
    learning_rate: float = 0.1
    mu: float = 0.1
    min_clients: int = 2
    timeout_seconds: float = 15.0

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.experiment_id):
            raise ValueError("invalid experiment ID")
        if self.algorithm not in {"fedsgd", "fedavg", "fedprox"}:
            raise ValueError("unknown algorithm")
        if self.partition not in {"iid", "label_skew", "feature_skew"}:
            raise ValueError("unknown partition")
        for name in (
            "seed",
            "samples_per_site",
            "rounds",
            "local_steps",
            "batch_size",
            "min_clients",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(f"invalid {name}")
        if self.samples_per_site < 30 or self.min_clients > 3:
            raise ValueError("need >=30 examples and 1..3 participants")
        for name in ("learning_rate", "mu", "timeout_seconds"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {name}")
        if self.learning_rate == 0 or self.timeout_seconds == 0:
            raise ValueError("learning rate and timeout must be positive")

    def to_dict(self):
        return asdict(self)

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def read(cls, path):
        return cls(**json.loads(Path(path).read_text()))
