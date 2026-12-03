"""Validated, hashable experiment configuration shared by both execution adapters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field

SITES = ("vault1", "vault2", "vault3")
ExperimentId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
# Preserve integer versus float spelling in persisted configuration hashes.
Number = int | float


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Config(StrictModel):
    model_config = ConfigDict(frozen=True, validate_default=True)

    experiment_id: ExperimentId = "demo"
    algorithm: Literal["fedsgd", "fedavg", "fedprox"] = "fedavg"
    partition: Literal["iid", "label_skew", "feature_skew"] = "iid"
    seed: int = Field(default=7, ge=0)
    samples_per_site: int = Field(default=300, ge=30)
    rounds: int = Field(default=5, ge=1)
    local_steps: int = Field(default=5, ge=1)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: Number = Field(default=0.1, gt=0)
    mu: Number = Field(default=0.1, ge=0)
    min_clients: int = Field(default=2, ge=1, le=3)
    timeout_seconds: Number = Field(default=15.0, gt=0)

    def to_dict(self) -> dict[str, str | int | float]:
        return self.model_dump()

    def with_updates(self, **changes: object) -> Self:
        """Create a validated variant (model_copy(update=...) skips validation)."""
        return type(self).model_validate({**self.model_dump(), **changes})

    @property
    def digest(self) -> str:
        # Keep the original separators: existing datasets and checkpoints bind to this hash.
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def read(cls, path: str | Path) -> Self:
        return cls.model_validate_json(Path(path).read_bytes())
