"""Data Vault application service. Receives only this vault's data and commands."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import Config

if TYPE_CHECKING:
    from .data import Split


from time import perf_counter

from .config import SITES
from .evaluation import evaluate
from .learning import Strategy, model_hash, round_seed
from .protocol import bind_topic, decode, envelope, pack_tensors, unpack_tensors


class DataVault:
    def __init__(
        self, site: str, config: Config, splits: dict[str, Split], strategy: Strategy
    ) -> None:
        self.strategy = strategy
        if site not in SITES:
            raise ValueError("unknown site")
        self.site, self.config, self.splits = site, config, splits
        self.cache = {}  # bounded to the current/previous round; deterministic recomputation on restart
        self.last_round = 0

    def handle(self, raw: bytes, received_topic: str) -> bytes:
        message = decode(raw)
        bind_topic(message, received_topic, "commands")
        if (
            message["client_id"] != self.site
            or message["experiment_id"] != self.config.experiment_id
            or message["config_id"] != self.config.digest
            or message["round_id"] > self.config.rounds
        ):
            raise ValueError("command context mismatch")
        if message["payload_type"] not in {"train", "evaluate"}:
            raise ValueError("not a command")
        if message["round_id"] < self.last_round - 1:
            raise ValueError("obsolete command")
        state = unpack_tensors(message["payload"]["tensors"])
        if model_hash(state) != message["model_hash"]:
            raise ValueError("command model hash mismatch")
        key = (message["round_id"], message["payload_type"], message["model_hash"])
        if key in self.cache:
            return self.cache[key]
        self.last_round = max(self.last_round, message["round_id"])
        self.cache = {k: v for k, v in self.cache.items() if k[0] >= self.last_round - 1}
        if message["payload_type"] == "evaluate":
            kind, payload = "metrics", evaluate(state, self.splits["test"])
        else:
            started = perf_counter()
            train = self.splits["train"]
            update = self.strategy.train(
                state,
                train.x,
                train.y,
                self.config,
                round_seed(self.config.seed, message["round_id"], SITES.index(self.site)),
            )
            kind = "update"
            payload = {
                "tensors": pack_tensors(update.tensors),
                "samples": update.samples,
                "steps": update.steps,
                "examples": update.examples,
                "train_seconds": perf_counter() - started,
                "validation": evaluate(state, self.splits["validation"]),
            }
        result = envelope(
            self.config, message["round_id"], self.site, message["model_hash"], kind, payload
        )
        self.cache[key] = result
        return result
