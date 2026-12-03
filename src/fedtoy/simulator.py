"""Offline execution adapter, intentionally allowed to access all synthetic sites."""

from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter
from typing import Any

import torch

from .config import SITES, Config
from .data import Split, generate
from .evaluation import evaluate, summarize
from .learning import State, Strategy, initial_state, model_hash, round_seed, train_local_sgd
from .protocol import envelope, pack_tensors


def simulate(
    config: Config,
    sites: dict[str, dict[str, Split]] | None = None,
    participants: Sequence[str] = SITES,
    *,
    strategy: Strategy,
) -> tuple[State, dict[str, Any]]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sites = sites or generate(config)
    state = initial_state(config.seed)
    started = perf_counter()
    steps = examples = payload_bytes = 0
    history = []
    for round_id in range(1, config.rounds + 1):
        updates = []
        for site in participants:
            train = sites[site]["train"]
            update = strategy.train(
                state,
                train.x,
                train.y,
                config,
                round_seed(config.seed, round_id, SITES.index(site)),
            )
            payload_bytes += len(
                envelope(
                    config,
                    round_id,
                    site,
                    model_hash(state),
                    "train",
                    {"tensors": pack_tensors(state)},
                )
            )
            payload_bytes += len(
                envelope(
                    config,
                    round_id,
                    site,
                    model_hash(state),
                    "update",
                    {
                        "tensors": pack_tensors(update.tensors),
                        "samples": update.samples,
                        "steps": update.steps,
                        "examples": update.examples,
                        "train_seconds": 0.0,
                        "validation": evaluate(state, sites[site]["validation"]),
                    },
                )
            )
            updates.append(update)
            steps += update.steps
            examples += update.examples
        state = strategy.aggregate(state, updates, config)
        history.append(
            summarize({s: evaluate(state, splits["validation"]) for s, splits in sites.items()})
        )
    metrics = {s: evaluate(state, split["test"]) for s, split in sites.items()}
    return state, {
        "config": config.to_dict(),
        "sites": metrics,
        "macro_site_mean": summarize(metrics),
        "validation_history": history,
        "optimizer_steps": steps,
        "examples_processed": examples,
        "communication_rounds": config.rounds,
        "application_payload_bytes": payload_bytes,
        "wall_seconds": perf_counter() - started,
    }


def baseline(
    config: Config, sites: dict[str, dict[str, Split]], centralized: bool = False
) -> dict[str, Any]:
    import numpy as np

    started = perf_counter()
    metrics = {}
    # Same number of minibatch steps per training trajectory as FedAvg.
    training_config = config.with_updates(local_steps=config.rounds * config.local_steps)
    steps = examples = 0
    pooled = None
    if centralized:
        splits = [s["train"] for s in sites.values()]
        pooled = Split(
            torch.cat([s.x for s in splits]),
            torch.cat([s.y for s in splits]),
            np.concatenate([s.ids for s in splits]),
        )
    state = None
    for index, (site, splits) in enumerate(sites.items()):
        if not centralized or state is None:
            train = pooled if centralized else splits["train"]
            update = train_local_sgd(
                initial_state(config.seed),
                train.x,
                train.y,
                training_config,
                config.seed if centralized else config.seed + index,
            )
            state = update.tensors
            steps += update.steps
            examples += update.examples
        metrics[site] = evaluate(state, splits["test"])
    return {
        "sites": metrics,
        "macro_site_mean": summarize(metrics),
        "optimizer_steps": steps,
        "examples_processed": examples,
        "communication_rounds": 0,
        "application_payload_bytes": 0,
        "wall_seconds": perf_counter() - started,
    }
