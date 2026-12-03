"""Aggregate-only evaluation: undefined AUCs are explicitly null."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .learning import State

if TYPE_CHECKING:
    from .data import Split


import numpy as np
import torch
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from .learning import model


def evaluate(state: State, split: Split) -> dict[str, float | int | None]:
    net = model()
    net.load_state_dict(state)
    with torch.no_grad():
        probabilities = torch.sigmoid(net(split.x).flatten()).numpy().astype(float)
    y = split.y.numpy()
    both_classes = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "roc_auc": float(roc_auc_score(y, probabilities)) if both_classes else None,
        "pr_auc": float(average_precision_score(y, probabilities)) if both_classes else None,
        "log_loss": float(log_loss(y, probabilities, labels=[0, 1])),
        "brier": float(np.mean((probabilities - y) ** 2)),
    }


def summarize(sites: dict[str, dict[str, float | int | None]]) -> dict[str, float | int | None]:
    # Unweighted macro site means; not pooled AUC. Null sites excluded per metric.
    result = {}
    for metric in ("roc_auc", "pr_auc", "log_loss", "brier"):
        values = [s[metric] for s in sites.values() if s[metric] is not None]
        result[metric] = float(np.mean(values)) if values else None
        result[f"{metric}_defined_sites"] = len(values)
    return result
