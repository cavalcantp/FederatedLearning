"""Reproducible offline benchmarks, raw outputs, plots and an evidence-based report."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import SITES, Config
from .data import generate
from .learning import STRATEGIES
from .provenance import code_revision, source_hash
from .simulator import baseline, simulate


def benchmark(config: Config, seeds: list[int], output: str | Path) -> list[dict[str, Any]]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for partition in ("iid", "label_skew", "feature_skew"):
        for seed in seeds:
            current = config.with_updates(partition=partition, seed=seed)
            sites = generate(current)
            for name, centralized in (("local_only", False), ("centralized", True)):
                rows.append(
                    {
                        "method": name,
                        "partition": partition,
                        "seed": seed,
                        **baseline(current, sites, centralized),
                    }
                )
            variants = [
                ("fedsgd", current.with_updates(algorithm="fedsgd")),
                ("fedavg", current.with_updates(algorithm="fedavg")),
                ("fedprox", current.with_updates(algorithm="fedprox")),
                (
                    "fedavg_one_step_equal_compute",
                    current.with_updates(
                        algorithm="fedavg",
                        local_steps=1,
                        rounds=current.rounds * current.local_steps,
                    ),
                ),
                ("fedavg_two_sites", current.with_updates(algorithm="fedavg")),
            ]
            for name, variant in variants:
                participants = SITES[:2] if name == "fedavg_two_sites" else SITES
                _, result = simulate(
                    variant, sites, participants, strategy=STRATEGIES[variant.algorithm]
                )
                rows.append({"method": name, "partition": partition, "seed": seed, **result})
    metadata = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "revision": code_revision(),
        "source_sha256": source_hash(),
        "seeds": seeds,
        "base_config": config.to_dict(),
        "communication_measure": "serialized JSON command/update bytes; simulator does not send network traffic",
    }
    (output / "results.json").write_text(
        json.dumps({"metadata": metadata, "runs": rows}, indent=2, allow_nan=False)
    )
    render_report(rows, metadata, output)
    return rows


def render_report(rows: list[dict[str, Any]], metadata: dict[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = list(dict.fromkeys(row["method"] for row in rows))
    partitions = ("iid", "label_skew", "feature_skew")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    lines = [
        "# Synthetic federation benchmark",
        "",
        "Generated from `results.json`; no clinical interpretation.",
        "",
        f"Seeds: {metadata['seeds']}. Samples per site: {metadata['base_config']['samples_per_site']}.",
        "",
        "## Budgets and metric definitions",
        "",
        "AUC is the unweighted mean of defined site ROC-AUCs, never pooled AUC. PR-AUC uses average precision. "
        "Single-class site AUCs are null and excluded, with defined-site counts retained. Brier score is the "
        "mean squared probability error (a calibration-sensitive proper score, not pure calibration error). "
        "All test evaluation is on held-out site records. Validation curves do not tune test results.",
        "",
        "FedSGD uses one minibatch per client per round. FedAvg/FedProx use the configured local steps. "
        "The one-step FedAvg variant multiplies rounds to match total local steps/examples with regular FedAvg. "
        "Centralized training uses the same steps as one vault trajectory; local-only uses that many at each site. "
        "Thus equal-round comparisons have different compute budgets. Wall time is sequential CPU simulator time.",
        "",
        "Payload counts are actual lengths of the simulator's serialized command/update JSON, including envelopes. "
        "They exclude final evaluation, resends, MQTT and TLS overhead. Runtime counters measure sent/received "
        "application bytes including resends. No bytes are transmitted by this offline benchmark.",
        "",
        "## Results",
        "",
        "| Partition | Method | Site-mean ROC-AUC ± seed SD | PR-AUC | Log loss | Brier | Steps | Rounds | Payload bytes | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    means = {}
    for ax, partition in zip(axes, partitions):
        ys, errors = [], []
        for method in methods:
            group = [r for r in rows if r["partition"] == partition and r["method"] == method]
            mean = {
                m: float(np.mean([r["macro_site_mean"][m] for r in group]))
                for m in ("roc_auc", "pr_auc", "log_loss", "brier")
            }
            sd = float(np.std([r["macro_site_mean"]["roc_auc"] for r in group]))
            means[partition, method] = mean
            ys.append(mean["roc_auc"])
            errors.append(sd)
            lines.append(
                f"| {partition} | {method} | {mean['roc_auc']:.3f} ± {sd:.3f} | {mean['pr_auc']:.3f} | "
                f"{mean['log_loss']:.3f} | {mean['brier']:.3f} | {group[0]['optimizer_steps']} | "
                f"{group[0]['communication_rounds']} | {np.mean([r['application_payload_bytes'] for r in group]):.0f} | "
                f"{np.mean([r['wall_seconds'] for r in group]):.2f} |"
            )
        ax.bar(range(len(methods)), ys, yerr=errors, color="#367b9c", capsize=3)
        ax.set_xticks(range(len(methods)), [m.replace("_", "\n") for m in methods], fontsize=7)
        ax.set_title(partition)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Unweighted mean site ROC-AUC")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
    for ax, partition in zip(axes, partitions):
        for method in ("fedsgd", "fedavg", "fedprox", "fedavg_one_step_equal_compute"):
            group = [r for r in rows if r["partition"] == partition and r["method"] == method]
            losses = np.array([[v["log_loss"] for v in r["validation_history"]] for r in group])
            ax.plot(np.arange(1, losses.shape[1] + 1), losses.mean(axis=0), label=method)
        ax.set_title(partition)
        ax.set_xlabel("Communication rounds")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Mean site validation log loss")
    axes[-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(output / "convergence.png", dpi=160)
    plt.close(fig)
    lines += [
        "",
        "![Comparison](comparison.png)",
        "",
        "![Convergence](convergence.png)",
        "",
        "## Observations",
        "",
    ]
    for partition in partitions:
        fedavg = means[partition, "fedavg"]["roc_auc"]
        delta = means[partition, "fedprox"]["roc_auc"] - fedavg
        missing = means[partition, "fedavg_two_sites"]["roc_auc"] - fedavg
        one = means[partition, "fedavg_one_step_equal_compute"]["roc_auc"] - fedavg
        lines.append(
            f"- **{partition}:** FedProx minus FedAvg site-mean AUC = {delta:+.4f}; "
            f"removing vault3 from training = {missing:+.4f}; one-step equal-compute FedAvg "
            f"minus multi-step FedAvg = {one:+.4f}. Multi-step training uses "
            f"{metadata['base_config']['local_steps']}× fewer communication rounds in that comparison."
        )
    lines += [
        "",
        "### Site-level benefit relative to local-only training",
        "",
        "| Partition | Site | FedAvg minus local-only ROC-AUC (seed mean) |",
        "|---|---|---:|",
    ]
    for partition in partitions:
        for site in SITES:

            def average(method: str) -> np.floating:
                values = [
                    r["sites"][site]["roc_auc"]
                    for r in rows
                    if r["partition"] == partition
                    and r["method"] == method
                    and r["sites"][site]["roc_auc"] is not None
                ]
                return np.mean(values)

            lines.append(
                f"| {partition} | {site} | {average('fedavg') - average('local_only'):+.4f} |"
            )
    lines += [
        "",
        "## Interpretation and limitations",
        "",
        "These small seeded experiments support only the observed settings. Feature skew keeps P(y|x) fixed "
        "before fixed clipping; label-dependent sampling changes prevalence and the sampled conditional. "
        "Differences across distributions also reflect evaluation difficulty and prevalence, especially PR-AUC. "
        "The proximal term is not guaranteed to improve utility. Three seeds describe variability, not statistical significance.",
        "",
        "The two-site variant measures utility when vault3 is absent throughout training, while still evaluating "
        "on its offline test set. Broker fault/recovery evidence is separate in `../faults/results.json` when generated "
        "by the integration harness. A quorum failure terminates training; duplicates/stale replies cannot change a committed checkpoint.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
