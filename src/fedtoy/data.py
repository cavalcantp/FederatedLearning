"""Offline synthetic generator. Never imported by the network coordinator."""

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch
from .config import Config, SITES


@dataclass
class Split:
    x: torch.Tensor
    y: torch.Tensor
    ids: np.ndarray


def generate(config: Config):
    rng = np.random.default_rng(config.seed)
    sites = {}
    next_id = 0
    for index, site in enumerate(SITES):
        n = config.samples_per_site
        # Label skew is outcome-dependent sampling, changing P(y), not a new clinical rule.
        if config.partition == "label_skew":
            target = (0.15, 0.5, 0.85)[index]
            xs, ys = [], []
            while sum(len(y) for y in ys) < n:
                x = rng.normal(size=(n * 4, 6))
                y = rng.binomial(1, probability(x))
                keep = rng.random(len(y)) < np.where(y == 1, target, 1 - target)
                xs.append(x[keep])
                ys.append(y[keep])
            x, y = np.concatenate(xs)[:n], np.concatenate(ys)[:n]
        else:
            x = rng.normal(size=(n, 6))
            if config.partition == "feature_skew":
                x[:, :3] += (-1.2, 0.0, 1.2)[index]
            y = rng.binomial(1, probability(x))
        # Public fixed transformation, independent of every split and site's statistics.
        x = np.clip(x, -5, 5).astype(np.float32) / 5
        ids = np.arange(next_id, next_id + n)
        next_id += n
        order = rng.permutation(n)
        boundaries = (0, int(n * 0.6), int(n * 0.8), n)
        sites[site] = {}
        for split, start, stop in zip(("train", "validation", "test"), boundaries, boundaries[1:]):
            selected = order[start:stop]
            sites[site][split] = Split(
                torch.from_numpy(x[selected]),
                torch.tensor(y[selected], dtype=torch.float32),
                ids[selected],
            )
    return sites


def probability(x):
    logits = x @ np.array([1.4, -1.0, 0.7, 0.3, -0.5, 0.6]) + 0.4 * np.sin(x[:, 0])
    return 1 / (1 + np.exp(-logits))


def save(sites, root, config):
    for site, splits in sites.items():
        directory = Path(root) / site
        directory.mkdir(parents=True, exist_ok=True)
        for name, split in splits.items():
            np.savez(directory / f"{name}.npz", x=split.x.numpy(), y=split.y.numpy(), ids=split.ids)
        (directory / "manifest.json").write_text(
            json.dumps(
                {
                    "seed": config.seed,
                    "partition": config.partition,
                    "samples_per_site": config.samples_per_site,
                    "preprocessing": "clip[-5,5]/5",
                },
                indent=2,
            )
        )


def load_site(directory, config=None):
    directory = Path(directory)
    if config is not None:
        manifest = json.loads((directory / "manifest.json").read_text())
        for key in ("seed", "partition", "samples_per_site"):
            if manifest[key] != getattr(config, key):
                raise ValueError(f"dataset/config mismatch: {key}")
    result = {}
    for name in ("train", "validation", "test"):
        with np.load(directory / f"{name}.npz", allow_pickle=False) as data:
            result[name] = Split(torch.tensor(data["x"]), torch.tensor(data["y"]), data["ids"])
    return result
