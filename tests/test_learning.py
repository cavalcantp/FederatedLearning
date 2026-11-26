from dataclasses import replace
import numpy as np
import pytest
import torch
from fedtoy.config import Config
from fedtoy.data import generate, save, load_site, Split
from fedtoy.evaluation import evaluate
from fedtoy.learning import STRATEGIES, initial_state, weighted_average


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def test_single_step_weight_average_equals_gradient_aggregation():
    config = Config(local_steps=1)
    state = initial_state(4)
    sites = generate(config)
    results = {}
    for algorithm in ("fedavg", "fedsgd"):
        strategy = STRATEGIES[algorithm]
        updates = []
        for i, splits in enumerate(sites.values()):
            train = splits["train"]
            # Unequal sizes exercise weighted rather than simple averaging.
            updates.append(
                strategy.train(state, train.x[: 80 + i * 20], train.y[: 80 + i * 20], config, i)
            )
        results[algorithm] = strategy.aggregate(state, updates, config)
    for key in state:
        torch.testing.assert_close(
            results["fedavg"][key], results["fedsgd"][key], atol=1e-7, rtol=1e-6
        )


def test_zero_prox_and_reproducibility():
    config = Config(mu=0, local_steps=7)
    train = generate(config)["hospital1"]["train"]
    state = initial_state()
    a = STRATEGIES["fedavg"].train(state, train.x, train.y, config, 12)
    for algorithm in ("fedavg", "fedprox"):
        b = STRATEGIES[algorithm].train(state, train.x, train.y, config, 12)
        for key in state:
            assert torch.equal(a.tensors[key], b.tensors[key])
    prox = STRATEGIES["fedprox"].train(state, train.x, train.y, replace(config, mu=10), 12)
    assert any(not torch.equal(a.tensors[k], prox.tensors[k]) for k in state)


@pytest.mark.parametrize("partition", ["iid", "label_skew", "feature_skew"])
def test_data_disjoint_reproducible_and_roundtrip(partition, tmp_path):
    config = Config(partition=partition)
    sites, again = generate(config), generate(config)
    ids = np.concatenate([s.ids for splits in sites.values() for s in splits.values()])
    assert len(ids) == len(set(ids))
    save(sites, tmp_path, config)
    for site, splits in sites.items():
        loaded = load_site(tmp_path / site, config)
        for name, split in splits.items():
            assert torch.equal(split.x, again[site][name].x)
            assert torch.equal(split.x, loaded[name].x)
            assert split.x.abs().max() <= 1
    with pytest.raises(ValueError, match="mismatch"):
        load_site(tmp_path / "hospital1", replace(config, seed=100))


def test_aggregation_rejects_bad_inputs():
    state = initial_state()
    for states, counts in (([], []), ([state], [0]), ([state], [True]), ([state], []), ([{}], [1])):
        with pytest.raises(ValueError):
            weighted_average(states, counts, state)
    for bad in (
        torch.ones(1),
        torch.full_like(state["0.weight"], float("nan")),
        state["0.weight"].double(),
    ):
        with pytest.raises(ValueError):
            weighted_average([{**state, "0.weight": bad}], [1], state)


def test_single_class_metrics():
    split = Split(torch.zeros(10, 6), torch.zeros(10), np.arange(10))
    metrics = evaluate(initial_state(), split)
    assert metrics["roc_auc"] is None and metrics["pr_auc"] is None
    assert metrics["log_loss"] > 0 and metrics["brier"] >= 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"rounds": True},
        {"mu": float("nan")},
        {"min_clients": 4},
        {"experiment_id": "x/+"},
        {"algorithm": "x"},
        {"partition": "x"},
        {"learning_rate": 0},
        {"timeout_seconds": 0},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)
