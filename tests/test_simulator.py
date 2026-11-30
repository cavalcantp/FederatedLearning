from unittest.mock import Mock
from fedtoy.learning import FedAvg
from fedtoy.config import Config
from fedtoy.simulator import simulate, baseline
from fedtoy.data import generate
import torch


def test_simulator_reproducible_and_baselines():
    config = Config(rounds=2)
    strategy = Mock(wraps=FedAvg())
    a, first = simulate(config, strategy=strategy)
    assert strategy.train.call_count == 6
    assert strategy.aggregate.call_count == 2
    b, second = simulate(config, strategy=FedAvg())
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert first["sites"] == second["sites"]
    assert first["optimizer_steps"] == 30
    assert first["macro_site_mean"]["roc_auc_defined_sites"] == 3
    for centralized in (True, False):
        result = baseline(config, generate(config), centralized)
        assert result["communication_rounds"] == 0
        assert len(result["sites"]) == 3
