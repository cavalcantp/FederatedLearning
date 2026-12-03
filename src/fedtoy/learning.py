"""Pure learning strategies; no transport, persistence or tracking dependencies."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config


import hashlib
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn

State = dict[str, torch.Tensor]


def model(seed: int = 0) -> nn.Sequential:
    # fork_rng prevents model construction from perturbing callers' random streams.
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return nn.Sequential(nn.Linear(6, 12), nn.Tanh(), nn.Linear(12, 1))


def initial_state(seed: int = 0) -> State:
    return clone(model(seed).state_dict())


def clone(state: State) -> State:
    return {key: value.detach().clone() for key, value in state.items()}


def validate(state: State, reference: State) -> None:
    if state.keys() != reference.keys():
        raise ValueError("tensor names differ")
    for key, value in state.items():
        if value.shape != reference[key].shape or value.dtype != torch.float32:
            raise ValueError(f"invalid shape/dtype: {key}")
        if not torch.isfinite(value).all():
            raise ValueError("nonfinite tensor")


def model_hash(state: State) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().astype("<f4").tobytes())
    return digest.hexdigest()


def weighted_average(states: list[State], counts: list[int], reference: State) -> State:
    if not states or len(states) != len(counts):
        raise ValueError("empty or mismatched aggregation")
    if any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("sample counts must be positive integers")
    for state in states:
        validate(state, reference)
    total = sum(counts)
    result = {
        key: sum(state[key] * (n / total) for state, n in zip(states, counts)) for key in reference
    }
    validate(result, reference)
    return result


@dataclass
class Update:
    tensors: State
    samples: int
    steps: int
    examples: int


class Strategy(Protocol):
    def train(
        self, state: State, x: torch.Tensor, y: torch.Tensor, config: Config, seed: int
    ) -> Update: ...
    def aggregate(self, state: State, updates: list[Update], config: Config) -> State: ...


def average_updates(state: State, updates: list[Update]) -> State:
    return weighted_average([u.tensors for u in updates], [u.samples for u in updates], state)


def train_local_sgd(
    state: State,
    x: torch.Tensor,
    y: torch.Tensor,
    config: Config,
    seed: int,
    *,
    proximal_mu: float = 0.0,
) -> Update:
    net = model()
    net.load_state_dict(state)
    optimizer = torch.optim.SGD(net.parameters(), lr=config.learning_rate, momentum=0)
    generator = torch.Generator().manual_seed(seed)
    examples = 0
    for _ in range(config.local_steps):
        indices = torch.randperm(len(y), generator=generator)[: config.batch_size]
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[indices]).flatten(), y[indices])
        if proximal_mu:
            distance = sum(
                (parameter - state[name].detach()).square().sum()
                for name, parameter in net.named_parameters()
            )
            loss = loss + proximal_mu / 2 * distance
        loss.backward()
        optimizer.step()
        examples += len(indices)
    return Update(clone(net.state_dict()), len(y), config.local_steps, examples)


class FedAvg:
    def train(
        self, state: State, x: torch.Tensor, y: torch.Tensor, config: Config, seed: int
    ) -> Update:
        return train_local_sgd(state, x, y, config, seed)

    def aggregate(self, state: State, updates: list[Update], config: Config) -> State:
        return average_updates(state, updates)


class FedProx:
    def train(
        self, state: State, x: torch.Tensor, y: torch.Tensor, config: Config, seed: int
    ) -> Update:
        return train_local_sgd(state, x, y, config, seed, proximal_mu=config.mu)

    def aggregate(self, state: State, updates: list[Update], config: Config) -> State:
        return average_updates(state, updates)


class FedSGD:
    def train(
        self, state: State, x: torch.Tensor, y: torch.Tensor, config: Config, seed: int
    ) -> Update:
        net = model()
        net.load_state_dict(state)
        indices = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))[
            : config.batch_size
        ]
        nn.functional.binary_cross_entropy_with_logits(
            net(x[indices]).flatten(), y[indices]
        ).backward()
        return Update(
            {name: p.grad.detach().clone() for name, p in net.named_parameters()},
            len(y),
            1,
            len(indices),
        )

    def aggregate(self, state: State, updates: list[Update], config: Config) -> State:
        gradients = average_updates(state, updates)
        result = {key: state[key] - config.learning_rate * gradients[key] for key in state}
        validate(result, state)
        return result


STRATEGIES: dict[str, Strategy] = {"fedsgd": FedSGD(), "fedavg": FedAvg(), "fedprox": FedProx()}


def round_seed(seed: int, round_id: int, site_index: int) -> int:
    return seed + 1009 * round_id + 97 * site_index
