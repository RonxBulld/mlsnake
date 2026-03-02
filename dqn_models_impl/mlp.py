"""MLP factory helpers for DQN model heads/trunks."""

from __future__ import annotations

from typing import List

import torch.nn as nn

from .noisy import NoisyLinear


def make_mlp(
    sizes: List[int],
    activation: str = "relu",
    out_dim: int | None = None,
    *,
    use_noisy: bool = False,
    noisy_std_init: float = 0.5,
) -> nn.Sequential:
    """Build an MLP with optional NoisyLinear layers."""
    acts = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "elu": nn.ELU,
        "silu": nn.SiLU,
        "leaky_relu": lambda: nn.LeakyReLU(0.1),
    }
    modules: List[nn.Module] = []
    linear_cls = NoisyLinear if use_noisy else nn.Linear

    for i in range(len(sizes) - 1):
        if use_noisy:
            modules.append(linear_cls(sizes[i], sizes[i + 1], std_init=noisy_std_init))
        else:
            modules.append(linear_cls(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            modules.append(acts.get(activation, nn.ReLU)())

    if out_dim is not None:
        if use_noisy:
            modules.append(linear_cls(sizes[-1], out_dim, std_init=noisy_std_init))
        else:
            modules.append(linear_cls(sizes[-1], out_dim))
    return nn.Sequential(*modules)
