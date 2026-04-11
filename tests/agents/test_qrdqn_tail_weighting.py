from __future__ import annotations

import torch

from mlsnake.agents.qrdqn_agent import build_lower_tail_weight_vector


def test_build_lower_tail_weight_vector_defaults_to_ones() -> None:
    taus = torch.tensor([0.1, 0.3, 0.7, 0.9], dtype=torch.float32)

    weights = build_lower_tail_weight_vector(
        taus,
        fraction=0.0,
        weight=1.0,
    )

    assert torch.allclose(weights, torch.ones_like(taus))


def test_build_lower_tail_weight_vector_upweights_lowest_quantiles() -> None:
    taus = torch.tensor([0.1, 0.2, 0.4, 0.8], dtype=torch.float32)

    weights = build_lower_tail_weight_vector(
        taus,
        fraction=0.2,
        weight=1.3,
    )

    expected = torch.tensor([1.3, 1.3, 1.0, 1.0], dtype=torch.float32)
    assert torch.allclose(weights, expected)
