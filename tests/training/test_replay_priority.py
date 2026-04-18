from __future__ import annotations

import pytest
import torch

from mlsnake.training.replay_priority import (
    compute_hunger_priority_scale,
    compute_hunger_priority_scale_batch,
    compute_hunger_ratio,
    summarize_priority_scales,
)


def test_compute_hunger_ratio_clamps_to_unit_interval() -> None:
    assert compute_hunger_ratio(0, 200) == pytest.approx(0.0)
    assert compute_hunger_ratio(50, 200) == pytest.approx(0.25)
    assert compute_hunger_ratio(999, 200) == pytest.approx(1.0)


def test_compute_hunger_priority_scale_stays_neutral_below_threshold() -> None:
    scale = compute_hunger_priority_scale(
        hunger_ratio=0.4,
        start_ratio=0.55,
        max_scale=1.25,
        starvation_scale=1.10,
        end_reason=None,
    )

    assert scale == pytest.approx(1.0)


def test_compute_hunger_priority_scale_increases_above_threshold() -> None:
    scale = compute_hunger_priority_scale(
        hunger_ratio=0.775,
        start_ratio=0.55,
        max_scale=1.25,
        starvation_scale=1.10,
        end_reason=None,
    )

    assert scale == pytest.approx(1.125)


def test_compute_hunger_priority_scale_applies_starvation_multiplier() -> None:
    scale = compute_hunger_priority_scale(
        hunger_ratio=0.8,
        start_ratio=0.55,
        max_scale=1.25,
        starvation_scale=1.10,
        end_reason="starvation",
    )

    assert scale > 1.1


def test_compute_hunger_priority_scale_batch_matches_scalar_behavior() -> None:
    hunger = torch.tensor([0.3, 0.7, 1.0], dtype=torch.float32)
    starvation = torch.tensor([False, False, True], dtype=torch.bool)

    scales = compute_hunger_priority_scale_batch(
        hunger_ratio=hunger,
        starvation_mask=starvation,
        start_ratio=0.55,
        max_scale=1.25,
        starvation_scale=1.10,
    )

    assert torch.allclose(
        scales,
        torch.tensor([1.0, 1.0833334, 1.375], dtype=torch.float32),
        atol=1e-5,
    )


def test_summarize_priority_scales_reports_activation_and_starvation_rates() -> None:
    stats = summarize_priority_scales(
        priority_scales=[1.0, 1.2, 1.4],
        starvation_mask=[False, True, False],
    )

    assert stats["hunger_priority_scale_mean"] == pytest.approx((1.0 + 1.2 + 1.4) / 3.0)
    assert stats["hunger_priority_active_rate"] == pytest.approx(2.0 / 3.0)
    assert stats["starvation_priority_rate"] == pytest.approx(1.0 / 3.0)
