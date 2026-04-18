from __future__ import annotations

import pytest
import torch

from mlsnake.agents.learning import safe_greedy_gap_penalty


def test_safe_greedy_gap_penalty_is_zero_without_active_teacher_states() -> None:
    q_values = torch.tensor([[0.1, 0.9, 0.8]], dtype=torch.float32)
    teacher_actions = torch.tensor([2], dtype=torch.int64)
    teacher_valid = torch.tensor([False], dtype=torch.bool)

    loss, raw_value, active_samples = safe_greedy_gap_penalty(
        q_values,
        teacher_actions,
        teacher_valid,
        margin=0.25,
    )

    assert loss.item() == 0.0
    assert raw_value == 0.0
    assert active_samples == 0


def test_safe_greedy_gap_penalty_uses_unsafe_safe_gap_with_margin() -> None:
    q_values = torch.tensor([[0.1, 1.2, 0.8]], dtype=torch.float32)
    teacher_actions = torch.tensor([2], dtype=torch.int64)
    teacher_valid = torch.tensor([True], dtype=torch.bool)

    loss, raw_value, active_samples = safe_greedy_gap_penalty(
        q_values,
        teacher_actions,
        teacher_valid,
        margin=0.25,
    )

    assert active_samples == 1
    assert raw_value == pytest.approx(
        torch.relu(torch.tensor(1.2 - 0.8 + 0.25)).item()
    )
    assert loss.item() == pytest.approx(raw_value)


def test_safe_greedy_gap_penalty_stays_positive_for_small_unsafe_safe_gap() -> None:
    q_values = torch.tensor([[0.1, 0.8, 0.7]], dtype=torch.float32)
    teacher_actions = torch.tensor([2], dtype=torch.int64)
    teacher_valid = torch.tensor([True], dtype=torch.bool)

    loss, raw_value, active_samples = safe_greedy_gap_penalty(
        q_values,
        teacher_actions,
        teacher_valid,
        margin=0.25,
    )

    assert active_samples == 1
    assert raw_value == pytest.approx(0.8 - 0.7 + 0.25)
    assert loss.item() == pytest.approx(raw_value)
