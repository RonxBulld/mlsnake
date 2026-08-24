from __future__ import annotations

import pytest
import torch

from mlsnake.training.action_mask import (
    mask_application_probability,
    masked_epsilon_greedy_actions,
    near_miss_replay_mask,
    safe_greedy_teacher_targets,
    summarize_action_safety,
    update_safety_aware_epsilon,
)


def test_masked_epsilon_greedy_actions_avoids_unsafe_top_action() -> None:
    q_values = torch.tensor([[0.1, 0.9, 0.8]], dtype=torch.float32)
    safe_mask = torch.tensor([[True, False, True]], dtype=torch.bool)

    actions, stats = masked_epsilon_greedy_actions(
        q_values=q_values,
        epsilon=0.0,
        n_actions=3,
        safe_mask=safe_mask,
        hunger_ratio=torch.tensor([0.0], dtype=torch.float32),
        mask_hunger_bias=False,
        mask_hunger_ratio=0.7,
        mask_food_distance_bonus=0.15,
        distance_delta=torch.zeros_like(q_values),
    )

    assert actions.tolist() == [2]
    assert stats["masked_step_rate"] == 1.0
    assert stats["no_safe_action_rate"] == 0.0
    assert stats["hunger_bias_rate"] == 0.0


def test_masked_epsilon_greedy_actions_uses_hunger_bias_on_safe_actions() -> None:
    q_values = torch.tensor([[0.70, 0.80, 0.75]], dtype=torch.float32)
    safe_mask = torch.tensor([[True, True, True]], dtype=torch.bool)
    distance_delta = torch.tensor([[0.0, -1.0, 2.0]], dtype=torch.float32)

    actions, stats = masked_epsilon_greedy_actions(
        q_values=q_values,
        epsilon=0.0,
        n_actions=3,
        safe_mask=safe_mask,
        hunger_ratio=torch.tensor([0.9], dtype=torch.float32),
        mask_hunger_bias=True,
        mask_hunger_ratio=0.7,
        mask_food_distance_bonus=0.2,
        distance_delta=distance_delta,
    )

    assert actions.tolist() == [2]
    assert stats["masked_step_rate"] == 0.0
    assert stats["no_safe_action_rate"] == 0.0
    assert stats["hunger_bias_rate"] == 1.0


def test_masked_epsilon_greedy_actions_samples_only_safe_actions_in_random_branch() -> None:
    torch.manual_seed(0)
    q_values = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32)
    safe_mask = torch.tensor([[False, False, True]], dtype=torch.bool)

    actions, stats = masked_epsilon_greedy_actions(
        q_values=q_values,
        epsilon=1.0,
        n_actions=3,
        safe_mask=safe_mask,
        hunger_ratio=torch.tensor([0.0], dtype=torch.float32),
        mask_hunger_bias=False,
        mask_hunger_ratio=0.7,
        mask_food_distance_bonus=0.15,
        distance_delta=torch.zeros_like(q_values),
    )

    assert actions.tolist() == [2]
    assert stats["no_safe_action_rate"] == 0.0


def test_summarize_action_safety_reports_safe_greedy_action() -> None:
    stats = summarize_action_safety(
        q_values=torch.tensor([[0.1, 0.9, 0.2]], dtype=torch.float32),
        safe_mask=torch.tensor([[True, True, True]], dtype=torch.bool),
    )

    assert stats["greedy_unsafe_rate"] == 0.0
    assert stats["no_safe_action_rate"] == 0.0


def test_summarize_action_safety_reports_unsafe_greedy_with_safe_alternative() -> None:
    stats = summarize_action_safety(
        q_values=torch.tensor([[0.1, 0.9, 0.2]], dtype=torch.float32),
        safe_mask=torch.tensor([[True, False, True]], dtype=torch.bool),
    )

    assert stats["greedy_unsafe_rate"] == 1.0
    assert stats["no_safe_action_rate"] == 0.0


def test_summarize_action_safety_reports_no_safe_action_case() -> None:
    stats = summarize_action_safety(
        q_values=torch.tensor([[0.1, 0.9, 0.2]], dtype=torch.float32),
        safe_mask=torch.tensor([[False, False, False]], dtype=torch.bool),
    )

    assert stats["greedy_unsafe_rate"] == 0.0
    assert stats["no_safe_action_rate"] == 1.0


def test_update_safety_aware_epsilon_below_threshold_keeps_base_value() -> None:
    state = update_safety_aware_epsilon(
        base_epsilon=0.02,
        greedy_unsafe_rate=0.05,
        ema_value=None,
        trigger_rate=0.08,
        epsilon_boost=0.10,
        epsilon_max=0.14,
        ema_alpha=0.15,
    )

    assert state.ema_greedy_unsafe_rate == pytest.approx(0.05)
    assert state.effective_epsilon == pytest.approx(0.02)
    assert state.epsilon_boost == pytest.approx(0.0)


def test_update_safety_aware_epsilon_above_threshold_increases_boost() -> None:
    state = update_safety_aware_epsilon(
        base_epsilon=0.02,
        greedy_unsafe_rate=0.30,
        ema_value=None,
        trigger_rate=0.08,
        epsilon_boost=0.10,
        epsilon_max=0.14,
        ema_alpha=0.15,
    )

    assert state.ema_greedy_unsafe_rate == pytest.approx(0.30)
    assert state.effective_epsilon > 0.02
    assert state.epsilon_boost > 0.0


def test_update_safety_aware_epsilon_clamps_at_maximum() -> None:
    state = update_safety_aware_epsilon(
        base_epsilon=0.12,
        greedy_unsafe_rate=1.0,
        ema_value=None,
        trigger_rate=0.05,
        epsilon_boost=0.20,
        epsilon_max=0.14,
        ema_alpha=0.20,
    )

    assert state.effective_epsilon == pytest.approx(0.14)
    assert state.epsilon_boost == pytest.approx(0.02)


def test_update_safety_aware_epsilon_applies_ema_smoothing() -> None:
    state = update_safety_aware_epsilon(
        base_epsilon=0.02,
        greedy_unsafe_rate=1.0,
        ema_value=0.0,
        trigger_rate=0.08,
        epsilon_boost=0.10,
        epsilon_max=0.14,
        ema_alpha=0.15,
    )

    assert state.ema_greedy_unsafe_rate == pytest.approx(0.15)
    assert state.effective_epsilon > 0.02


def test_mask_application_probability_respects_start_value() -> None:
    prob = mask_application_probability(
        step=50,
        start_prob=1.0,
        end_prob=0.0,
        start_step=100,
        end_step=300,
    )

    assert prob == pytest.approx(1.0)


def test_mask_application_probability_interpolates_linearly() -> None:
    prob = mask_application_probability(
        step=200,
        start_prob=1.0,
        end_prob=0.0,
        start_step=100,
        end_step=300,
    )

    assert prob == pytest.approx(0.5)


def test_mask_application_probability_respects_end_value() -> None:
    prob = mask_application_probability(
        step=400,
        start_prob=1.0,
        end_prob=0.0,
        start_step=100,
        end_step=300,
    )

    assert prob == pytest.approx(0.0)


def test_safe_greedy_teacher_targets_returns_no_teacher_when_greedy_safe() -> None:
    teacher_actions, teacher_valid, stats = safe_greedy_teacher_targets(
        q_values=torch.tensor([[0.1, 0.9, 0.2]], dtype=torch.float32),
        safe_mask=torch.tensor([[True, True, True]], dtype=torch.bool),
    )

    assert teacher_actions.tolist() == [1]
    assert teacher_valid.tolist() == [False]
    assert stats["greedy_unsafe_rate"] == 0.0


def test_safe_greedy_teacher_targets_returns_best_safe_action_when_greedy_unsafe() -> None:
    teacher_actions, teacher_valid, stats = safe_greedy_teacher_targets(
        q_values=torch.tensor([[0.1, 0.9, 0.8]], dtype=torch.float32),
        safe_mask=torch.tensor([[True, False, True]], dtype=torch.bool),
    )

    assert teacher_actions.tolist() == [2]
    assert teacher_valid.tolist() == [True]
    assert stats["greedy_unsafe_rate"] == 1.0


def test_safe_greedy_teacher_targets_returns_no_teacher_when_no_safe_action() -> None:
    teacher_actions, teacher_valid, stats = safe_greedy_teacher_targets(
        q_values=torch.tensor([[0.1, 0.9, 0.8]], dtype=torch.float32),
        safe_mask=torch.tensor([[False, False, False]], dtype=torch.bool),
    )

    assert teacher_actions.tolist() == [1]
    assert teacher_valid.tolist() == [False]
    assert stats["no_safe_action_rate"] == 1.0


def test_near_miss_replay_mask_marks_small_gap_high_hunger_teacher_valid_rows() -> None:
    mask = near_miss_replay_mask(
        q_values=torch.tensor([[0.90, 0.86, 0.20], [0.90, 0.30, 0.10]], dtype=torch.float32),
        teacher_actions=torch.tensor([1, 1], dtype=torch.int64),
        teacher_valid=torch.tensor([True, True], dtype=torch.bool),
        hunger_ratio=torch.tensor([0.80, 0.40], dtype=torch.float32),
        gap_threshold=0.05,
        hunger_threshold=0.65,
    )

    assert mask.tolist() == [True, False]
