from __future__ import annotations

import torch

from mlsnake.training.action_mask import masked_epsilon_greedy_actions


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
