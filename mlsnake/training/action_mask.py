"""Shared helpers for optional training-time action safety constraints."""

from __future__ import annotations

from typing import Any

import torch


def _safe_rate(mask: torch.Tensor) -> float:
    """Return the mean rate for a boolean mask."""

    if int(mask.numel()) == 0:
        return 0.0
    return float(mask.to(torch.float32).mean().item())


def masked_epsilon_greedy_actions(
    *,
    q_values: torch.Tensor,
    epsilon: float,
    n_actions: int,
    safe_mask: torch.Tensor,
    hunger_ratio: torch.Tensor | None,
    mask_hunger_bias: bool,
    mask_hunger_ratio: float,
    mask_food_distance_bonus: float,
    distance_delta: torch.Tensor | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Choose actions with optional safety masking and hunger-aware tie-breaks.

    ``safe_mask`` marks actions that do not cause an immediate wall/self death.
    When no safe action exists, the function falls back to the original greedy or
    random branch so the behavior stays defined for every state.
    """

    if q_values.ndim != 2:
        raise ValueError(f"q_values must have shape (B, A), got {tuple(q_values.shape)}")
    if int(q_values.shape[1]) != int(n_actions):
        raise ValueError(
            f"q_values action dim mismatch: expected {n_actions}, got {int(q_values.shape[1])}"
        )

    device = q_values.device
    batch_size = int(q_values.shape[0])
    safe_mask = torch.as_tensor(safe_mask, dtype=torch.bool, device=device)
    if tuple(safe_mask.shape) != tuple(q_values.shape):
        raise ValueError(
            "safe_mask shape mismatch: "
            f"expected {tuple(q_values.shape)}, got {tuple(safe_mask.shape)}"
        )

    any_safe = safe_mask.any(dim=1)
    greedy_actions = q_values.argmax(dim=1)
    greedy_safe = safe_mask.gather(1, greedy_actions.view(-1, 1)).squeeze(1)

    adjusted_q = q_values.masked_fill(~safe_mask, float("-inf"))
    hunger_active = torch.zeros((batch_size,), dtype=torch.bool, device=device)
    if (
        bool(mask_hunger_bias)
        and hunger_ratio is not None
        and distance_delta is not None
        and float(mask_food_distance_bonus) != 0.0
    ):
        hunger_ratio_t = torch.as_tensor(hunger_ratio, dtype=torch.float32, device=device).reshape(-1)
        distance_delta_t = torch.as_tensor(
            distance_delta,
            dtype=torch.float32,
            device=device,
        )
        if int(hunger_ratio_t.numel()) != batch_size:
            raise ValueError(
                "hunger_ratio shape mismatch: "
                f"expected {batch_size}, got {int(hunger_ratio_t.numel())}"
            )
        if tuple(distance_delta_t.shape) != tuple(q_values.shape):
            raise ValueError(
                "distance_delta shape mismatch: "
                f"expected {tuple(q_values.shape)}, got {tuple(distance_delta_t.shape)}"
            )

        hunger_active = any_safe & (hunger_ratio_t >= float(mask_hunger_ratio))
        if bool(hunger_active.any()):
            adjusted_q = torch.where(
                hunger_active.view(-1, 1),
                adjusted_q + float(mask_food_distance_bonus) * distance_delta_t,
                adjusted_q,
            )
            adjusted_q = adjusted_q.masked_fill(~safe_mask, float("-inf"))

    safe_greedy_actions = torch.where(
        any_safe,
        adjusted_q.argmax(dim=1),
        greedy_actions,
    )
    masked_override = any_safe & (~greedy_safe)

    random_actions = torch.randint(0, int(n_actions), (batch_size,), device=device)
    if bool(any_safe.any()):
        safe_probs = safe_mask[any_safe].to(torch.float32)
        random_actions[any_safe] = torch.multinomial(safe_probs, 1).squeeze(1)

    if float(epsilon) > 0.0:
        random_mask = torch.rand((batch_size,), device=device) < float(epsilon)
        chosen_actions = torch.where(random_mask, random_actions, safe_greedy_actions)
    else:
        chosen_actions = safe_greedy_actions

    stats = {
        "masked_step_rate": _safe_rate(masked_override),
        "no_safe_action_rate": _safe_rate(~any_safe),
        "hunger_bias_rate": _safe_rate(hunger_active),
    }
    return chosen_actions.to(torch.int64), stats


def log_action_safety_metrics(agent: Any, stats: dict[str, float]) -> None:
    """Write safety metrics to TensorBoard when a logger is available."""

    logger = getattr(agent, "logger", None)
    if logger is None:
        return
    step = int(getattr(agent, "global_step", 0))
    try:
        logger.add_scalar("safety/masked_step_rate", float(stats["masked_step_rate"]), step)
        logger.add_scalar(
            "safety/no_safe_action_rate",
            float(stats["no_safe_action_rate"]),
            step,
        )
        logger.add_scalar("safety/hunger_bias_rate", float(stats["hunger_bias_rate"]), step)
    except Exception:
        pass


__all__ = ["log_action_safety_metrics", "masked_epsilon_greedy_actions"]
