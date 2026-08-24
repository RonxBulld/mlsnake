"""Shared helpers for action safety stats, masking, and exploration control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class SafetyAwareEpsilonState:
    """Pure controller output for safety-aware epsilon scheduling."""

    ema_greedy_unsafe_rate: float
    effective_epsilon: float
    epsilon_boost: float


def mask_application_probability(
    *,
    step: int,
    start_prob: float,
    end_prob: float,
    start_step: int,
    end_step: int,
) -> float:
    """Return the current action-mask application probability."""

    if not (0.0 <= float(start_prob) <= 1.0):
        raise ValueError(f"start_prob must be in [0, 1], got {start_prob}")
    if not (0.0 <= float(end_prob) <= 1.0):
        raise ValueError(f"end_prob must be in [0, 1], got {end_prob}")
    if int(end_step) < int(start_step):
        raise ValueError(
            f"end_step must be >= start_step, got start={start_step}, end={end_step}"
        )

    curr_step = int(step)
    first_step = int(start_step)
    last_step = int(end_step)
    if curr_step <= first_step:
        return float(start_prob)
    if curr_step >= last_step:
        return float(end_prob)
    if last_step == first_step:
        return float(end_prob)

    frac = (curr_step - first_step) / float(last_step - first_step)
    frac = min(1.0, max(0.0, frac))
    return float(start_prob) + frac * (float(end_prob) - float(start_prob))


def _safe_rate(mask: torch.Tensor) -> float:
    """Return the mean rate for a boolean mask."""

    if int(mask.numel()) == 0:
        return 0.0
    return float(mask.to(torch.float32).mean().item())


def _validate_q_values(
    q_values: torch.Tensor,
    *,
    n_actions: int | None = None,
) -> int:
    """Validate the common ``(B, A)`` Q-value contract."""

    if q_values.ndim != 2:
        raise ValueError(f"q_values must have shape (B, A), got {tuple(q_values.shape)}")
    if n_actions is not None and int(q_values.shape[1]) != int(n_actions):
        raise ValueError(
            f"q_values action dim mismatch: expected {n_actions}, got {int(q_values.shape[1])}"
        )
    return int(q_values.shape[0])


def _coerce_safe_mask(q_values: torch.Tensor, safe_mask: torch.Tensor) -> torch.Tensor:
    """Convert and validate a safety mask against the Q-value batch."""

    mask = torch.as_tensor(safe_mask, dtype=torch.bool, device=q_values.device)
    if tuple(mask.shape) != tuple(q_values.shape):
        raise ValueError(
            "safe_mask shape mismatch: "
            f"expected {tuple(q_values.shape)}, got {tuple(mask.shape)}"
        )
    return mask


def epsilon_greedy_actions(
    *,
    q_values: torch.Tensor,
    epsilon: float,
    n_actions: int,
) -> torch.Tensor:
    """Choose batched epsilon-greedy actions without safety masking."""

    batch_size = _validate_q_values(q_values, n_actions=n_actions)
    greedy_actions = q_values.argmax(dim=1).to(torch.int64)
    if float(epsilon) <= 0.0:
        return greedy_actions

    device = q_values.device
    random_actions = torch.randint(0, int(n_actions), (batch_size,), device=device)
    random_mask = torch.rand((batch_size,), device=device) < float(epsilon)
    if bool(torch.all(random_mask)):
        return random_actions
    return torch.where(random_mask, random_actions, greedy_actions)


def summarize_action_safety(
    *,
    q_values: torch.Tensor,
    safe_mask: torch.Tensor,
) -> dict[str, float]:
    """Summarize immediate greedy-action safety without changing actions."""

    _validate_q_values(q_values)
    safe_mask_t = _coerce_safe_mask(q_values, safe_mask)
    any_safe = safe_mask_t.any(dim=1)
    greedy_actions = q_values.argmax(dim=1)
    greedy_safe = safe_mask_t.gather(1, greedy_actions.view(-1, 1)).squeeze(1)
    greedy_unsafe = any_safe & (~greedy_safe)
    greedy_unsafe_rate = _safe_rate(greedy_unsafe)
    return {
        "greedy_unsafe_rate": greedy_unsafe_rate,
        # Keep the legacy name so existing dashboards/tests remain compatible.
        "masked_step_rate": greedy_unsafe_rate,
        "no_safe_action_rate": _safe_rate(~any_safe),
    }


def safe_greedy_teacher_targets(
    *,
    q_values: torch.Tensor,
    safe_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Return teacher actions for greedy-unsafe states with safe alternatives."""

    _validate_q_values(q_values)
    safe_mask_t = _coerce_safe_mask(q_values, safe_mask)
    any_safe = safe_mask_t.any(dim=1)
    greedy_actions = q_values.argmax(dim=1).to(torch.int64)
    greedy_safe = safe_mask_t.gather(1, greedy_actions.view(-1, 1)).squeeze(1)
    teacher_valid = any_safe & (~greedy_safe)

    safe_only_q = q_values.masked_fill(~safe_mask_t, float("-inf"))
    safe_actions = torch.where(
        any_safe,
        safe_only_q.argmax(dim=1).to(torch.int64),
        greedy_actions,
    )
    teacher_actions = torch.where(teacher_valid, safe_actions, greedy_actions)
    stats = summarize_action_safety(q_values=q_values, safe_mask=safe_mask_t)
    return teacher_actions, teacher_valid.to(torch.bool), stats


def near_miss_replay_mask(
    *,
    q_values: torch.Tensor,
    teacher_actions: torch.Tensor,
    teacher_valid: torch.Tensor,
    hunger_ratio: torch.Tensor,
    gap_threshold: float,
    hunger_threshold: float,
) -> torch.Tensor:
    """Mark greedy-unsafe high-hunger states whose safe/unsafe Q gap is still small."""

    _validate_q_values(q_values)
    teacher_actions_t = torch.as_tensor(
        teacher_actions,
        dtype=torch.int64,
        device=q_values.device,
    ).reshape(-1)
    teacher_valid_t = torch.as_tensor(
        teacher_valid,
        dtype=torch.bool,
        device=q_values.device,
    ).reshape(-1)
    hunger_ratio_t = torch.as_tensor(
        hunger_ratio,
        dtype=torch.float32,
        device=q_values.device,
    ).reshape(-1)
    batch_size = int(q_values.shape[0])
    if (
        int(teacher_actions_t.numel()) != batch_size
        or int(teacher_valid_t.numel()) != batch_size
        or int(hunger_ratio_t.numel()) != batch_size
    ):
        raise ValueError("near-miss metadata batch sizes must match q_values")

    greedy_actions = q_values.argmax(dim=1)
    greedy_q = q_values.gather(1, greedy_actions.view(-1, 1)).squeeze(1)
    teacher_q = q_values.gather(1, teacher_actions_t.view(-1, 1)).squeeze(1)
    gap = (greedy_q - teacher_q).abs()
    return teacher_valid_t & (hunger_ratio_t >= float(hunger_threshold)) & (gap <= float(gap_threshold))


def update_safety_aware_epsilon(
    *,
    base_epsilon: float,
    greedy_unsafe_rate: float,
    ema_value: float | None,
    trigger_rate: float,
    epsilon_boost: float,
    epsilon_max: float,
    ema_alpha: float,
) -> SafetyAwareEpsilonState:
    """Return the next safety-aware epsilon state from pure scalar inputs."""

    if not (0.0 <= float(trigger_rate) < 1.0):
        raise ValueError(f"trigger_rate must be in [0, 1), got {trigger_rate}")
    if float(epsilon_boost) < 0.0:
        raise ValueError(f"epsilon_boost must be >= 0, got {epsilon_boost}")
    if not (0.0 < float(ema_alpha) <= 1.0):
        raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")

    rate = min(1.0, max(0.0, float(greedy_unsafe_rate)))
    if ema_value is None:
        ema_rate = rate
    else:
        ema_rate = (1.0 - float(ema_alpha)) * float(ema_value) + float(ema_alpha) * rate
    ema_rate = min(1.0, max(0.0, ema_rate))

    effective_epsilon = float(base_epsilon)
    if ema_rate > float(trigger_rate) and float(epsilon_boost) > 0.0:
        frac = (ema_rate - float(trigger_rate)) / max(1e-6, 1.0 - float(trigger_rate))
        effective_epsilon = min(
            float(epsilon_max),
            float(base_epsilon) + float(epsilon_boost) * frac,
        )

    final_epsilon = max(float(base_epsilon), float(effective_epsilon))
    return SafetyAwareEpsilonState(
        ema_greedy_unsafe_rate=float(ema_rate),
        effective_epsilon=float(final_epsilon),
        epsilon_boost=float(final_epsilon - float(base_epsilon)),
    )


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

    batch_size = _validate_q_values(q_values, n_actions=n_actions)
    device = q_values.device
    safe_mask = _coerce_safe_mask(q_values, safe_mask)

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

    stats = summarize_action_safety(q_values=q_values, safe_mask=safe_mask)
    stats["masked_step_rate"] = _safe_rate(masked_override)
    stats["greedy_unsafe_rate"] = _safe_rate(masked_override)
    stats["hunger_bias_rate"] = _safe_rate(hunger_active)
    return chosen_actions.to(torch.int64), stats


def log_action_safety_metrics(agent: Any, stats: dict[str, float]) -> None:
    """Write safety metrics to TensorBoard when a logger is available."""

    logger = getattr(agent, "logger", None)
    if logger is None:
        return
    step = int(getattr(agent, "global_step", 0))
    try:
        metric_tags = {
            "mask_apply_rate": "safety/mask_apply_rate",
            "masked_step_rate": "safety/masked_step_rate",
            "greedy_unsafe_rate": "safety/greedy_unsafe_rate",
            "no_safe_action_rate": "safety/no_safe_action_rate",
            "hunger_bias_rate": "safety/hunger_bias_rate",
            "effective_epsilon": "safety/effective_epsilon",
            "epsilon_boost": "safety/epsilon_boost",
        }
        for key, tag in metric_tags.items():
            if key in stats:
                logger.add_scalar(tag, float(stats[key]), step)
    except Exception:
        pass


__all__ = [
    "SafetyAwareEpsilonState",
    "epsilon_greedy_actions",
    "log_action_safety_metrics",
    "mask_application_probability",
    "masked_epsilon_greedy_actions",
    "near_miss_replay_mask",
    "safe_greedy_teacher_targets",
    "summarize_action_safety",
    "update_safety_aware_epsilon",
]
