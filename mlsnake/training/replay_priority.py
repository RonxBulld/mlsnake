"""Helpers for optional hunger-conditioned replay-priority shaping."""

from __future__ import annotations

from typing import Any

import torch


def compute_hunger_ratio(prev_last_food_steps: int | float, max_starvation_steps: int) -> float:
    """Return a clamped hunger ratio from the previous starvation counter."""

    if int(max_starvation_steps) <= 0:
        return 0.0
    ratio = float(prev_last_food_steps) / float(max_starvation_steps)
    return min(1.0, max(0.0, ratio))


def compute_hunger_priority_scale(
    *,
    hunger_ratio: float,
    start_ratio: float,
    max_scale: float,
    starvation_scale: float,
    end_reason: str | None,
) -> float:
    """Return a scalar replay-priority multiplier from hunger state."""

    ratio = min(1.0, max(0.0, float(hunger_ratio)))
    scale = 1.0
    if ratio >= float(start_ratio):
        frac = (ratio - float(start_ratio)) / max(1e-8, 1.0 - float(start_ratio))
        frac = min(1.0, max(0.0, frac))
        scale = 1.0 + frac * (float(max_scale) - 1.0)
    if str(end_reason) == "starvation":
        scale *= float(starvation_scale)
    return max(1.0, float(scale))


def compute_hunger_priority_scale_batch(
    *,
    hunger_ratio: torch.Tensor,
    starvation_mask: torch.Tensor,
    start_ratio: float,
    max_scale: float,
    starvation_scale: float,
) -> torch.Tensor:
    """Vectorized hunger-priority multiplier for GPU-native runners."""

    hunger_ratio_t = torch.as_tensor(hunger_ratio, dtype=torch.float32)
    starvation_t = torch.as_tensor(
        starvation_mask,
        dtype=torch.bool,
        device=hunger_ratio_t.device,
    )
    ratio = torch.clamp(hunger_ratio_t, min=0.0, max=1.0)
    frac = torch.clamp(
        (ratio - float(start_ratio)) / max(1e-8, 1.0 - float(start_ratio)),
        min=0.0,
        max=1.0,
    )
    scales = 1.0 + frac * (float(max_scale) - 1.0)
    scales = torch.where(
        starvation_t,
        scales * float(starvation_scale),
        scales,
    )
    return torch.clamp(scales, min=1.0)


def summarize_priority_scales(
    *,
    priority_scales: torch.Tensor | list[float],
    starvation_mask: torch.Tensor | list[bool] | None = None,
) -> dict[str, float]:
    """Summarize replay-priority activation for logging."""

    scales = torch.as_tensor(priority_scales, dtype=torch.float32).reshape(-1)
    if int(scales.numel()) == 0:
        return {
            "hunger_priority_scale_mean": 1.0,
            "hunger_priority_active_rate": 0.0,
            "starvation_priority_rate": 0.0,
        }
    active = scales > (1.0 + 1e-6)
    starvation_rate = 0.0
    if starvation_mask is not None:
        starvation_t = torch.as_tensor(starvation_mask, dtype=torch.bool).reshape(-1)
        if int(starvation_t.numel()) != int(scales.numel()):
            raise ValueError(
                "starvation_mask size mismatch: "
                f"expected {int(scales.numel())}, got {int(starvation_t.numel())}"
            )
        starvation_rate = float(starvation_t.to(torch.float32).mean().item())
    return {
        "hunger_priority_scale_mean": float(scales.mean().item()),
        "hunger_priority_active_rate": float(active.to(torch.float32).mean().item()),
        "starvation_priority_rate": float(starvation_rate),
    }


def log_replay_priority_metrics(agent: Any, stats: dict[str, float]) -> None:
    """Write replay-priority metrics to TensorBoard when available."""

    logger = getattr(agent, "logger", None)
    if logger is None:
        return
    step = int(getattr(agent, "global_step", 0))
    try:
        metric_tags = {
            "hunger_priority_scale_mean": "replay/hunger_priority_scale_mean",
            "hunger_priority_active_rate": "replay/hunger_priority_active_rate",
            "starvation_priority_rate": "replay/starvation_priority_rate",
        }
        for key, tag in metric_tags.items():
            if key in stats:
                logger.add_scalar(tag, float(stats[key]), step)
    except Exception:
        pass


__all__ = [
    "compute_hunger_priority_scale",
    "compute_hunger_priority_scale_batch",
    "compute_hunger_ratio",
    "log_replay_priority_metrics",
    "summarize_priority_scales",
]
