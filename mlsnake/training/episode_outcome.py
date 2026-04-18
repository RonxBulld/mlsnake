"""Helpers for replay-time episode outcome labels and logging."""

from __future__ import annotations

from typing import Any

import torch


OUTCOME_UNKNOWN = 0
OUTCOME_HIT_WALL = 1
OUTCOME_HIT_SELF = 2
OUTCOME_STARVATION = 3

_OUTCOME_BY_REASON = {
    "hit_wall": OUTCOME_HIT_WALL,
    "hit_self": OUTCOME_HIT_SELF,
    "starvation": OUTCOME_STARVATION,
}


def outcome_code_from_reason(reason: Any) -> int:
    """Map a terminal reason into the compact replay outcome code space."""

    if reason is None:
        return OUTCOME_UNKNOWN
    return int(_OUTCOME_BY_REASON.get(str(reason), OUTCOME_UNKNOWN))


def outcome_codes_from_reason_codes(reason_codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert tensor-env reason codes into replay-compatible labels."""

    codes = torch.as_tensor(reason_codes, dtype=torch.int64)
    valid = (codes >= OUTCOME_HIT_WALL) & (codes <= OUTCOME_STARVATION)
    normalized = torch.where(valid, codes, torch.zeros_like(codes))
    return normalized.to(torch.int64), valid.to(torch.bool)


def summarize_episode_outcomes(
    outcome_codes: torch.Tensor | list[int],
    outcome_valid: torch.Tensor | list[bool],
) -> dict[str, float]:
    """Summarize replay outcome coverage for logging."""

    codes = torch.as_tensor(outcome_codes, dtype=torch.int64).reshape(-1)
    valid = torch.as_tensor(outcome_valid, dtype=torch.bool).reshape(-1)
    if int(codes.numel()) != int(valid.numel()):
        raise ValueError(
            "outcome code and validity size mismatch: "
            f"{int(codes.numel())} vs {int(valid.numel())}"
        )
    if int(codes.numel()) <= 0:
        return {
            "episode_outcome_labeled_rate": 0.0,
            "episode_outcome_hit_wall_rate": 0.0,
            "episode_outcome_hit_self_rate": 0.0,
            "episode_outcome_starvation_rate": 0.0,
        }

    wall = valid & (codes == OUTCOME_HIT_WALL)
    self_hit = valid & (codes == OUTCOME_HIT_SELF)
    starvation = valid & (codes == OUTCOME_STARVATION)
    valid_f = valid.to(torch.float32)
    return {
        "episode_outcome_labeled_rate": float(valid_f.mean().item()),
        "episode_outcome_hit_wall_rate": float(wall.to(torch.float32).mean().item()),
        "episode_outcome_hit_self_rate": float(self_hit.to(torch.float32).mean().item()),
        "episode_outcome_starvation_rate": float(starvation.to(torch.float32).mean().item()),
    }


def log_episode_outcome_metrics(agent: Any, stats: dict[str, float]) -> None:
    """Write replay outcome summary scalars when TensorBoard is available."""

    logger = getattr(agent, "logger", None)
    if logger is None:
        return

    step = int(getattr(agent, "global_step", 0))
    tag_map = {
        "episode_outcome_labeled_rate": "replay/episode_outcome_labeled_rate",
        "episode_outcome_hit_wall_rate": "replay/episode_outcome_hit_wall_rate",
        "episode_outcome_hit_self_rate": "replay/episode_outcome_hit_self_rate",
        "episode_outcome_starvation_rate": "replay/episode_outcome_starvation_rate",
    }
    try:
        for key, tag in tag_map.items():
            if key in stats:
                logger.add_scalar(tag, float(stats[key]), step)
    except Exception:
        pass


__all__ = [
    "OUTCOME_HIT_SELF",
    "OUTCOME_HIT_WALL",
    "OUTCOME_STARVATION",
    "OUTCOME_UNKNOWN",
    "log_episode_outcome_metrics",
    "outcome_code_from_reason",
    "outcome_codes_from_reason_codes",
    "summarize_episode_outcomes",
]
