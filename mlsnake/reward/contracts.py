"""Unified reward data contracts for scalar and batched execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class RewardContext:
    """Scalar reward inputs shared by CPU and runner-side finalize steps."""

    ate_food: bool
    terminated: bool
    reason: Optional[str]
    score: int
    prev_last_food_steps: int
    curr_distance: Optional[float]
    next_distance: Optional[float]
    shape_factor: float
    speed_factor: float
    ep_len: int = 0
    foods_this_ep: int = 0
    global_step: int = 0


@dataclass(frozen=True)
class RewardBreakdown:
    """Named reward components for logging, testing, and parity checks."""

    total: float
    food: float
    speed: float
    shape: float
    step: float
    death: float
    episode_short_penalty: float = 0.0
    episode_starvation_penalty: float = 0.0

    @property
    def final_total(self) -> float:
        return float(self.total + self.episode_short_penalty + self.episode_starvation_penalty)

    def to_dict(self) -> dict[str, float]:
        """Return the historical flat mapping used by env info payloads."""

        return {
            "total": float(self.total),
            "food": float(self.food),
            "speed": float(self.speed),
            "shape": float(self.shape),
            "step": float(self.step),
            "death": float(self.death),
            "episode_short_penalty": float(self.episode_short_penalty),
            "episode_starvation_penalty": float(self.episode_starvation_penalty),
            "final_total": float(self.final_total),
        }
