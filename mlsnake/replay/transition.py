"""Transition record for replay buffer storage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: bool
    # Discount multiplier used for bootstrapping:
    # - 1-step: discount = gamma
    # - n-step: discount = gamma ** n (or gamma ** k for truncated horizons)
    discount: float = 1.0
    # Optional replay-priority multiplier derived from hunger state.
    priority_scale: float = 1.0
    # Optional safe-greedy teacher metadata for auxiliary distillation.
    teacher_action: int = 0
    teacher_valid: bool = False
    # Optional episode-end failure-mode label applied after the episode closes.
    episode_outcome_code: int = 0
    episode_outcome_valid: bool = False
    # Optional next-state safety metadata for state-conditioned target logic.
    next_safe_mask: np.ndarray | None = None
    next_hunger_ratio: float = 0.0
    next_state_meta_valid: bool = False
