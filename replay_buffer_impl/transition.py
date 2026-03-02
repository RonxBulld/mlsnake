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
