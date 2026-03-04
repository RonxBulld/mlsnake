"""n-step transition builder utilities for Snake DQN training loops."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from mlsnake.replay import Transition


@dataclass
class _StepItem:
    """One env-step record used to build n-step transitions."""

    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: bool  # True MDP terminal (not time-limit truncation unless configured)


class _NStepAdder:
    """Convert 1-step stream into n-step transitions (bootstrapping-ready)."""

    def __init__(self, n_step: int, gamma: float) -> None:
        self.n_step = int(max(1, n_step))
        self.gamma = float(gamma)
        self._buf: deque[_StepItem] = deque()

    def push(self, item: _StepItem) -> list[Transition]:
        self._buf.append(item)
        out: list[Transition] = []
        while len(self._buf) >= self.n_step:
            out.append(self._build_transition(horizon=self.n_step))
            self._buf.popleft()
        return out

    def flush(self) -> list[Transition]:
        out: list[Transition] = []
        while self._buf:
            out.append(self._build_transition(horizon=len(self._buf)))
            self._buf.popleft()
        return out

    def _build_transition(self, horizon: int) -> Transition:
        first = self._buf[0]

        ret = 0.0
        next_obs = self._buf[horizon - 1].next_obs
        terminal = bool(self._buf[horizon - 1].done)
        effective_h = int(horizon)

        for i in range(horizon):
            it = self._buf[i]
            ret += (self.gamma ** i) * float(it.reward)
            if bool(it.done):
                next_obs = it.next_obs
                terminal = True
                effective_h = i + 1
                break

        discount = self.gamma ** float(effective_h)
        return Transition(
            obs=first.obs,
            action=int(first.action),
            reward=float(ret),
            next_obs=next_obs,
            done=terminal,
            discount=float(discount),
        )
