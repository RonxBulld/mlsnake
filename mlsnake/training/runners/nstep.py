"""n-step transition builder utilities for Snake DQN training loops."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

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


def batched_nstep_return(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute n-step returns for a batch of trajectories on one device.

    The helper mirrors ``_NStepAdder._build_transition`` for the reward/discount
    part of the contract while keeping the computation vectorized for GPU usage.
    """

    if rewards.ndim != 2:
        raise ValueError(f"rewards must have shape (n_step, batch), got {tuple(rewards.shape)}")
    if dones.ndim != 2:
        raise ValueError(f"dones must have shape (n_step, batch), got {tuple(dones.shape)}")
    if rewards.shape != dones.shape:
        raise ValueError(
            "rewards and dones must share shape, "
            f"got {tuple(rewards.shape)} vs {tuple(dones.shape)}"
        )

    n_step, batch_size = (int(rewards.shape[0]), int(rewards.shape[1]))
    if n_step <= 0 or batch_size <= 0:
        raise ValueError(f"rewards must be non-empty, got {tuple(rewards.shape)}")

    rewards_f = rewards.to(dtype=torch.float32)
    dones_b = dones.to(dtype=torch.bool)
    device = rewards_f.device

    # n=1 is the critical path today, so keep the fast path obvious and cheap.
    if n_step == 1:
        effective_n = torch.ones((batch_size,), dtype=torch.int64, device=device)
        discounts = torch.full((batch_size,), float(gamma), dtype=torch.float32, device=device)
        return rewards_f[0], effective_n, discounts

    # ``alive_prefix[i]`` is 1 when no earlier step terminated, so reward_i is
    # included even if ``done[i]`` is true, matching the scalar CPU adder.
    prefix_inputs = torch.cat(
        [
            torch.ones((1, batch_size), dtype=torch.float32, device=device),
            (~dones_b[:-1]).to(dtype=torch.float32),
        ],
        dim=0,
    )
    alive_prefix = torch.cumprod(prefix_inputs, dim=0)

    gamma_powers = torch.pow(
        torch.full((n_step,), float(gamma), dtype=torch.float32, device=device),
        torch.arange(n_step, dtype=torch.float32, device=device),
    ).view(n_step, 1)
    returns = (rewards_f * gamma_powers * alive_prefix).sum(dim=0)

    first_done_mask = dones_b & alive_prefix.to(dtype=torch.bool)
    has_done = first_done_mask.any(dim=0)
    first_done_idx = first_done_mask.to(dtype=torch.int64).argmax(dim=0)
    effective_n = torch.where(
        has_done,
        first_done_idx + 1,
        torch.full((batch_size,), n_step, dtype=torch.int64, device=device),
    )
    discounts = torch.pow(
        torch.full((batch_size,), float(gamma), dtype=torch.float32, device=device),
        effective_n.to(dtype=torch.float32),
    )
    return returns, effective_n, discounts
