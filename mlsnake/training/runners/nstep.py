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
    priority_scale: float = 1.0
    teacher_action: int = 0
    teacher_valid: bool = False
    next_safe_mask: np.ndarray | None = None
    next_hunger_ratio: float = 0.0
    next_state_meta_valid: bool = False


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

        terminal_item = self._buf[effective_h - 1]

        discount = self.gamma ** float(effective_h)
        return Transition(
            obs=first.obs,
            action=int(first.action),
            reward=float(ret),
            next_obs=next_obs,
            done=terminal,
            discount=float(discount),
            priority_scale=max(
                1.0,
                max(float(self._buf[i].priority_scale) for i in range(effective_h)),
            ),
            teacher_action=next(
                (
                    int(self._buf[i].teacher_action)
                    for i in range(effective_h)
                    if bool(self._buf[i].teacher_valid)
                ),
                0,
            ),
            teacher_valid=any(bool(self._buf[i].teacher_valid) for i in range(effective_h)),
            next_safe_mask=(
                None
                if getattr(terminal_item, "next_safe_mask", None) is None
                else np.asarray(terminal_item.next_safe_mask, dtype=np.bool_).reshape(3)
            ),
            next_hunger_ratio=float(getattr(terminal_item, "next_hunger_ratio", 0.0)),
            next_state_meta_valid=bool(getattr(terminal_item, "next_state_meta_valid", False)),
        )


def batched_nstep_priority_scale(
    priority_scales: torch.Tensor,
    effective_n: torch.Tensor,
) -> torch.Tensor:
    """Compute per-env max replay-priority scale across the effective horizon."""

    if priority_scales.ndim != 2:
        raise ValueError(
            "priority_scales must have shape (n_step, batch), "
            f"got {tuple(priority_scales.shape)}"
        )
    if effective_n.ndim != 1:
        raise ValueError(f"effective_n must have shape (batch,), got {tuple(effective_n.shape)}")
    if int(priority_scales.shape[1]) != int(effective_n.shape[0]):
        raise ValueError(
            "priority_scales and effective_n batch mismatch: "
            f"{tuple(priority_scales.shape)} vs {tuple(effective_n.shape)}"
        )

    scales = priority_scales.to(dtype=torch.float32)
    steps = torch.arange(int(scales.shape[0]), device=scales.device, dtype=torch.int64).view(-1, 1)
    valid = steps < effective_n.view(1, -1)
    masked = torch.where(valid, scales, torch.ones_like(scales))
    return masked.max(dim=0).values


def batched_nstep_teacher_metadata(
    teacher_actions: torch.Tensor,
    teacher_valid: torch.Tensor,
    effective_n: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick the first valid teacher signal inside the effective horizon."""

    if teacher_actions.ndim != 2 or teacher_valid.ndim != 2:
        raise ValueError(
            "teacher tensors must have shape (n_step, batch), "
            f"got {tuple(teacher_actions.shape)} and {tuple(teacher_valid.shape)}"
        )
    if teacher_actions.shape != teacher_valid.shape:
        raise ValueError(
            "teacher_actions and teacher_valid must share shape, "
            f"got {tuple(teacher_actions.shape)} vs {tuple(teacher_valid.shape)}"
        )
    if effective_n.ndim != 1 or int(teacher_actions.shape[1]) != int(effective_n.shape[0]):
        raise ValueError(
            "teacher tensors and effective_n batch mismatch: "
            f"{tuple(teacher_actions.shape)} vs {tuple(effective_n.shape)}"
        )

    steps = torch.arange(int(teacher_actions.shape[0]), device=teacher_actions.device, dtype=torch.int64).view(-1, 1)
    within_horizon = steps < effective_n.view(1, -1)
    valid = teacher_valid.to(dtype=torch.bool) & within_horizon
    has_teacher = valid.any(dim=0)
    first_idx = valid.to(dtype=torch.int64).argmax(dim=0)
    chosen = teacher_actions.gather(0, first_idx.view(1, -1)).squeeze(0).to(torch.int64)
    chosen = torch.where(has_teacher, chosen, torch.zeros_like(chosen))
    return chosen, has_teacher


def batched_nstep_return(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    requested_n: torch.Tensor | None = None,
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

    if requested_n is None:
        requested_n_t = torch.full((batch_size,), n_step, dtype=torch.int64, device=device)
    else:
        requested_n_t = torch.as_tensor(
            requested_n,
            dtype=torch.int64,
            device=device,
        ).reshape(-1)
        if int(requested_n_t.numel()) == 1 and batch_size > 1:
            requested_n_t = requested_n_t.expand(batch_size)
        if int(requested_n_t.numel()) != batch_size:
            raise ValueError(
                "requested_n batch mismatch: "
                f"expected {batch_size}, got {int(requested_n_t.numel())}"
            )
        requested_n_t = requested_n_t.clamp_(1, n_step)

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
    valid_horizon = (
        torch.arange(n_step, device=device, dtype=torch.int64).view(-1, 1)
        < requested_n_t.view(1, -1)
    ).to(dtype=torch.float32)
    returns = (rewards_f * gamma_powers * alive_prefix * valid_horizon).sum(dim=0)

    first_done_mask = (
        dones_b
        & alive_prefix.to(dtype=torch.bool)
        & valid_horizon.to(dtype=torch.bool)
    )
    has_done = first_done_mask.any(dim=0)
    first_done_idx = first_done_mask.to(dtype=torch.int64).argmax(dim=0)
    effective_n = torch.where(
        has_done,
        first_done_idx + 1,
        requested_n_t,
    )
    discounts = torch.pow(
        torch.full((batch_size,), float(gamma), dtype=torch.float32, device=device),
        effective_n.to(dtype=torch.float32),
    )
    return returns, effective_n, discounts
