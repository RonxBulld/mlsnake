"""Device-resident replay buffer with optional prioritized sampling.

Transitions are stored as contiguous GPU tensors.  When PER is enabled
(``per_alpha > 0``), sampling uses ``torch.multinomial`` for proportional
prioritization and returns importance-sampling weights.  With
``per_alpha == 0`` the buffer falls back to uniform ``torch.randint``.
"""

from __future__ import annotations

from typing import Any

import torch


class GPUReplayBuffer:
    """Circular replay buffer with optional PER, fully device-resident.

    PER uses ``torch.multinomial`` for proportional sampling — no SumTree
    needed, and the entire priority bookkeeping stays on the GPU.
    """

    def __init__(
        self,
        capacity: int,
        obs_shape: tuple[int, ...],
        device: torch.device | str,
        dtype: torch.dtype = torch.uint8,
        *,
        per_alpha: float = 0.0,
        per_beta0: float = 0.4,
        per_beta_steps: int = 1_000_000,
        recency_bias: float = 0.0,
        recency_power: float = 1.0,
    ) -> None:
        if int(capacity) <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if not obs_shape:
            raise ValueError("obs_shape must be non-empty")

        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.obs_shape = tuple(int(v) for v in obs_shape)
        self.dtype = dtype
        self.pos = 0
        self._size = 0

        # Observation tensors: compact uint8 storage
        self.obs = torch.zeros(
            (self.capacity,) + self.obs_shape,
            dtype=self.dtype,
            device=self.device,
        )
        self.next_obs = torch.zeros_like(self.obs)

        # Scalar metadata: dtypes match the learning code expectations
        self.actions = torch.zeros((self.capacity,), dtype=torch.int64, device=self.device)
        self.rewards = torch.zeros((self.capacity,), dtype=torch.float32, device=self.device)
        self.dones = torch.zeros((self.capacity,), dtype=torch.bool, device=self.device)
        self.discounts = torch.ones((self.capacity,), dtype=torch.float32, device=self.device)

        # --- PER state ---
        # per_alpha == 0 → uniform sampling (no PER overhead)
        self._per_alpha = float(per_alpha)
        self._per_beta0 = float(per_beta0)
        self._per_beta_steps = int(max(1, per_beta_steps))
        # Stores p_i^alpha for each slot; only [:_size] are valid.
        self._priorities = torch.zeros(self.capacity, dtype=torch.float32, device=self.device)
        # Tracks the largest raw priority seen, used for new transitions.
        self._max_priority = 1.0
        # Monotonically increments each sample() call; drives beta annealing.
        self._sample_count = 0
        self._add_calls = 0
        self._stamps = torch.zeros(self.capacity, dtype=torch.int64, device=self.device)
        self._recency_bias = float(min(max(recency_bias, 0.0), 1.0))
        self._recency_power = float(max(0.0, recency_power))

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def size(self) -> int:
        """Return the number of valid transitions currently stored."""

        return int(self._size)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _normalize_batch(self, value: Any, *, dtype: torch.dtype) -> torch.Tensor:
        """Move/convert inputs into the buffer's device + dtype contract."""

        tensor = torch.as_tensor(value, device=self.device)
        if tensor.dtype != dtype:
            tensor = tensor.to(dtype=dtype)
        return tensor

    def _beta(self) -> float:
        """Return the current PER beta and advance the sample-call schedule."""

        frac = float(self._sample_count) / float(self._per_beta_steps)
        beta = min(1.0, self._per_beta0 + (1.0 - self._per_beta0) * frac)
        self._sample_count += 1
        return beta

    def _write_slice(
        self,
        start: int,
        end: int,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        discounts: torch.Tensor,
    ) -> None:
        """Write one contiguous chunk into storage tensors."""

        self.obs[start:end].copy_(obs)
        self.actions[start:end].copy_(actions)
        self.rewards[start:end].copy_(rewards)
        self.next_obs[start:end].copy_(next_obs)
        self.dones[start:end].copy_(dones)
        self.discounts[start:end].copy_(discounts)

    def _insert_recency_factors(self, count: int, *, prev_size: int) -> torch.Tensor:
        """Return recency multipliers for a batch of newly inserted items."""

        if count <= 0 or self._recency_bias <= 1e-12:
            return torch.ones((count,), dtype=torch.float32, device=self.device)

        factors = torch.full(
            (count,),
            1.0 + self._recency_bias,
            dtype=torch.float32,
            device=self.device,
        )
        if prev_size <= 0:
            factors[0] = 1.0
        return factors

    def _assign_max_priority(self, start: int, length: int, *, prev_size: int) -> None:
        """Give newly written positions the current max priority.

        New transitions always receive ``max_priority ** alpha`` so they
        are guaranteed to be sampled at least once before their real
        TD-error is known.
        """

        max_pa = self._max_priority ** self._per_alpha if self._per_alpha > 0 else 1.0
        values = max_pa * self._insert_recency_factors(length, prev_size=prev_size)
        stamps = torch.arange(
            self._add_calls,
            self._add_calls + length,
            dtype=torch.int64,
            device=self.device,
        )
        end = start + length
        if end <= self.capacity:
            self._priorities[start:end] = values
            self._stamps[start:end] = stamps
        else:
            split = self.capacity - start
            self._priorities[start : self.capacity] = values[:split]
            self._priorities[0 : end - self.capacity] = values[split:]
            self._stamps[start : self.capacity] = stamps[:split]
            self._stamps[0 : end - self.capacity] = stamps[split:]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_batch(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        discounts: torch.Tensor,
    ) -> None:
        """Insert one batched step worth of transitions into the circular buffer."""

        obs_t = self._normalize_batch(obs, dtype=self.dtype)
        next_obs_t = self._normalize_batch(next_obs, dtype=self.dtype)
        actions_t = self._normalize_batch(actions, dtype=torch.int64).reshape(-1)
        rewards_t = self._normalize_batch(rewards, dtype=torch.float32).reshape(-1)
        dones_t = self._normalize_batch(dones, dtype=torch.bool).reshape(-1)
        discounts_t = self._normalize_batch(discounts, dtype=torch.float32).reshape(-1)

        batch_size = int(obs_t.shape[0])
        if batch_size == 0:
            return

        expected_shape = (batch_size,) + self.obs_shape
        if tuple(obs_t.shape) != expected_shape:
            raise ValueError(f"obs shape mismatch: expected {expected_shape}, got {tuple(obs_t.shape)}")
        if tuple(next_obs_t.shape) != expected_shape:
            raise ValueError(
                f"next_obs shape mismatch: expected {expected_shape}, got {tuple(next_obs_t.shape)}"
            )
        for name, tensor in {
            "actions": actions_t,
            "rewards": rewards_t,
            "dones": dones_t,
            "discounts": discounts_t,
        }.items():
            if int(tensor.shape[0]) != batch_size:
                raise ValueError(
                    f"{name} batch mismatch: expected {batch_size}, got {int(tensor.shape[0])}"
                )

        # When the incoming batch is larger than capacity, only the newest slice
        # can remain in a circular buffer, so we keep the trailing transitions.
        prev_size = int(self._size)
        if batch_size >= self.capacity:
            obs_t = obs_t[-self.capacity :]
            actions_t = actions_t[-self.capacity :]
            rewards_t = rewards_t[-self.capacity :]
            next_obs_t = next_obs_t[-self.capacity :]
            dones_t = dones_t[-self.capacity :]
            discounts_t = discounts_t[-self.capacity :]
            self._write_slice(
                0,
                self.capacity,
                obs_t,
                actions_t,
                rewards_t,
                next_obs_t,
                dones_t,
                discounts_t,
            )
            self._assign_max_priority(0, self.capacity, prev_size=prev_size)
            self._add_calls += self.capacity
            self.pos = 0
            self._size = self.capacity
            return

        # Remember write start before advancing pos.
        write_start = self.pos
        end = self.pos + batch_size
        if end <= self.capacity:
            self._write_slice(
                self.pos,
                end,
                obs_t,
                actions_t,
                rewards_t,
                next_obs_t,
                dones_t,
                discounts_t,
            )
        else:
            split = self.capacity - self.pos
            self._write_slice(
                self.pos,
                self.capacity,
                obs_t[:split],
                actions_t[:split],
                rewards_t[:split],
                next_obs_t[:split],
                dones_t[:split],
                discounts_t[:split],
            )
            tail = batch_size - split
            self._write_slice(
                0,
                tail,
                obs_t[split:],
                actions_t[split:],
                rewards_t[split:],
                next_obs_t[split:],
                dones_t[split:],
                discounts_t[split:],
            )

        # Set max priority for newly inserted positions (handles wrap-around).
        self._assign_max_priority(write_start, batch_size, prev_size=prev_size)
        self._add_calls += batch_size

        self.pos = end % self.capacity
        self._size = min(self.capacity, self._size + batch_size)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Sample a batch, optionally weighted by PER priorities."""

        if self._size <= 0:
            raise AssertionError("cannot sample from an empty replay buffer")
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        size = int(self._size)
        bs = int(batch_size)

        if self._per_alpha <= 0:
            # ---- Uniform sampling (fast path, no PER overhead) ----
            indices = torch.randint(0, size, (bs,), device=self.device)
            weights = torch.ones(bs, dtype=torch.float32, device=self.device)
        else:
            # ---- Proportional PER via torch.multinomial ----
            probs = self._priorities[:size]
            probs_sum = probs.sum()

            if probs_sum <= 0:
                # Safety fallback (shouldn't happen after add_batch).
                indices = torch.randint(0, size, (bs,), device=self.device)
                weights = torch.ones(bs, dtype=torch.float32, device=self.device)
            else:
                indices = torch.multinomial(probs, bs, replacement=True)

                # Beta annealing: per_beta0 → 1.0 over per_beta_steps sample calls.
                beta = self._beta()

                # Importance-sampling correction weights.
                # w_i = (N * P_i)^(-beta), normalized so max(w) == 1.
                p_sampled = probs[indices]
                log_weights = -beta * torch.log(float(size) * p_sampled / probs_sum)
                # Shift by max for numerical stability, then exp.
                log_weights -= log_weights.max()
                weights = torch.exp(log_weights)

        return {
            "obs": self.obs.index_select(0, indices),
            "obs_next": self.next_obs.index_select(0, indices),
            "actions": self.actions.index_select(0, indices),
            "rewards": self.rewards.index_select(0, indices),
            "terminals": self.dones.index_select(0, indices),
            "discounts": self.discounts.index_select(0, indices),
            "weights": weights,
            "indices": indices,
        }

    def update_priorities(self, indices: torch.Tensor, td_errors: torch.Tensor) -> None:
        """Update priorities from TD-errors returned by the learning step.

        When ``per_alpha == 0`` this is a no-op (uniform sampling mode).
        """

        if self._per_alpha <= 0:
            return

        td = torch.as_tensor(td_errors, device=self.device).float()
        raw = td.abs() + 1e-6
        self._max_priority = max(self._max_priority, float(raw.max()))

        values = raw ** self._per_alpha
        if self._recency_bias > 1e-12 and self._size > 0:
            idx = torch.as_tensor(indices, device=self.device, dtype=torch.int64)
            age = float(self._add_calls) - self._stamps[idx].to(torch.float32)
            window = float(max(1, int(self._size)))
            r = 1.0 - torch.clamp(age / window, min=0.0, max=1.0)
            if self._recency_power != 1.0:
                r = torch.pow(r, self._recency_power)
            values = values * (1.0 + self._recency_bias * (2.0 * r - 1.0))

        self._priorities[indices] = values
