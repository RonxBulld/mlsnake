"""Device-resident replay buffer with optional prioritized sampling.

Transitions are stored as contiguous GPU tensors.  When PER is enabled
(``per_alpha > 0``), sampling uses ``torch.multinomial`` for proportional
prioritization and returns importance-sampling weights.  With
``per_alpha == 0`` the buffer falls back to uniform ``torch.randint``.
"""

from __future__ import annotations

from typing import Any

import torch

from .outcome_sampling import allocate_outcome_counts, normalize_outcome_shares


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
        use_episode_outcome_stratified_replay: bool = False,
        episode_outcome_replay_fraction: float = 0.30,
        episode_outcome_hit_wall_share: float = 0.35,
        episode_outcome_hit_self_share: float = 0.35,
        episode_outcome_starvation_share: float = 0.30,
        episode_outcome_min_bucket_size: int = 256,
        use_near_miss_replay: bool = False,
        near_miss_replay_fraction: float = 0.20,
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
        self.priority_scales = torch.ones((self.capacity,), dtype=torch.float32, device=self.device)
        self.teacher_actions = torch.zeros((self.capacity,), dtype=torch.int64, device=self.device)
        self.teacher_valid = torch.zeros((self.capacity,), dtype=torch.bool, device=self.device)
        self.near_miss = torch.zeros((self.capacity,), dtype=torch.bool, device=self.device)
        self.episode_outcome_codes = torch.zeros((self.capacity,), dtype=torch.int64, device=self.device)
        self.episode_outcome_valid = torch.zeros((self.capacity,), dtype=torch.bool, device=self.device)
        self.next_safe_masks = torch.zeros((self.capacity, 3), dtype=torch.bool, device=self.device)
        self.next_hunger_ratios = torch.zeros((self.capacity,), dtype=torch.float32, device=self.device)
        self.next_state_meta_valid = torch.zeros((self.capacity,), dtype=torch.bool, device=self.device)
        self.food_within_k_labels = torch.zeros((self.capacity,), dtype=torch.bool, device=self.device)
        self.survival_horizon_labels = torch.zeros((self.capacity,), dtype=torch.bool, device=self.device)
        self.aux_target_valid = torch.zeros((self.capacity,), dtype=torch.bool, device=self.device)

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
        self._use_episode_outcome_stratified_replay = bool(use_episode_outcome_stratified_replay)
        self._episode_outcome_replay_fraction = float(
            min(max(episode_outcome_replay_fraction, 0.0), 1.0)
        )
        self._episode_outcome_min_bucket_size = int(max(1, episode_outcome_min_bucket_size))
        self._episode_outcome_shares = normalize_outcome_shares(
            episode_outcome_hit_wall_share,
            episode_outcome_hit_self_share,
            episode_outcome_starvation_share,
        )
        self._use_near_miss_replay = bool(use_near_miss_replay)
        self._near_miss_replay_fraction = float(
            min(max(near_miss_replay_fraction, 0.0), 1.0)
        )
        self.last_sample_stats = {"stratified_sample_fraction": 0.0}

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

    def _assign_max_priority(
        self,
        start: int,
        length: int,
        *,
        prev_size: int,
        priority_scales: torch.Tensor | None = None,
    ) -> None:
        """Give newly written positions the current max priority.

        New transitions always receive ``max_priority ** alpha`` so they
        are guaranteed to be sampled at least once before their real
        TD-error is known.
        """

        max_pa = self._max_priority ** self._per_alpha if self._per_alpha > 0 else 1.0
        scales = (
            torch.ones((length,), dtype=torch.float32, device=self.device)
            if priority_scales is None
            else torch.clamp(priority_scales.to(dtype=torch.float32, device=self.device), min=1.0)
        )
        values = max_pa * scales * self._insert_recency_factors(length, prev_size=prev_size)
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
            self.priority_scales[start:end] = scales
        else:
            split = self.capacity - start
            self._priorities[start : self.capacity] = values[:split]
            self._priorities[0 : end - self.capacity] = values[split:]
            self._stamps[start : self.capacity] = stamps[:split]
            self._stamps[0 : end - self.capacity] = stamps[split:]
            self.priority_scales[start : self.capacity] = scales[:split]
            self.priority_scales[0 : end - self.capacity] = scales[split:]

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
        priority_scales: torch.Tensor | None = None,
        teacher_actions: torch.Tensor | None = None,
        teacher_valid: torch.Tensor | None = None,
        near_miss: torch.Tensor | None = None,
        episode_outcome_codes: torch.Tensor | None = None,
        episode_outcome_valid: torch.Tensor | None = None,
        next_safe_masks: torch.Tensor | None = None,
        next_hunger_ratios: torch.Tensor | None = None,
        next_state_meta_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Insert one batched step worth of transitions into the circular buffer."""

        obs_t = self._normalize_batch(obs, dtype=self.dtype)
        next_obs_t = self._normalize_batch(next_obs, dtype=self.dtype)
        actions_t = self._normalize_batch(actions, dtype=torch.int64).reshape(-1)
        rewards_t = self._normalize_batch(rewards, dtype=torch.float32).reshape(-1)
        dones_t = self._normalize_batch(dones, dtype=torch.bool).reshape(-1)
        discounts_t = self._normalize_batch(discounts, dtype=torch.float32).reshape(-1)
        priority_scales_t = (
            torch.ones((int(obs_t.shape[0]),), dtype=torch.float32, device=self.device)
            if priority_scales is None
            else self._normalize_batch(priority_scales, dtype=torch.float32).reshape(-1)
        )
        teacher_actions_t = (
            torch.zeros((int(obs_t.shape[0]),), dtype=torch.int64, device=self.device)
            if teacher_actions is None
            else self._normalize_batch(teacher_actions, dtype=torch.int64).reshape(-1)
        )
        teacher_valid_t = (
            torch.zeros((int(obs_t.shape[0]),), dtype=torch.bool, device=self.device)
            if teacher_valid is None
            else self._normalize_batch(teacher_valid, dtype=torch.bool).reshape(-1)
        )
        near_miss_t = (
            torch.zeros((int(obs_t.shape[0]),), dtype=torch.bool, device=self.device)
            if near_miss is None
            else self._normalize_batch(near_miss, dtype=torch.bool).reshape(-1)
        )
        episode_outcome_codes_t = (
            torch.zeros((int(obs_t.shape[0]),), dtype=torch.int64, device=self.device)
            if episode_outcome_codes is None
            else self._normalize_batch(episode_outcome_codes, dtype=torch.int64).reshape(-1)
        )
        episode_outcome_valid_t = (
            torch.zeros((int(obs_t.shape[0]),), dtype=torch.bool, device=self.device)
            if episode_outcome_valid is None
            else self._normalize_batch(episode_outcome_valid, dtype=torch.bool).reshape(-1)
        )
        next_safe_masks_t = (
            torch.zeros((int(obs_t.shape[0]), 3), dtype=torch.bool, device=self.device)
            if next_safe_masks is None
            else self._normalize_batch(next_safe_masks, dtype=torch.bool)
        )
        next_hunger_ratios_t = (
            torch.zeros((int(obs_t.shape[0]),), dtype=torch.float32, device=self.device)
            if next_hunger_ratios is None
            else self._normalize_batch(next_hunger_ratios, dtype=torch.float32).reshape(-1)
        )
        next_state_meta_valid_t = (
            torch.zeros((int(obs_t.shape[0]),), dtype=torch.bool, device=self.device)
            if next_state_meta_valid is None
            else self._normalize_batch(next_state_meta_valid, dtype=torch.bool).reshape(-1)
        )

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
            "priority_scales": priority_scales_t,
            "teacher_actions": teacher_actions_t,
            "teacher_valid": teacher_valid_t,
            "near_miss": near_miss_t,
            "episode_outcome_codes": episode_outcome_codes_t,
            "episode_outcome_valid": episode_outcome_valid_t,
            "next_hunger_ratios": next_hunger_ratios_t,
            "next_state_meta_valid": next_state_meta_valid_t,
        }.items():
            if int(tensor.shape[0]) != batch_size:
                raise ValueError(
                    f"{name} batch mismatch: expected {batch_size}, got {int(tensor.shape[0])}"
                )
        if tuple(next_safe_masks_t.shape) != (batch_size, 3):
            raise ValueError(
                "next_safe_masks shape mismatch: "
                f"expected {(batch_size, 3)}, got {tuple(next_safe_masks_t.shape)}"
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
            priority_scales_t = priority_scales_t[-self.capacity :]
            teacher_actions_t = teacher_actions_t[-self.capacity :]
            teacher_valid_t = teacher_valid_t[-self.capacity :]
            near_miss_t = near_miss_t[-self.capacity :]
            episode_outcome_codes_t = episode_outcome_codes_t[-self.capacity :]
            episode_outcome_valid_t = episode_outcome_valid_t[-self.capacity :]
            next_safe_masks_t = next_safe_masks_t[-self.capacity :]
            next_hunger_ratios_t = next_hunger_ratios_t[-self.capacity :]
            next_state_meta_valid_t = next_state_meta_valid_t[-self.capacity :]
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
            self.teacher_actions[: self.capacity].copy_(teacher_actions_t)
            self.teacher_valid[: self.capacity].copy_(teacher_valid_t)
            self.near_miss[: self.capacity].copy_(near_miss_t)
            self.episode_outcome_codes[: self.capacity].copy_(episode_outcome_codes_t)
            self.episode_outcome_valid[: self.capacity].copy_(episode_outcome_valid_t)
            self.next_safe_masks[: self.capacity].copy_(next_safe_masks_t)
            self.next_hunger_ratios[: self.capacity].copy_(next_hunger_ratios_t)
            self.next_state_meta_valid[: self.capacity].copy_(next_state_meta_valid_t)
            self.aux_target_valid[: self.capacity] = False
            self._assign_max_priority(
                0,
                self.capacity,
                prev_size=prev_size,
                priority_scales=priority_scales_t,
            )
            self._add_calls += self.capacity
            self.pos = 0
            self._size = self.capacity
            return torch.arange(self.capacity, dtype=torch.int64, device=self.device)

        # Remember write start before advancing pos.
        write_start = self.pos
        end = self.pos + batch_size
        written_indices = (torch.arange(batch_size, device=self.device, dtype=torch.int64) + int(write_start)) % int(self.capacity)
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
            self.teacher_actions[self.pos:end].copy_(teacher_actions_t)
            self.teacher_valid[self.pos:end].copy_(teacher_valid_t)
            self.near_miss[self.pos:end].copy_(near_miss_t)
            self.episode_outcome_codes[self.pos:end].copy_(episode_outcome_codes_t)
            self.episode_outcome_valid[self.pos:end].copy_(episode_outcome_valid_t)
            self.next_safe_masks[self.pos:end].copy_(next_safe_masks_t)
            self.next_hunger_ratios[self.pos:end].copy_(next_hunger_ratios_t)
            self.next_state_meta_valid[self.pos:end].copy_(next_state_meta_valid_t)
            self.aux_target_valid[self.pos:end] = False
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
            self.teacher_actions[self.pos : self.capacity].copy_(teacher_actions_t[:split])
            self.teacher_valid[self.pos : self.capacity].copy_(teacher_valid_t[:split])
            self.near_miss[self.pos : self.capacity].copy_(near_miss_t[:split])
            self.episode_outcome_codes[self.pos : self.capacity].copy_(episode_outcome_codes_t[:split])
            self.episode_outcome_valid[self.pos : self.capacity].copy_(episode_outcome_valid_t[:split])
            self.next_safe_masks[self.pos : self.capacity].copy_(next_safe_masks_t[:split])
            self.next_hunger_ratios[self.pos : self.capacity].copy_(next_hunger_ratios_t[:split])
            self.next_state_meta_valid[self.pos : self.capacity].copy_(next_state_meta_valid_t[:split])
            self.aux_target_valid[self.pos : self.capacity] = False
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
            self.teacher_actions[0:tail].copy_(teacher_actions_t[split:])
            self.teacher_valid[0:tail].copy_(teacher_valid_t[split:])
            self.near_miss[0:tail].copy_(near_miss_t[split:])
            self.episode_outcome_codes[0:tail].copy_(episode_outcome_codes_t[split:])
            self.episode_outcome_valid[0:tail].copy_(episode_outcome_valid_t[split:])
            self.next_safe_masks[0:tail].copy_(next_safe_masks_t[split:])
            self.next_hunger_ratios[0:tail].copy_(next_hunger_ratios_t[split:])
            self.next_state_meta_valid[0:tail].copy_(next_state_meta_valid_t[split:])
            self.aux_target_valid[0:tail] = False

        # Set max priority for newly inserted positions (handles wrap-around).
        self._assign_max_priority(
            write_start,
            batch_size,
            prev_size=prev_size,
            priority_scales=priority_scales_t,
        )
        self._add_calls += batch_size

        self.pos = end % self.capacity
        self._size = min(self.capacity, self._size + batch_size)
        return written_indices

    def set_episode_outcomes(
        self,
        indices: torch.Tensor | list[int],
        *,
        outcome_code: int,
        outcome_valid: bool = True,
    ) -> None:
        """Stamp episode-end outcome labels onto already inserted transitions."""

        idx = torch.as_tensor(indices, dtype=torch.int64, device=self.device).reshape(-1)
        if int(idx.numel()) <= 0:
            return
        idx = idx[(idx >= 0) & (idx < int(self.capacity))]
        if int(idx.numel()) <= 0:
            return
        if bool(outcome_valid):
            self.episode_outcome_codes[idx] = int(outcome_code)
            self.episode_outcome_valid[idx] = True
        else:
            self.episode_outcome_codes[idx] = 0
            self.episode_outcome_valid[idx] = False

    def set_food_survival_aux_targets(
        self,
        indices: torch.Tensor | list[int],
        *,
        food_within_k: torch.Tensor | list[bool],
        survive_horizon: torch.Tensor | list[bool],
        target_valid: bool = True,
    ) -> None:
        """Stamp delayed food/survival auxiliary labels onto existing transitions."""

        idx = torch.as_tensor(indices, dtype=torch.int64, device=self.device).reshape(-1)
        if int(idx.numel()) <= 0:
            return
        idx = idx[(idx >= 0) & (idx < int(self.capacity))]
        if int(idx.numel()) <= 0:
            return

        food_t = torch.as_tensor(food_within_k, dtype=torch.bool, device=self.device).reshape(-1)
        survive_t = torch.as_tensor(survive_horizon, dtype=torch.bool, device=self.device).reshape(-1)
        if int(food_t.numel()) != int(idx.numel()) or int(survive_t.numel()) != int(idx.numel()):
            raise ValueError(
                "food/survival auxiliary targets must match the number of replay indices"
            )

        self.food_within_k_labels[idx] = food_t
        self.survival_horizon_labels[idx] = survive_t
        self.aux_target_valid[idx] = bool(target_valid)

    def _prepare_near_miss(self, size: int, batch_size: int):
        """Resolve the near-miss bucket for one sample call.

        Returns ``(count, mask, bucket_size)`` when near-miss replay is active
        and the bucket is non-empty, otherwise ``(0, None, 0)``.
        """

        if not (self._use_near_miss_replay and self._near_miss_replay_fraction > 0.0):
            return 0, None, 0
        count = min(batch_size, int(round(float(batch_size) * self._near_miss_replay_fraction)))
        mask = self.near_miss[:size]
        bucket_size = int(mask.sum().item())
        if count <= 0 or bucket_size <= 0:
            return 0, None, 0
        return count, mask, bucket_size

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Sample a batch, optionally weighted by PER priorities."""

        if self._size <= 0:
            raise AssertionError("cannot sample from an empty replay buffer")
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        size = int(self._size)
        bs = int(batch_size)
        stratified_fraction = 0.0
        bucket_counts: dict[int, int] = {}
        bucket_totals: dict[int, torch.Tensor] = {}
        near_miss_count = 0
        near_miss_bucket_size = 0
        near_miss_bucket_total: torch.Tensor | None = None

        def _sample_bucket_uniform(bucket_mask: torch.Tensor, count: int) -> torch.Tensor:
            bucket_indices = torch.nonzero(bucket_mask, as_tuple=False).squeeze(1)
            if int(bucket_indices.numel()) <= 0 or int(count) <= 0:
                return torch.zeros((0,), dtype=torch.int64, device=self.device)
            if int(bucket_indices.numel()) >= int(count):
                perm = torch.randperm(int(bucket_indices.numel()), device=self.device)[: int(count)]
                return bucket_indices.index_select(0, perm)
            rand_idx = torch.randint(
                0,
                int(bucket_indices.numel()),
                (int(count),),
                device=self.device,
            )
            return bucket_indices.index_select(0, rand_idx)

        if self._per_alpha <= 0:
            global_count = bs
            parts: list[torch.Tensor] = []
            near_miss_count, near_miss_mask, near_miss_bucket_size = self._prepare_near_miss(size, bs)
            if near_miss_mask is not None:
                sampled = _sample_bucket_uniform(near_miss_mask, near_miss_count)
                if int(sampled.numel()) > 0:
                    parts.append(sampled)
                    near_miss_count = int(sampled.numel())
                    global_count = max(0, global_count - near_miss_count)
                else:
                    near_miss_count = 0
            if self._use_episode_outcome_stratified_replay and self._episode_outcome_replay_fraction > 0.0:
                global_count, requested = allocate_outcome_counts(
                    batch_size=global_count,
                    replay_fraction=self._episode_outcome_replay_fraction,
                    shares=self._episode_outcome_shares,
                )
                valid = self.episode_outcome_valid[:size]
                codes = self.episode_outcome_codes[:size]
                fallback = 0
                for outcome_code, quota in requested.items():
                    mask = valid & (codes == int(outcome_code))
                    bucket_size = int(mask.sum().item())
                    if bucket_size < int(self._episode_outcome_min_bucket_size):
                        fallback += int(quota)
                        continue
                    sampled = _sample_bucket_uniform(mask, int(quota))
                    if int(sampled.numel()) <= 0:
                        fallback += int(quota)
                        continue
                    parts.append(sampled)
                    bucket_counts[int(outcome_code)] = int(sampled.numel())
                global_count += int(fallback)
            if global_count > 0:
                parts.insert(
                    0,
                    torch.randint(0, size, (global_count,), device=self.device),
                )
            indices = torch.cat(parts, dim=0) if parts else torch.zeros((0,), dtype=torch.int64, device=self.device)
            global_prob = torch.full((bs,), 1.0 / float(size), dtype=torch.float32, device=self.device)
            proposal = (float(global_count) / float(bs)) * global_prob
            if near_miss_count > 0 and near_miss_bucket_size > 0:
                sample_near_miss = self.near_miss.index_select(0, indices)
                proposal = proposal + torch.where(
                    sample_near_miss,
                    torch.full_like(
                        proposal,
                        float(near_miss_count) / float(bs * near_miss_bucket_size),
                    ),
                    torch.zeros_like(proposal),
                )
            if bucket_counts:
                sample_codes = self.episode_outcome_codes.index_select(0, indices)
                sample_valid = self.episode_outcome_valid.index_select(0, indices)
                for outcome_code, sampled_count in bucket_counts.items():
                    mask = sample_valid & (sample_codes == int(outcome_code))
                    bucket_size = int(
                        (
                            self.episode_outcome_valid[:size]
                            & (self.episode_outcome_codes[:size] == int(outcome_code))
                        ).sum().item()
                    )
                    if bool(mask.any()) and bucket_size > 0:
                        proposal = proposal + torch.where(
                            mask,
                            torch.full_like(
                                proposal,
                                float(sampled_count) / float(bs * bucket_size),
                            ),
                            torch.zeros_like(proposal),
                        )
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
                global_count = bs
                parts = []
                near_miss_count, near_miss_mask, near_miss_bucket_size = self._prepare_near_miss(size, bs)
                if near_miss_mask is not None:
                    near_miss_probs = torch.where(near_miss_mask, probs, torch.zeros_like(probs))
                    near_miss_bucket_total = near_miss_probs.sum()
                    if float(near_miss_bucket_total.item()) > 0.0:
                        sampled = torch.multinomial(
                            near_miss_probs,
                            near_miss_count,
                            replacement=bool(near_miss_bucket_size < near_miss_count),
                        )
                        parts.append(sampled)
                        near_miss_count = int(sampled.numel())
                        global_count = max(0, global_count - near_miss_count)
                    else:
                        near_miss_count = 0
                        near_miss_bucket_total = None
                else:
                    near_miss_count = 0
                if self._use_episode_outcome_stratified_replay and self._episode_outcome_replay_fraction > 0.0:
                    global_count, requested = allocate_outcome_counts(
                        batch_size=global_count,
                        replay_fraction=self._episode_outcome_replay_fraction,
                        shares=self._episode_outcome_shares,
                    )
                    valid = self.episode_outcome_valid[:size]
                    codes = self.episode_outcome_codes[:size]
                    fallback = 0
                    for outcome_code, quota in requested.items():
                        mask = valid & (codes == int(outcome_code))
                        bucket_size = int(mask.sum().item())
                        if bucket_size < int(self._episode_outcome_min_bucket_size):
                            fallback += int(quota)
                            continue
                        bucket_probs = torch.where(mask, probs, torch.zeros_like(probs))
                        bucket_total = bucket_probs.sum()
                        if float(bucket_total.item()) <= 0.0:
                            fallback += int(quota)
                            continue
                        sampled = torch.multinomial(
                            bucket_probs,
                            int(quota),
                            replacement=bool(bucket_size < int(quota)),
                        )
                        parts.append(sampled)
                        bucket_counts[int(outcome_code)] = int(sampled.numel())
                        bucket_totals[int(outcome_code)] = bucket_total.to(torch.float32)
                    global_count += int(fallback)

                if global_count > 0:
                    parts.insert(0, torch.multinomial(probs, global_count, replacement=True))
                indices = torch.cat(parts, dim=0) if parts else torch.zeros((0,), dtype=torch.int64, device=self.device)

                # Beta annealing: per_beta0 → 1.0 over per_beta_steps sample calls.
                beta = self._beta()

                # Importance-sampling weights use the mixture proposal mass.
                p_sampled = probs.index_select(0, indices)
                proposal = (float(global_count) / float(bs)) * (p_sampled / probs_sum)
                if near_miss_count > 0 and near_miss_bucket_total is not None:
                    sample_near_miss = self.near_miss.index_select(0, indices)
                    proposal = proposal + torch.where(
                        sample_near_miss,
                        (float(near_miss_count) / float(bs)) * (p_sampled / near_miss_bucket_total),
                        torch.zeros_like(proposal),
                    )
                if bucket_counts:
                    sample_codes = self.episode_outcome_codes.index_select(0, indices)
                    sample_valid = self.episode_outcome_valid.index_select(0, indices)
                    for outcome_code, sampled_count in bucket_counts.items():
                        bucket_total = bucket_totals[outcome_code]
                        mask = sample_valid & (sample_codes == int(outcome_code))
                        if bool(mask.any()):
                            proposal = proposal + torch.where(
                                mask,
                                (float(sampled_count) / float(bs)) * (p_sampled / bucket_total),
                                torch.zeros_like(proposal),
                            )
                proposal = torch.clamp(proposal, min=1e-12, max=1.0)
                log_weights = -beta * torch.log(float(size) * proposal)
                log_weights -= log_weights.max()
                weights = torch.exp(log_weights)

        stratified_fraction = float(sum(bucket_counts.values())) / float(bs)
        near_miss_fraction = float(near_miss_count) / float(bs)
        self.last_sample_stats = {
            "stratified_sample_fraction": stratified_fraction,
            "near_miss_sample_fraction": near_miss_fraction,
        }

        return {
            "obs": self.obs.index_select(0, indices),
            "obs_next": self.next_obs.index_select(0, indices),
            "actions": self.actions.index_select(0, indices),
            "rewards": self.rewards.index_select(0, indices),
            "terminals": self.dones.index_select(0, indices),
            "discounts": self.discounts.index_select(0, indices),
            "teacher_actions": self.teacher_actions.index_select(0, indices),
            "teacher_valid": self.teacher_valid.index_select(0, indices),
            "episode_outcome_codes": self.episode_outcome_codes.index_select(0, indices),
            "episode_outcome_valid": self.episode_outcome_valid.index_select(0, indices),
            "next_safe_masks": self.next_safe_masks.index_select(0, indices),
            "next_hunger_ratios": self.next_hunger_ratios.index_select(0, indices),
            "next_state_meta_valid": self.next_state_meta_valid.index_select(0, indices),
            "food_within_k_labels": self.food_within_k_labels.index_select(0, indices),
            "survival_horizon_labels": self.survival_horizon_labels.index_select(0, indices),
            "aux_target_valid": self.aux_target_valid.index_select(0, indices),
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

        idx = torch.as_tensor(indices, device=self.device, dtype=torch.int64)
        values = raw ** self._per_alpha
        if self._recency_bias > 1e-12 and self._size > 0:
            age = float(self._add_calls) - self._stamps[idx].to(torch.float32)
            window = float(max(1, int(self._size)))
            r = 1.0 - torch.clamp(age / window, min=0.0, max=1.0)
            if self._recency_power != 1.0:
                r = torch.pow(r, self._recency_power)
            values = values * (1.0 + self._recency_bias * (2.0 * r - 1.0))
        values = values * self.priority_scales[idx]
        if idx.numel() > 0:
            # Batch indices can repeat; max-reduce duplicates to mirror the CPU
            # buffer's np.unique + np.maximum.at semantics.
            unique_idx, inverse = torch.unique(idx, return_inverse=True)
            reduced = torch.zeros(
                unique_idx.numel(), dtype=values.dtype, device=self.device
            )
            reduced.scatter_reduce_(0, inverse, values, reduce="amax")
            self._priorities[unique_idx] = reduced
