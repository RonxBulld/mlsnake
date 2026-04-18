"""Prioritized replay buffer implementation (NumPy + SumTree)."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .outcome_sampling import allocate_outcome_counts, normalize_outcome_shares
from .sumtree import SumTree
from .transition import Transition


class PrioritizedReplayBuffer:
    def __init__(
        self,
        capacity: int,
        obs_shape: Tuple[int, ...],
        alpha: float = 0.6,
        beta0: float = 0.4,
        beta_steps: int = 100_000,
        eps: float = 1e-6,
        dtype: np.dtype = np.uint8,
        # Recency bias: newer transitions sample with higher probability.
        # `recency_bias` in [0, 1]: 0 = disabled; 0.3 means +/-30% multiplier range.
        recency_bias: float = 0.0,
        recency_power: float = 1.0,
        use_episode_outcome_stratified_replay: bool = False,
        episode_outcome_replay_fraction: float = 0.30,
        episode_outcome_hit_wall_share: float = 0.35,
        episode_outcome_hit_self_share: float = 0.35,
        episode_outcome_starvation_share: float = 0.30,
        episode_outcome_min_bucket_size: int = 256,
        logger: any = None,
    ) -> None:
        # Round capacity up to power of two for simpler SumTree.
        pow2 = 1 << (capacity - 1).bit_length()
        self.capacity = int(pow2)
        self.alpha = float(alpha)
        self.beta0 = float(beta0)
        self.beta_steps = int(max(1, beta_steps))
        self._eps = float(eps)
        self.pos = 0
        self.size = 0

        self.tree = SumTree(self.capacity)
        self.max_priority = 1.0

        self.obs = np.zeros((self.capacity,) + obs_shape, dtype=dtype)
        self.next_obs = np.zeros((self.capacity,) + obs_shape, dtype=dtype)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.bool_)
        self.discounts = np.ones((self.capacity,), dtype=np.float32)
        self.priority_scales = np.ones((self.capacity,), dtype=np.float32)
        self.teacher_actions = np.zeros((self.capacity,), dtype=np.int64)
        self.teacher_valid = np.zeros((self.capacity,), dtype=np.bool_)
        self.episode_outcome_codes = np.zeros((self.capacity,), dtype=np.int64)
        self.episode_outcome_valid = np.zeros((self.capacity,), dtype=np.bool_)
        self.next_safe_masks = np.zeros((self.capacity, 3), dtype=np.bool_)
        self.next_hunger_ratios = np.zeros((self.capacity,), dtype=np.float32)
        self.next_state_meta_valid = np.zeros((self.capacity,), dtype=np.bool_)

        self._beta_calls = 0
        self._add_calls = 0
        self.stamps = np.zeros((self.capacity,), dtype=np.int64)
        self.recency_bias = float(np.clip(recency_bias, 0.0, 1.0))
        self.recency_power = float(max(0.0, recency_power))
        self.use_episode_outcome_stratified_replay = bool(use_episode_outcome_stratified_replay)
        self.episode_outcome_replay_fraction = float(
            np.clip(episode_outcome_replay_fraction, 0.0, 1.0)
        )
        self.episode_outcome_min_bucket_size = int(max(1, episode_outcome_min_bucket_size))
        self._episode_outcome_shares = normalize_outcome_shares(
            episode_outcome_hit_wall_share,
            episode_outcome_hit_self_share,
            episode_outcome_starvation_share,
        )
        self.last_sample_stats = {"stratified_sample_fraction": 0.0}
        
        # Memory usage estimation and logging
        obs_bytes = self.obs.nbytes + self.next_obs.nbytes
        meta_bytes = (
            self.actions.nbytes + self.rewards.nbytes + 
            self.dones.nbytes + self.discounts.nbytes + self.stamps.nbytes
        )
        tree_bytes = self.tree.tree.nbytes
        total_bytes = obs_bytes + meta_bytes + tree_bytes
        total_mb = total_bytes / (1024 ** 2)
        
        if logger is not None and total_mb > 100:
            try:
                logger.log_text(
                    f"PrioritizedReplayBuffer initialized: "
                    f"capacity={self.capacity}, estimated memory={total_mb:.1f} MB",
                    step=0,
                )
            except Exception:
                pass

    # ---- Recency helpers ----
    def _recency_factor(self, idx: int) -> float:
        if self.recency_bias <= 1e-12 or self.size <= 0:
            return 1.0
        age = self._add_calls - self.stamps[idx]
        window = max(1, self.size)
        # Normalized recency r in [0,1]: 1=newest, 0=oldest within current buffer.
        r = 1.0 - min(1.0, age / float(window))
        r = r ** self.recency_power
        # Map r to multiplier in [1-bias, 1+bias].
        return 1.0 + self.recency_bias * (2.0 * r - 1.0)

    def _beta(self) -> float:
        # Linear schedule from beta0 to 1.0 over beta_steps sample calls.
        t = min(1.0, self._beta_calls / float(self.beta_steps))
        beta = (1.0 - t) * self.beta0 + t * 1.0
        self._beta_calls += 1
        return beta

    def add(self, tr: Transition) -> int:
        i = self.pos
        self.obs[i] = tr.obs
        self.next_obs[i] = tr.next_obs
        self.actions[i] = tr.action
        self.rewards[i] = tr.reward
        self.dones[i] = tr.done
        self.discounts[i] = float(tr.discount)
        self.priority_scales[i] = max(1.0, float(getattr(tr, "priority_scale", 1.0)))
        self.teacher_actions[i] = int(getattr(tr, "teacher_action", 0))
        self.teacher_valid[i] = bool(getattr(tr, "teacher_valid", False))
        self.episode_outcome_codes[i] = int(getattr(tr, "episode_outcome_code", 0))
        self.episode_outcome_valid[i] = bool(getattr(tr, "episode_outcome_valid", False))
        next_safe_mask = getattr(tr, "next_safe_mask", None)
        if next_safe_mask is None:
            self.next_safe_masks[i] = False
        else:
            self.next_safe_masks[i] = np.asarray(next_safe_mask, dtype=np.bool_).reshape(3)
        self.next_hunger_ratios[i] = float(getattr(tr, "next_hunger_ratio", 0.0))
        self.next_state_meta_valid[i] = bool(getattr(tr, "next_state_meta_valid", False))

        # Set leaf priority to current max to guarantee sampling.
        p = self.max_priority
        self.stamps[i] = self._add_calls
        rfac = self._recency_factor(i)
        self.tree.update(i, (p ** self.alpha) * self.priority_scales[i] * rfac)

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self._add_calls += 1
        return i

    def set_episode_outcomes(
        self,
        indices: np.ndarray | list[int],
        *,
        outcome_code: int,
        outcome_valid: bool = True,
    ) -> None:
        """Stamp episode-end outcome labels onto already inserted transitions."""

        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        if idx.size <= 0:
            return
        idx = idx[(idx >= 0) & (idx < self.capacity)]
        if idx.size <= 0:
            return
        self.episode_outcome_codes[idx] = int(outcome_code) if bool(outcome_valid) else 0
        self.episode_outcome_valid[idx] = bool(outcome_valid)

    def _sample_bucket_indices(
        self,
        *,
        priorities: np.ndarray,
        quota: int,
        outcome_code: int,
    ) -> tuple[np.ndarray, float | None, int]:
        """Sample one outcome bucket by its local priority mass."""

        if int(quota) <= 0:
            return np.empty((0,), dtype=np.int64), None, 0

        mask = self.episode_outcome_valid[: self.size] & (
            self.episode_outcome_codes[: self.size] == int(outcome_code)
        )
        bucket_indices = np.flatnonzero(mask)
        bucket_size = int(bucket_indices.size)
        if bucket_size < int(self.episode_outcome_min_bucket_size):
            return np.empty((0,), dtype=np.int64), None, 0

        bucket_priorities = priorities[bucket_indices]
        bucket_total = float(bucket_priorities.sum())
        if (not np.isfinite(bucket_total)) or bucket_total <= 0.0:
            return np.empty((0,), dtype=np.int64), None, 0

        replace = bool(bucket_size < int(quota))
        sampled = np.random.choice(
            bucket_indices,
            size=int(quota),
            replace=replace,
            p=(bucket_priorities / bucket_total),
        )
        return sampled.astype(np.int64), bucket_total, bucket_size

    def sample(self, batch_size: int):
        assert self.size > 0
        total = float(self.tree.total)

        # Fallback to uniform sampling if tree total is invalid.
        if not np.isfinite(total) or total <= 0.0:
            idxs = np.random.randint(0, self.size, size=batch_size)
            ones = np.ones((batch_size,), dtype=np.float32)
            self.last_sample_stats = {"stratified_sample_fraction": 0.0}
            return dict(
                obs=self.obs[idxs],
                obs_next=self.next_obs[idxs],
                actions=self.actions[idxs],
                rewards=self.rewards[idxs],
                terminals=self.dones[idxs],
                discounts=self.discounts[idxs],
                episode_outcome_codes=self.episode_outcome_codes[idxs],
                episode_outcome_valid=self.episode_outcome_valid[idxs],
                next_safe_masks=self.next_safe_masks[idxs],
                next_hunger_ratios=self.next_hunger_ratios[idxs],
                next_state_meta_valid=self.next_state_meta_valid[idxs],
                indices=idxs,
                weights=ones,
            )

        batch_size = int(batch_size)
        all_indices = np.arange(self.size, dtype=np.int64)
        all_leaf = all_indices + self.tree.capacity
        all_priorities = self.tree.tree[all_leaf].astype(np.float32)
        all_priorities = np.nan_to_num(
            all_priorities,
            nan=self._eps,
            posinf=self._eps,
            neginf=self._eps,
        )
        all_priorities = np.clip(all_priorities, self._eps, np.finfo(np.float32).max)

        global_count = int(batch_size)
        requested_bucket_counts = {1: 0, 2: 0, 3: 0}
        sampled_parts: list[np.ndarray] = []
        bucket_totals: dict[int, float] = {}
        actual_bucket_counts: dict[int, int] = {}

        if self.use_episode_outcome_stratified_replay and self.episode_outcome_replay_fraction > 0.0:
            global_count, requested_bucket_counts = allocate_outcome_counts(
                batch_size=batch_size,
                replay_fraction=self.episode_outcome_replay_fraction,
                shares=self._episode_outcome_shares,
            )
            fallback_to_global = 0
            for outcome_code, quota in requested_bucket_counts.items():
                sampled, bucket_total, bucket_size = self._sample_bucket_indices(
                    priorities=all_priorities,
                    quota=quota,
                    outcome_code=outcome_code,
                )
                if bucket_total is None or bucket_size <= 0:
                    fallback_to_global += int(quota)
                    continue
                sampled_parts.append(sampled)
                bucket_totals[int(outcome_code)] = float(bucket_total)
                actual_bucket_counts[int(outcome_code)] = int(sampled.size)
            global_count += int(fallback_to_global)

        if global_count > 0:
            # Global PER path keeps the original prefix-mass sampling behavior.
            segment = max(total / float(global_count), self._eps)
            a = segment * np.arange(global_count, dtype=np.float32)
            bnd = np.minimum(
                segment * (np.arange(global_count, dtype=np.float32) + 1.0),
                total,
            )
            mass = a + (bnd - a) * np.random.random(size=global_count).astype(np.float32)
            mass = np.clip(mass, 0.0, np.nextafter(total, 0.0))
            sampled_parts.insert(0, self.tree.get_prefix_indices(mass).astype(np.int64))

        indices = np.concatenate(sampled_parts, axis=0) if sampled_parts else np.empty((0,), dtype=np.int64)
        leaf = indices + self.tree.capacity
        priorities = self.tree.tree[leaf].astype(np.float32)
        priorities = np.nan_to_num(priorities, nan=self._eps, posinf=self._eps, neginf=self._eps)
        priorities = np.clip(priorities, self._eps, np.finfo(np.float32).max)

        probs = priorities / max(total, self._eps)
        probs = np.clip(probs, self._eps, 1.0)
        beta = self._beta()

        proposal = (float(global_count) / float(batch_size)) * probs
        sample_codes = self.episode_outcome_codes[indices]
        sample_valid = self.episode_outcome_valid[indices]
        for outcome_code, sampled_count in actual_bucket_counts.items():
            if sampled_count <= 0:
                continue
            bucket_total = max(float(bucket_totals[outcome_code]), self._eps)
            mask = sample_valid & (sample_codes == int(outcome_code))
            if bool(np.any(mask)):
                proposal[mask] += (
                    float(sampled_count) / float(batch_size)
                ) * (priorities[mask] / bucket_total)
        proposal = np.clip(proposal, self._eps, 1.0)

        # Importance sampling weights.
        weights = (self.size * proposal) ** (-beta)
        weights = np.nan_to_num(weights, nan=1.0, posinf=np.finfo(np.float32).max, neginf=1.0)
        m = float(np.max(weights))
        if not np.isfinite(m) or m <= 0:
            m = 1.0
        weights = (weights / (m + self._eps)).astype(np.float32)
        self.last_sample_stats = {
            "stratified_sample_fraction": float(sum(actual_bucket_counts.values())) / float(batch_size)
        }

        return dict(
            obs=self.obs[indices],
            obs_next=self.next_obs[indices],
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            terminals=self.dones[indices],
            discounts=self.discounts[indices],
            teacher_actions=self.teacher_actions[indices],
            teacher_valid=self.teacher_valid[indices],
            episode_outcome_codes=self.episode_outcome_codes[indices],
            episode_outcome_valid=self.episode_outcome_valid[indices],
            next_safe_masks=self.next_safe_masks[indices],
            next_hunger_ratios=self.next_hunger_ratios[indices],
            next_state_meta_valid=self.next_state_meta_valid[indices],
            indices=indices,
            weights=weights,
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        # Sanitize TD errors to avoid NaNs/Infs poisoning the tree.
        td = np.abs(td_errors).astype(np.float32)
        td = np.nan_to_num(td, nan=0.0, posinf=1e6, neginf=0.0)
        td = np.clip(td, 0.0, 1e6) + self._eps
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            return

        # Duplicate indices can appear; use max TD error per index for stability.
        idx_u, inv = np.unique(indices, return_inverse=True)
        td_u = np.zeros((idx_u.size,), dtype=np.float32)
        np.maximum.at(td_u, inv, td)

        self.max_priority = max(self.max_priority, float(td_u.max(initial=self._eps)))

        if self.recency_bias <= 1e-12 or self.size <= 0:
            rfac = np.ones((idx_u.size,), dtype=np.float32)
        else:
            age = float(self._add_calls) - self.stamps[idx_u].astype(np.float32)
            window = float(max(1, self.size))
            r = 1.0 - np.minimum(1.0, age / window)
            r = np.power(r, float(self.recency_power), dtype=np.float32)
            rfac = 1.0 + float(self.recency_bias) * (2.0 * r - 1.0)

        leaf_values = (td_u ** float(self.alpha)) * self.priority_scales[idx_u] * rfac
        self.tree.update_batch(idx_u, leaf_values.astype(np.float32))
