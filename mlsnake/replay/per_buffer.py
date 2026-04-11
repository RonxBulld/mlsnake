"""Prioritized replay buffer implementation (NumPy + SumTree)."""

from __future__ import annotations

from typing import Tuple

import numpy as np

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

        self._beta_calls = 0
        self._add_calls = 0
        self.stamps = np.zeros((self.capacity,), dtype=np.int64)
        self.recency_bias = float(np.clip(recency_bias, 0.0, 1.0))
        self.recency_power = float(max(0.0, recency_power))
        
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

        # Set leaf priority to current max to guarantee sampling.
        p = self.max_priority
        self.stamps[i] = self._add_calls
        rfac = self._recency_factor(i)
        self.tree.update(i, (p ** self.alpha) * rfac)

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self._add_calls += 1
        return i

    def sample(self, batch_size: int):
        assert self.size > 0
        total = float(self.tree.total)

        # Fallback to uniform sampling if tree total is invalid.
        if not np.isfinite(total) or total <= 0.0:
            idxs = np.random.randint(0, self.size, size=batch_size)
            ones = np.ones((batch_size,), dtype=np.float32)
            return dict(
                obs=self.obs[idxs],
                obs_next=self.next_obs[idxs],
                actions=self.actions[idxs],
                rewards=self.rewards[idxs],
                terminals=self.dones[idxs],
                discounts=self.discounts[idxs],
                indices=idxs,
                weights=ones,
            )

        # Stratified sampling over prefix-sum mass segments (vectorized).
        segment = max(total / float(batch_size), self._eps)
        a = segment * np.arange(batch_size, dtype=np.float32)
        bnd = np.minimum(segment * (np.arange(batch_size, dtype=np.float32) + 1.0), total)
        mass = a + (bnd - a) * np.random.random(size=batch_size).astype(np.float32)
        mass = np.clip(mass, 0.0, np.nextafter(total, 0.0))

        indices = self.tree.get_prefix_indices(mass).astype(np.int64)
        leaf = indices + self.tree.capacity
        priorities = self.tree.tree[leaf].astype(np.float32)
        priorities = np.nan_to_num(priorities, nan=self._eps, posinf=self._eps, neginf=self._eps)
        priorities = np.clip(priorities, self._eps, np.finfo(np.float32).max)

        probs = priorities / max(total, self._eps)
        probs = np.clip(probs, self._eps, 1.0)
        beta = self._beta()

        # Importance sampling weights.
        weights = (self.size * probs) ** (-beta)
        weights = np.nan_to_num(weights, nan=1.0, posinf=np.finfo(np.float32).max, neginf=1.0)
        m = float(np.max(weights))
        if not np.isfinite(m) or m <= 0:
            m = 1.0
        weights = (weights / (m + self._eps)).astype(np.float32)

        return dict(
            obs=self.obs[indices],
            obs_next=self.next_obs[indices],
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            terminals=self.dones[indices],
            discounts=self.discounts[indices],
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

        leaf_values = (td_u ** float(self.alpha)) * rfac
        self.tree.update_batch(idx_u, leaf_values.astype(np.float32))
