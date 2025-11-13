"""Prioritized Experience Replay buffer (standalone, numpy implementation).

English: A simple SumTree-based PER buffer with proportional prioritization.
中文：基于和树（SumTree）的优先经验回放实现（按 TD 误差比例）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Optional, List
import numpy as np


class SumTree:
    """Binary tree where parent value equals sum of children.

    Stores priorities in leaves; supports O(log N) update and sample-by-sum.
    """

    def __init__(self, capacity: int):
        assert capacity > 0 and (capacity & (capacity - 1)) == 0, (
            "capacity must be a power of two for simpler indexing"
        )
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity, dtype=np.float32)

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def update(self, idx: int, value: float) -> None:
        pos = idx + self.capacity
        delta = value - self.tree[pos]
        self.tree[pos] = value
        pos //= 2
        while pos >= 1:
            self.tree[pos] += delta
            pos //= 2

    def get_prefix_index(self, mass: float) -> int:
        """Return leaf index where prefix sum just exceeds mass."""
        idx = 1
        while idx < self.capacity:
            left = 2 * idx
            if self.tree[left] >= mass:
                idx = left
            else:
                mass -= self.tree[left]
                idx = left + 1
        return idx - self.capacity


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: bool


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
    ) -> None:
        # round capacity up to power of two for simpler SumTree
        pow2 = 1 << (capacity - 1).bit_length()
        self.capacity = pow2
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

        self._beta_calls = 0
        self._add_calls = 0
        self.stamps = np.zeros((self.capacity,), dtype=np.int64)
        self.recency_bias = float(np.clip(recency_bias, 0.0, 1.0))
        self.recency_power = float(max(0.0, recency_power))

    # ---- Recency helpers ----
    def _recency_factor(self, idx: int) -> float:
        if self.recency_bias <= 1e-12 or self.size <= 0:
            return 1.0
        age = self._add_calls - self.stamps[idx]
        window = max(1, self.size)
        # normalized recency r in [0,1]: 1=newest, 0=oldest within current buffer
        r = 1.0 - min(1.0, age / float(window))
        r = r ** self.recency_power
        # map r to multiplier in [1-bias, 1+bias]
        return 1.0 + self.recency_bias * (2.0 * r - 1.0)

    def _beta(self) -> float:
        # linear schedule from beta0 to 1.0 over beta_steps
        self._beta_calls += 1
        t = min(1.0, self._beta_calls / float(self.beta_steps))
        return (1.0 - t) * self.beta0 + t * 1.0

    def add(self, tr: Transition) -> int:
        i = self.pos
        self.obs[i] = tr.obs
        self.next_obs[i] = tr.next_obs
        self.actions[i] = tr.action
        self.rewards[i] = tr.reward
        self.dones[i] = tr.done

        # set leaf priority to current max to guarantee sampling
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

        # Fallback to uniform sampling if tree total is invalid
        if not np.isfinite(total) or total <= 0.0:
            idxs = np.random.randint(0, self.size, size=batch_size)
            ones = np.ones((batch_size,), dtype=np.float32)
            return dict(
                obs=self.obs[idxs],
                obs_next=self.next_obs[idxs],
                actions=self.actions[idxs],
                rewards=self.rewards[idxs],
                terminals=self.dones[idxs],
                indices=idxs,
                weights=ones,
            )

        indices = np.empty((batch_size,), dtype=np.int64)
        priorities = np.empty((batch_size,), dtype=np.float32)
        segment = max(total / float(batch_size), self._eps)
        for b in range(batch_size):
            a = segment * b
            bnd = min(segment * (b + 1), total)
            # sample open interval [a, bnd) and clamp strictly below total
            r = np.random.random()
            mass = a + (bnd - a) * r
            if not np.isfinite(mass):
                mass = total * np.random.random()
            mass = min(max(mass, 0.0), np.nextafter(total, 0.0))
            idx = self.tree.get_prefix_index(mass)
            indices[b] = idx
            leaf = idx + self.tree.capacity
            p = float(self.tree.tree[leaf])
            if not np.isfinite(p) or p <= 0.0:
                p = self._eps
            priorities[b] = p

        probs = priorities / max(total, self._eps)
        probs = np.clip(probs, self._eps, 1.0)
        beta = self._beta()
        # importance sampling weights
        weights = (self.size * probs) ** (-beta)
        weights = np.nan_to_num(weights, nan=1.0, posinf=np.finfo(np.float32).max, neginf=1.0)
        m = float(np.max(weights))
        if not np.isfinite(m) or m <= 0:
            m = 1.0
        weights = (weights / (m + self._eps)).astype(np.float32)

        batch = dict(
            obs=self.obs[indices],
            obs_next=self.next_obs[indices],
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            terminals=self.dones[indices],
            indices=indices,
            weights=weights,
        )
        return batch

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        # sanitize TD errors to avoid NaNs/infs poisoning the tree
        td = np.abs(td_errors).astype(np.float32)
        td = np.nan_to_num(td, nan=0.0, posinf=1e6, neginf=0.0)
        td = np.clip(td, 0.0, 1e6) + self._eps
        self.max_priority = max(self.max_priority, float(td.max(initial=self._eps)))
        for i, p in zip(indices, td):
            i = int(i)
            rfac = self._recency_factor(i)
            self.tree.update(i, float(p) ** self.alpha * rfac)
