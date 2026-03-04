"""SumTree data structure used by prioritized replay."""

from __future__ import annotations

import numpy as np


class SumTree:
    """Binary tree where parent value equals sum of children."""

    def __init__(self, capacity: int):
        assert capacity > 0 and (capacity & (capacity - 1)) == 0, (
            "capacity must be a power of two for simpler indexing"
        )
        self.capacity = int(capacity)
        # Tree layout: indices [capacity : 2*capacity) are leaves; 1 is root.
        self.depth = int(capacity.bit_length() - 1)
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

    def update_batch(self, idxs: np.ndarray, values: np.ndarray) -> None:
        """Batch leaf updates with vectorized propagation."""
        idxs = np.asarray(idxs, dtype=np.int64)
        values = np.asarray(values, dtype=np.float32)
        if idxs.size == 0:
            return

        leaf_pos = idxs + self.capacity
        delta = values - self.tree[leaf_pos]
        self.tree[leaf_pos] = values

        parent = leaf_pos // 2
        while True:
            np.add.at(self.tree, parent, delta)
            parent //= 2
            if np.all(parent <= 0):
                break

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

    def get_prefix_indices(self, masses: np.ndarray) -> np.ndarray:
        """Vectorized prefix-sum sampling for a batch of masses."""
        masses = np.asarray(masses, dtype=np.float32)
        idx = np.ones_like(masses, dtype=np.int64)
        mass = masses
        for _ in range(self.depth):
            left = 2 * idx
            left_sum = self.tree[left]
            go_left = left_sum >= mass
            idx = np.where(go_left, left, left + 1)
            mass = np.where(go_left, mass, mass - left_sum)
        return idx - self.capacity
