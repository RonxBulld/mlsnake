from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Optional, Sequence, Tuple, TypeVar, Union, Any
import warnings

import torch
from torch.utils.data import IterableDataset, get_worker_info


T = TypeVar("T")


def _get_ddp_rank_and_world() -> Tuple[int, int]:
    """Return (rank, world_size). If DDP is not initialized, return (0, 1).

    This function avoids importing torch.distributed unless needed.
    """
    try:
        import torch.distributed as dist  # type: ignore
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
    except Exception:
        pass
    return 0, 1


class PinnedBatchPool:
    """Ring-buffer pool of pinned host tensors to minimize frequent allocations.

    The pool pre-allocates a number of pinned-memory tensors of a fixed shape and dtype.
    Call `next()` to obtain a buffer for in-place filling.
    """

    def __init__(self, pool_size: int, shape: Sequence[int], dtype: torch.dtype = torch.float32, pin_memory: Optional[bool] = None):
        if pool_size <= 0:
            raise ValueError("pool_size must be > 0")
        # Auto-detect whether pinned memory is desirable and available
        want_pin = torch.cuda.is_available()
        try:
            want_pin = want_pin or getattr(torch.backends, "mps").is_available()  # type: ignore[attr-defined]
        except Exception:
            pass
        if pin_memory is not None:
            want_pin = bool(pin_memory)

        buffers: list[torch.Tensor] = []
        pin_used = False
        for _ in range(pool_size):
            if want_pin:
                try:
                    buffers.append(torch.empty(tuple(shape), dtype=dtype, pin_memory=True))
                    pin_used = True
                    continue
                except RuntimeError:
                    # Fallback to pageable memory if pinned allocator is not available
                    pass
            buffers.append(torch.empty(tuple(shape), dtype=dtype))

        if want_pin and not pin_used:
            warnings.warn("Pinned memory requested but not available; falling back to pageable host memory.")

        self._buffers = buffers
        self._index: int = 0
        self._pool_size: int = pool_size

    def next(self) -> torch.Tensor:
        buffer = self._buffers[self._index]
        self._index = (self._index + 1) % self._pool_size
        return buffer


@dataclass
class RandomBatchFiller:
    """Simple filler that writes random data into the provided buffer.

    The callable returns (x_buffer, y_tensor). The labels tensor is created pinned.
    """

    num_classes: int = 1000
    mean: float = 0.0
    std: float = 1.0

    def __call__(self, x_buffer: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x_buffer.shape[0]
        x_buffer.normal_(mean=self.mean, std=self.std)
        # Pin labels only if the provided buffer is pinned (implies accelerator path)
        pin_labels = bool(getattr(x_buffer, "is_pinned", lambda: False)())
        y = torch.randint(0, self.num_classes, (batch_size,), dtype=torch.long, pin_memory=pin_labels)
        return x_buffer, y


class BatchedProducer(IterableDataset[Tuple[torch.Tensor, Any]]):
    """IterableDataset that produces pre-batched, pinned-memory CPU tensors.

    - Generates batches inside DataLoader workers to leverage parallel CPU work.
    - Uses a pinned-memory ring buffer to avoid frequent allocations.
    - Shards work across DataLoader workers and (optionally) DDP ranks.

    Args:
        num_batches: Total number of logical batches to produce per epoch.
        batch_shape: Shape of the batch tensor, e.g., (batch_size, channels, height, width).
        make_batch_fn: Callable that fills the provided pinned buffer and returns (x, y).
            If None, uses RandomBatchFiller.
        pool_size: Number of pinned buffers to cycle through.
        dtype: Tensor dtype for the batch buffer.
        shard_by_rank: If True, shard batches across DDP ranks.
    """

    def __init__(
        self,
        num_batches: int,
        batch_shape: Sequence[int],
        make_batch_fn: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, Any]]] = None,
        pool_size: int = 8,
        dtype: torch.dtype = torch.float32,
        shard_by_rank: bool = True,
        pin_memory: Optional[bool] = None,
    ) -> None:
        if num_batches <= 0:
            raise ValueError("num_batches must be > 0")
        if len(batch_shape) == 0:
            raise ValueError("batch_shape must be non-empty")

        self._num_batches = int(num_batches)
        self._batch_shape = tuple(int(s) for s in batch_shape)
        self._pool_size = int(pool_size)
        self._dtype = dtype
        self._make_batch_fn = make_batch_fn or RandomBatchFiller()
        self._shard_by_rank = shard_by_rank
        self._pin_memory = pin_memory

    def _compute_shard_params(self) -> Tuple[int, int]:
        """Return (start_index, step) for this worker to iterate batches.

        Considers DataLoader workers and optionally DDP ranks. This ensures that no
        two workers/ranks produce the same batch index within an epoch.
        """
        worker = get_worker_info()
        worker_id, num_workers = (0, 1) if worker is None else (worker.id, worker.num_workers)

        rank, world_size = (0, 1)
        if self._shard_by_rank:
            rank, world_size = _get_ddp_rank_and_world()

        total_partitions = num_workers * world_size
        start = rank * num_workers + worker_id
        step = total_partitions if total_partitions > 0 else 1
        return start, step

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, Any]]:
        start, step = self._compute_shard_params()
        pool = PinnedBatchPool(self._pool_size, self._batch_shape, self._dtype, pin_memory=self._pin_memory)

        for batch_index in range(start, self._num_batches, step):
            x_buffer = pool.next()
            x, y = self._make_batch_fn(x_buffer)
            yield x, y

