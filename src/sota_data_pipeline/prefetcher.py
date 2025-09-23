from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, Tuple

import torch


def _to_device_non_blocking(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device_non_blocking(v, device) for v in obj)
    if isinstance(obj, dict):
        return {k: _to_device_non_blocking(v, device) for k, v in obj.items()}
    return obj


class CUDAPrefetcher:
    """Prefetch batches to GPU asynchronously using a dedicated CUDA stream.

    This overlaps H2D (host-to-device) transfers with compute on the default stream.
    """

    def __init__(self, loader: Iterable, device: torch.device) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDAPrefetcher requires CUDA device availability")
        self._loader = iter(loader)
        self._device = device
        self._stream = torch.cuda.Stream(device=device)
        self._next_batch = None
        self._prefetch()

    def _prefetch(self) -> None:
        try:
            batch = next(self._loader)
        except StopIteration:
            self._next_batch = None
            return
        # Preload on the dedicated stream
        with torch.cuda.stream(self._stream):
            self._next_batch = _to_device_non_blocking(batch, self._device)

    def __iter__(self) -> "CUDAPrefetcher":
        return self

    def __next__(self):
        if self._next_batch is None:
            raise StopIteration
        # Ensure the default stream waits for the prefetch stream
        torch.cuda.current_stream(self._device).wait_stream(self._stream)
        batch = self._next_batch
        self._prefetch()
        return batch

