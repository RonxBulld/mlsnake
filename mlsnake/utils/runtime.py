"""Runtime helpers for seed/device/thread configuration."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from mlsnake.config.schema import RuntimeConfig


def set_global_seeds(seed: int) -> int:
    """Set Python/NumPy/Torch seeds and return normalized int seed."""

    try:
        normalized = int(seed)
    except Exception:
        normalized = 1

    random.seed(normalized)
    np.random.seed(normalized)
    torch.manual_seed(normalized)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(normalized)

    return normalized


def configure_torch_threads(config: "RuntimeConfig") -> None:
    """Optionally apply ``torch_num_threads`` from config."""

    tnt = config.torch_num_threads
    if tnt is None:
        return

    try:
        threads = int(tnt)
    except Exception:
        return

    if threads > 0:
        torch.set_num_threads(threads)
        print(f"已设置 PyTorch CPU 线程数: {threads}")


def select_device(device_str: str | None) -> torch.device:
    """Select runtime device with CUDA fallback to CPU."""

    requested = str(device_str or "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"WARNING: requested device {requested} unavailable, falling back to CPU.")
        requested = "cpu"
    return torch.device(requested)
