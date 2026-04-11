"""Benchmark env throughput for CPU and tensor-backed Snake environments.

The script is intentionally lightweight:
- CPU baselines use the existing SnakeEnv / Gym vector wrappers
- tensor benchmarks use TensorSnakeEnv on the requested torch device
- CUDA-only memory stats are reported when a GPU is available
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch

# Allow direct execution via ``python3 benchmarks/bench_env_throughput.py``.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mlsnake.env import SnakeEnv, SnakeEnvSettings
from mlsnake.env.tensor_snake_env import TensorSnakeEnv


@dataclass
class BenchResult:
    """One benchmark row ready for pretty-printing."""

    name: str
    steps_per_sec_mean: float
    steps_per_sec_std: float
    peak_memory_mb: float | None = None


def _sync_if_needed(device: str) -> None:
    """Synchronize CUDA so timing includes queued kernels."""

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _format_table(results: list[BenchResult]) -> str:
    """Render a small fixed-width comparison table."""

    # A plain text table keeps the script dependency-free and shell-friendly.
    lines = [
        "benchmark                       steps/sec mean    steps/sec std    peak env mem (MB)",
        "------------------------------  ----------------  ---------------  ------------------",
    ]
    for row in results:
        mem = f"{row.peak_memory_mb:.1f}" if row.peak_memory_mb is not None else "n/a"
        lines.append(
            f"{row.name:30}  {row.steps_per_sec_mean:16.1f}  {row.steps_per_sec_std:15.1f}  {mem:18}"
        )
    return "\n".join(lines)


def _cpu_single_run(*, total_steps: int, seed: int) -> float:
    """Measure plain single-env CPU stepping throughput."""

    # Single-env CPU is the simplest baseline for interpreting the table.
    env = SnakeEnv(SnakeEnvSettings(env_seed=seed))
    env.reset()
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    for _ in range(total_steps):
        _obs, _reward, terminated, truncated, _info = env.step(int(rng.integers(0, 3)))
        if terminated or truncated:
            env.reset()
    elapsed = max(1e-6, time.perf_counter() - start)
    env.close()
    return float(total_steps) / elapsed


def _cpu_vector_run(*, total_steps: int, num_envs: int, backend: str, seed: int) -> float:
    """Measure Gym vector-env throughput with the existing CPU environment."""

    from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv

    def make_env(i: int):
        def _thunk():
            return SnakeEnv(SnakeEnvSettings(env_seed=seed + i))

        return _thunk

    env_fns = [make_env(i) for i in range(num_envs)]
    # ``shared_memory=False`` avoids platform-specific setup noise for the benchmark.
    venv = SyncVectorEnv(env_fns) if backend == "sync" else AsyncVectorEnv(env_fns, shared_memory=False)
    venv.reset()
    rng = np.random.default_rng(seed)
    batches = max(1, total_steps // num_envs)
    start = time.perf_counter()
    for _ in range(batches):
        actions = rng.integers(0, 3, size=num_envs, dtype=np.int64)
        venv.step(actions)
    elapsed = max(1e-6, time.perf_counter() - start)
    venv.close()
    return float(batches * num_envs) / elapsed


def _tensor_env_run(*, total_steps: int, num_envs: int, device: str, seed: int) -> tuple[float, float | None]:
    """Measure TensorSnakeEnv throughput and optional CUDA memory usage."""

    env = TensorSnakeEnv(
        num_envs=num_envs,
        width=10,
        height=10,
        max_episode_steps=500,
        max_starvation_steps=200,
        device=device,
        frame_stack=4,
        seed=seed,
    )
    env.reset()
    batches = max(1, total_steps // num_envs)
    # Peak memory is only meaningful on CUDA, so CPU runs report ``n/a``.
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.device(device))
    _sync_if_needed(device)
    start = time.perf_counter()
    for _ in range(batches):
        actions = torch.randint(0, 3, (num_envs,), device=env.device)
        env.step(actions)
    _sync_if_needed(device)
    elapsed = max(1e-6, time.perf_counter() - start)
    peak_memory_mb = None
    if device.startswith("cuda") and torch.cuda.is_available():
        peak_memory_mb = torch.cuda.max_memory_allocated(torch.device(device)) / (1024.0 * 1024.0)
    env.close()
    return float(batches * num_envs) / elapsed, peak_memory_mb


def _repeat(name: str, fn, *, repeat: int) -> BenchResult:
    """Run one benchmark function several times and summarize it."""

    # Repeats let the table show both central tendency and short-run variance.
    values = []
    memories: list[float] = []
    for _ in range(repeat):
        result = fn()
        if isinstance(result, tuple):
            sps, peak_memory_mb = result
            values.append(float(sps))
            if peak_memory_mb is not None:
                memories.append(float(peak_memory_mb))
        else:
            values.append(float(result))
    return BenchResult(
        name=name,
        steps_per_sec_mean=statistics.mean(values),
        steps_per_sec_std=statistics.pstdev(values) if len(values) > 1 else 0.0,
        peak_memory_mb=max(memories) if memories else None,
    )


def main() -> None:
    """CLI entrypoint."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4096, help="Target env steps per benchmark run")
    parser.add_argument("--repeat", type=int, default=3, help="Number of runs per benchmark")
    parser.add_argument("--seed", type=int, default=7, help="Base RNG seed")
    args = parser.parse_args()

    # The default run keeps the smoke benchmark short enough for local checks.
    results: list[BenchResult] = [
        _repeat("cpu-single", lambda: _cpu_single_run(total_steps=args.steps, seed=args.seed), repeat=args.repeat),
        _repeat(
            "cpu-async-16",
            lambda: _cpu_vector_run(total_steps=max(args.steps, 16), num_envs=16, backend="async", seed=args.seed),
            repeat=args.repeat,
        ),
    ]

    # On machines without CUDA we still benchmark the tensor env on CPU once so
    # the script remains useful as a smoke test.
    tensor_device = "cuda" if torch.cuda.is_available() else "cpu"
    # GPU runs try several batch sizes; CPU smoke mode keeps only the smallest.
    for num_envs in (256, 1024, 4096):
        if tensor_device == "cpu" and num_envs > 256:
            # Large CPU tensor batches are not representative and slow down smoke runs.
            continue
        results.append(
            _repeat(
                f"tensor-{tensor_device}-{num_envs}",
                lambda n=num_envs: _tensor_env_run(total_steps=max(args.steps, n), num_envs=n, device=tensor_device, seed=args.seed),
                repeat=args.repeat,
            )
        )

    print(_format_table(results))


if __name__ == "__main__":
    main()
