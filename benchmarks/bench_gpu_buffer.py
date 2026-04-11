"""Benchmark CPU PER against the device-resident replay path.

The script stays lightweight on purpose:
- buffer microbench: add + sample (+ priority update for CPU PER)
- learning microbench: repeated DQN learn steps on the same device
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

# Allow ``python3 benchmarks/bench_gpu_buffer.py`` from the repo root.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mlsnake.agents.factory import build_agent
from mlsnake.config import parse_config
from mlsnake.replay import GPUReplayBuffer, PrioritizedReplayBuffer, Transition


@dataclass
class BenchRow:
    """One benchmark row rendered in the summary table."""

    name: str
    items_per_sec: float
    ms_per_iter: float


def _sync(device: torch.device) -> None:
    """Synchronize CUDA so timings include queued kernels."""

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _format_table(rows: list[BenchRow]) -> str:
    """Render a tiny fixed-width report."""

    lines = [
        "benchmark                  items/sec      ms/iter",
        "-------------------------  ------------  --------",
    ]
    for row in rows:
        lines.append(f"{row.name:25}  {row.items_per_sec:12.1f}  {row.ms_per_iter:8.3f}")
    return "\n".join(lines)


def _flat_config(*, backend: str, device: str, batch_size: int) -> dict[str, object]:
    """Create a compact but valid config for agent microbenchmarks."""

    return {
        "project_name": "bench-gpu-buffer",
        "device": device,
        "seed": 7,
        "env_seed": 11,
        "frame_stack": 4,
        "buffer_size": 50_000,
        "batch_size": batch_size,
        "start_training": max(batch_size, 4096),
        "learning_rate": 0.0005,
        "gamma": 0.99,
        "start_greedy": 0.0,
        "end_greedy": 0.0,
        "use_potential_shaping": True,
        "shape_anneal_duration_steps": 100,
        "food_speed_bonus_c": 0.0,
        "speed_anneal_duration_steps": 100,
        "PER_alpha": 0.6,
        "PER_beta0": 0.4,
        "target_update_type": "soft",
        "target_tau": 0.01,
        "filters": [8, 16, 32],
        "fc_hidden_sizes": [64, 32],
        "num_envs": 256,
        "algo": "dqn",
        "vector_backend": backend,
        "use_noisy": False,
        "use_amp": False,
    }


def _make_numpy_payload(add_batch_size: int, obs_shape: tuple[int, ...]) -> tuple[list[Transition], np.ndarray]:
    """Prepare deterministic CPU-side replay inputs once so timing is stable."""

    rng = np.random.default_rng(7)
    obs = rng.integers(0, 255, size=(add_batch_size,) + obs_shape, dtype=np.uint8)
    next_obs = rng.integers(0, 255, size=(add_batch_size,) + obs_shape, dtype=np.uint8)
    actions = rng.integers(0, 3, size=(add_batch_size,), dtype=np.int64)
    rewards = rng.normal(size=(add_batch_size,)).astype(np.float32)
    dones = rng.random(size=(add_batch_size,)) < 0.05
    discounts = np.full((add_batch_size,), 0.99, dtype=np.float32)
    transitions = [
        Transition(
            obs=obs[i],
            action=int(actions[i]),
            reward=float(rewards[i]),
            next_obs=next_obs[i],
            done=bool(dones[i]),
            discount=float(discounts[i]),
        )
        for i in range(add_batch_size)
    ]
    td_errors = np.abs(rng.normal(size=(2048,)).astype(np.float32))
    return transitions, td_errors


def _make_torch_payload(add_batch_size: int, obs_shape: tuple[int, ...], device: torch.device) -> tuple[torch.Tensor, ...]:
    """Prepare one device-local synthetic batch for GPU replay operations."""

    generator = torch.Generator(device=device)
    generator.manual_seed(7)
    obs = torch.randint(0, 255, (add_batch_size,) + obs_shape, dtype=torch.uint8, device=device, generator=generator)
    next_obs = torch.randint(0, 255, (add_batch_size,) + obs_shape, dtype=torch.uint8, device=device, generator=generator)
    actions = torch.randint(0, 3, (add_batch_size,), dtype=torch.int64, device=device, generator=generator)
    rewards = torch.randn((add_batch_size,), dtype=torch.float32, device=device, generator=generator)
    dones = torch.rand((add_batch_size,), device=device, generator=generator) < 0.05
    discounts = torch.full((add_batch_size,), 0.99, dtype=torch.float32, device=device)
    return obs, actions, rewards, next_obs, dones, discounts


def bench_buffer_throughput(*, add_batch_size: int, sample_size: int, iterations: int, device: torch.device) -> list[BenchRow]:
    """Compare raw replay-buffer operation throughput."""

    obs_shape = (16, 12, 12)
    cpu_buffer = PrioritizedReplayBuffer(capacity=50_000, obs_shape=obs_shape, alpha=0.6, beta0=0.4)
    transitions, td_errors = _make_numpy_payload(add_batch_size, obs_shape)
    for _ in range(20):
        for transition in transitions:
            cpu_buffer.add(transition)

    start = time.perf_counter()
    for _ in range(iterations):
        for transition in transitions:
            cpu_buffer.add(transition)
        batch = cpu_buffer.sample(sample_size)
        cpu_buffer.update_priorities(batch["indices"], td_errors[:sample_size])
    cpu_elapsed = max(1e-6, time.perf_counter() - start)

    gpu_buffer = GPUReplayBuffer(capacity=50_000, obs_shape=obs_shape, device=device)
    obs, actions, rewards, next_obs, dones, discounts = _make_torch_payload(add_batch_size, obs_shape, device)
    for _ in range(20):
        gpu_buffer.add_batch(obs, actions, rewards, next_obs, dones, discounts)

    _sync(device)
    start = time.perf_counter()
    for _ in range(iterations):
        gpu_buffer.add_batch(obs, actions, rewards, next_obs, dones, discounts)
        batch = gpu_buffer.sample(sample_size)
        gpu_buffer.update_priorities(batch["indices"], batch["rewards"])
    _sync(device)
    gpu_elapsed = max(1e-6, time.perf_counter() - start)

    return [
        BenchRow("cpu-per-buffer", (iterations * add_batch_size) / cpu_elapsed, (cpu_elapsed * 1000.0) / iterations),
        BenchRow(f"device-buffer-{device.type}", (iterations * add_batch_size) / gpu_elapsed, (gpu_elapsed * 1000.0) / iterations),
    ]


def bench_training_loop(*, sample_size: int, updates: int, device: torch.device) -> list[BenchRow]:
    """Benchmark repeated learning updates with CPU vs device-local replay."""

    obs_shape = (16, 12, 12)
    n_actions = 3
    cpu_agent = build_agent(parse_config(_flat_config(backend="async", device=str(device), batch_size=sample_size)), obs_shape=obs_shape, n_actions=n_actions, logger=None)
    gpu_agent = build_agent(parse_config(_flat_config(backend="gpu", device=str(device), batch_size=sample_size)), obs_shape=obs_shape, n_actions=n_actions, logger=None)
    obs, actions, rewards, next_obs, dones, discounts = _make_torch_payload(sample_size * 4, obs_shape, device)

    obs_cpu = obs.cpu().numpy()
    next_obs_cpu = next_obs.cpu().numpy()
    for i in range(int(obs.shape[0])):
        cpu_agent.buffer.add(
            Transition(
                obs=obs_cpu[i],
                action=int(actions[i].item()),
                reward=float(rewards[i].item()),
                next_obs=next_obs_cpu[i],
                done=bool(dones[i].item()),
                discount=float(discounts[i].item()),
            )
        )
    gpu_agent.buffer.add_batch(obs, actions, rewards, next_obs, dones, discounts)

    cpu_agent.global_step = int(cpu_agent.start_training)
    gpu_agent.global_step = int(gpu_agent.start_training)

    start = time.perf_counter()
    for _ in range(updates):
        cpu_agent._learn_step()
    cpu_elapsed = max(1e-6, time.perf_counter() - start)

    _sync(device)
    start = time.perf_counter()
    for _ in range(updates):
        gpu_agent._learn_step()
    _sync(device)
    gpu_elapsed = max(1e-6, time.perf_counter() - start)

    return [
        BenchRow("cpu-per-learn", updates / cpu_elapsed, (cpu_elapsed * 1000.0) / updates),
        BenchRow(f"device-replay-learn-{device.type}", updates / gpu_elapsed, (gpu_elapsed * 1000.0) / updates),
    ]


def _repeat(name: str, fn, *, repeat: int) -> tuple[str, list[float], list[float]]:
    """Repeat one benchmark so the summary can report short-run variance."""

    items_per_sec = []
    ms_per_iter = []
    for _ in range(repeat):
        row = fn()
        items_per_sec.append(row.items_per_sec)
        ms_per_iter.append(row.ms_per_iter)
    return name, items_per_sec, ms_per_iter


def main() -> None:
    """Run the requested buffer + learning microbenchmarks."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=40, help="Iterations for the buffer microbenchmark")
    parser.add_argument("--updates", type=int, default=20, help="Gradient updates for the learning microbenchmark")
    parser.add_argument("--repeat", type=int, default=3, help="Number of repeated runs per measurement")
    parser.add_argument("--add-batch-size", type=int, default=256, help="Transitions inserted per replay iteration")
    parser.add_argument("--sample-size", type=int, default=2048, help="Replay sample batch size")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    buffer_rows = bench_buffer_throughput(
        add_batch_size=args.add_batch_size,
        sample_size=args.sample_size,
        iterations=args.iterations,
        device=device,
    )
    learn_rows = bench_training_loop(sample_size=min(args.sample_size, 512), updates=args.updates, device=device)

    print(f"benchmark device: {device}")
    print(_format_table(buffer_rows + learn_rows))
    if len(buffer_rows) == 2 and buffer_rows[0].ms_per_iter > 0.0 and buffer_rows[1].ms_per_iter > 0.0:
        speedup = buffer_rows[0].ms_per_iter / buffer_rows[1].ms_per_iter
        print(f"\nbuffer speedup ({buffer_rows[0].name} -> {buffer_rows[1].name}): {speedup:.2f}x")


if __name__ == "__main__":
    main()
