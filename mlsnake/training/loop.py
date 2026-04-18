"""Training-loop dispatch for DQN-family agents."""

from __future__ import annotations

from typing import Any

from mlsnake.training.runners.gpu_vector import train_gpu_vector_env


def _ensure_gpu_native_training_loop(agent: Any) -> int:
    """Reject deprecated CPU/Gymnasium training backends."""

    num_envs = int(agent.config.vector.num_envs)
    backend = str(agent.config.vector.vector_backend).lower()
    device = str(getattr(agent, "device", "cpu")).lower()

    if num_envs <= 1:
        raise RuntimeError(
            "GPU-native training requires num_envs > 1; "
            "single-env CPU/Gymnasium training is no longer supported."
        )
    if backend != "gpu":
        raise RuntimeError(
            "GPU-native training requires vector_backend='gpu'; "
            "CPU Gymnasium vector backends are no longer supported."
        )
    if not device.startswith("cuda"):
        raise RuntimeError(
            "GPU-native training requires a CUDA device; "
            "CPU training is no longer supported."
        )
    return num_envs


def run_training_loop(
    agent: Any,
    env: Any,
    total_env_steps: int,
    *,
    progress_callback: Any = None,
    progress_interval: int = 1000,
) -> None:
    """Dispatch to single-env or vector-env training based on config."""

    num_envs = _ensure_gpu_native_training_loop(agent)
    train_gpu_vector_env(
        agent,
        env,
        total_env_steps,
        num_envs=num_envs,
        progress_callback=progress_callback,
        progress_interval=progress_interval,
    )
