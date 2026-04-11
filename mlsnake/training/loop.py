"""Training-loop dispatch for DQN-family agents."""

from __future__ import annotations

from typing import Any

from mlsnake.training.runners.gpu_vector import train_gpu_vector_env
from mlsnake.training.runners.single import train_single_env
from mlsnake.training.runners.vector import train_vector_env


def run_training_loop(
    agent: Any,
    env: Any,
    total_env_steps: int,
    *,
    progress_callback: Any = None,
    progress_interval: int = 1000,
) -> None:
    """Dispatch to single-env or vector-env training based on config."""

    num_envs = int(agent.config.vector.num_envs)
    if num_envs <= 1:
        train_single_env(
            agent,
            env,
            total_env_steps,
            progress_callback,
            progress_interval,
        )
        return

    backend = str(agent.config.vector.vector_backend).lower()
    if backend == "gpu":
        train_gpu_vector_env(
            agent,
            env,
            total_env_steps,
            num_envs=num_envs,
            progress_callback=progress_callback,
            progress_interval=progress_interval,
        )
        return

    train_vector_env(
        agent,
        env,
        total_env_steps,
        num_envs=num_envs,
        backend=backend,
        shared_memory=bool(agent.config.vector.vector_shared_memory),
        progress_callback=progress_callback,
        progress_interval=progress_interval,
    )
