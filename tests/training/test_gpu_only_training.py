from __future__ import annotations

from types import SimpleNamespace

import pytest

from mlsnake.config import parse_config
from mlsnake.training.loop import run_training_loop
from mlsnake.training.pipeline import _ensure_gpu_native_training_config


def _base_training_config() -> dict[str, object]:
    return {
        "device": "cuda:0",
        "vector_backend": "gpu",
        "num_envs": 256,
        "enable_training_visualizer": False,
        "frame_stack": 4,
        "buffer_size": 512,
        "batch_size": 64,
        "start_training": 128,
        "learning_rate": 0.001,
        "gamma": 0.99,
        "start_greedy": 1.0,
        "end_greedy": 0.1,
        "use_potential_shaping": True,
        "shape_anneal_duration_steps": 100,
        "food_speed_bonus_c": 0.0,
        "speed_anneal_duration_steps": 100,
        "PER_alpha": 0.6,
        "PER_beta0": 0.4,
        "target_update_type": "soft",
        "target_tau": 0.01,
        "width": 10,
        "height": 10,
    }


def test_gpu_native_training_config_rejects_cpu_device(monkeypatch) -> None:
    config = parse_config({**_base_training_config(), "device": "cpu"})
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)

    with pytest.raises(RuntimeError, match="device must start with 'cuda'"):
        _ensure_gpu_native_training_config(config)


def test_gpu_native_training_config_rejects_cpu_backend(monkeypatch) -> None:
    config = parse_config({**_base_training_config(), "vector_backend": "async"})
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)

    with pytest.raises(RuntimeError, match="vector_backend must be 'gpu'"):
        _ensure_gpu_native_training_config(config)


def test_gpu_native_training_config_rejects_missing_cuda(monkeypatch) -> None:
    config = parse_config(_base_training_config())
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA is required for training"):
        _ensure_gpu_native_training_config(config)


def test_run_training_loop_rejects_single_env_cpu_paths() -> None:
    agent = SimpleNamespace(
        config=SimpleNamespace(vector=SimpleNamespace(num_envs=1, vector_backend="gpu")),
        device="cuda:0",
    )

    with pytest.raises(RuntimeError, match="requires num_envs > 1"):
        run_training_loop(agent, env=None, total_env_steps=10)


def test_run_training_loop_rejects_non_gpu_backend() -> None:
    agent = SimpleNamespace(
        config=SimpleNamespace(vector=SimpleNamespace(num_envs=16, vector_backend="async")),
        device="cuda:0",
    )

    with pytest.raises(RuntimeError, match="vector_backend='gpu'"):
        run_training_loop(agent, env=None, total_env_steps=10)
