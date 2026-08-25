from __future__ import annotations

import pytest

from mlsnake.agents.factory import build_agent
from mlsnake.config import parse_config


def _cpu_config(**overrides: object) -> dict[str, object]:
    return {
        "project_name": "cpu-guard",
        "device": "cpu",
        "seed": 1,
        "env_seed": 1,
        "frame_stack": 4,
        "buffer_size": 512,
        "batch_size": 32,
        "start_training": 64,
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
        "vector_backend": "cpu",
        "use_amp": False,
        **overrides,
    }


def test_cpu_replay_rejects_near_miss_replay() -> None:
    config = parse_config(_cpu_config(use_near_miss_replay=True))

    with pytest.raises(NotImplementedError, match="use_near_miss_replay"):
        build_agent(config, obs_shape=(16, 6, 6), n_actions=3, logger=None)


def test_cpu_replay_rejects_food_survival_aux_heads() -> None:
    config = parse_config(_cpu_config(use_food_survival_aux_heads=True))

    with pytest.raises(NotImplementedError, match="use_food_survival_aux_heads"):
        build_agent(config, obs_shape=(16, 6, 6), n_actions=3, logger=None)


def test_cpu_replay_builds_without_unsupported_flags() -> None:
    config = parse_config(_cpu_config())

    agent = build_agent(config, obs_shape=(16, 6, 6), n_actions=3, logger=None)

    assert agent.buffer is not None