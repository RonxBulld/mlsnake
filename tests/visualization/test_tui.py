"""Tests for SnakeTUIViewer."""

from __future__ import annotations

import pytest

from mlsnake.config import parse_config
from mlsnake.env import SnakeEnv, SnakeEnvSettings
from mlsnake.visualization import SnakeTUIViewer


@pytest.fixture
def env_config():
    return parse_config(
        {
            "width": 5,
            "height": 5,
            "max_episode_steps": 100,
            "frame_stack": 4,
            "env_seed": 42,
            "tui_enable": False,
            "tui_update_interval_steps": 0,
            "buffer_size": 256,
            "batch_size": 32,
            "start_training": 64,
            "learning_rate": 0.001,
            "gamma": 0.99,
            "start_greedy": 1.0,
            "end_greedy": 0.05,
            "use_potential_shaping": True,
            "shape_anneal_duration_steps": 100,
            "food_speed_bonus_c": 0.0,
            "speed_anneal_duration_steps": 100,
            "PER_alpha": 0.6,
            "PER_beta0": 0.4,
            "target_update_type": "soft",
            "target_tau": 0.01,
        }
    )


def test_tui_viewer_disabled_when_tui_enable_false(env_config) -> None:
    """Headless: tui_enable=False -> enabled=False, no Rich required."""
    viewer = SnakeTUIViewer(env_config)
    assert not viewer.enabled


def test_build_renderable_returns_valid_renderable(env_config) -> None:
    """build_renderable returns non-empty Rich renderable when env has state."""
    pytest.importorskip("rich")

    viewer = SnakeTUIViewer(env_config.with_overrides(tui_enable=False))
    env = SnakeEnv(SnakeEnvSettings.from_sources(env_config.env, env_config.reward))
    env.reset()

    stats = {
        "global_step": 10,
        "total_steps": 100,
        "episode": 1,
        "epsilon": 0.5,
        "foods_this_ep": 2,
        "ep_len": 20,
        "ep_return": 1.5,
        "last_td_loss": 0.01,
        "sps": 100.0,
        "eta_sec": 90,
    }

    renderable = viewer.build_renderable(env, stats)
    assert renderable is not None
