"""Tests for SnakeTUIViewer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mlsnake.env import SnakeEnv
from mlsnake.visualization import SnakeTUIViewer


@pytest.fixture
def env_config() -> SimpleNamespace:
    cfg = SimpleNamespace(
        width=5,
        height=5,
        max_episode_steps=100,
        frame_stack=4,
        env_seed=42,
        tui_enable=False,
        tui_update_interval_steps=0,
    )
    return cfg


def test_tui_viewer_disabled_when_tui_enable_false(env_config: SimpleNamespace) -> None:
    """Headless: tui_enable=False -> enabled=False, no Rich required."""
    viewer = SnakeTUIViewer(env_config)
    assert not viewer.enabled


def test_build_renderable_returns_valid_renderable(env_config: SimpleNamespace) -> None:
    """build_renderable returns non-empty Rich renderable when env has state."""
    pytest.importorskip("rich")

    env_config.tui_enable = False
    viewer = SnakeTUIViewer(env_config)
    env = SnakeEnv(env_config)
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
