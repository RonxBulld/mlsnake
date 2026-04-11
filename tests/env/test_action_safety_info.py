from __future__ import annotations

import numpy as np
import torch

from mlsnake.core import GameStateTuple, Point
from mlsnake.env.settings import SnakeEnvSettings
from mlsnake.env.snake_env import SnakeEnv
from mlsnake.env.tensor_snake_env import TensorSnakeEnv


DIR_TO_INT = {"up": 0, "right": 1, "down": 2, "left": 3}


def _cpu_env() -> SnakeEnv:
    env = SnakeEnv(
        SnakeEnvSettings(
            width=5,
            height=5,
            env_seed=1,
            max_episode_steps=50,
            frame_stack=1,
            max_starvation_steps=20,
        )
    )
    env.reset()
    env.state = GameStateTuple(
        snake_body=[Point(1, 1)],
        food=Point(3, 3),
        walls=tuple(),
    )
    env.direction = "up"
    env.score = 0
    env.last_food_steps = 10
    env._current_step = 0
    return env


def _tensor_env() -> TensorSnakeEnv:
    env = TensorSnakeEnv(
        num_envs=1,
        width=5,
        height=5,
        max_episode_steps=50,
        max_starvation_steps=20,
        device="cpu",
        frame_stack=1,
        seed=1,
    )
    env.grid[0].zero_()
    env.grid[0, 0, :] = TensorSnakeEnv.WALL
    env.grid[0, -1, :] = TensorSnakeEnv.WALL
    env.grid[0, :, 0] = TensorSnakeEnv.WALL
    env.grid[0, :, -1] = TensorSnakeEnv.WALL
    env.grid[0, 1, 1] = 1
    env.grid[0, 3, 3] = TensorSnakeEnv.FOOD
    env.directions[0] = DIR_TO_INT["up"]
    env.last_food_steps[0] = 10
    env.scores[0] = 0
    env.steps[0] = 0
    env.snake_lengths[0] = 1
    env.alive[0] = True
    return env


def test_snake_env_action_safety_info_marks_immediate_wall_actions() -> None:
    env = _cpu_env()

    info = env.action_safety_info()

    assert info["safe_mask"].tolist() == [False, False, True]
    assert np.allclose(info["distance_delta"], np.array([0.0, 0.0, 1.0], dtype=np.float32))
    assert info["hunger_ratio"] == 0.5


def test_tensor_snake_env_action_safety_info_matches_cpu_semantics() -> None:
    env = _tensor_env()

    info = env.action_safety_info()

    assert info["safe_mask"].shape == (1, 3)
    assert info["safe_mask"][0].tolist() == [False, False, True]
    assert torch.allclose(info["distance_delta"][0], torch.tensor([0.0, 0.0, 1.0]))
    assert info["hunger_ratio"][0].item() == 0.5
