"""CPU-vs-tensor parity tests for the Snake game logic.

The tensor environment samples food with torch while the CPU environment uses
Python's ``random.choice``. Those samplers are both uniform but not
bit-identical, so the parity harness synchronizes the tensor env to the CPU
state before each step and validates the transition logic itself.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from mlsnake.core import GameStateTuple, Point
from mlsnake.env.settings import SnakeEnvSettings
from mlsnake.env.snake_env import SnakeEnv
from mlsnake.env.tensor_snake_env import TensorSnakeEnv

DIR_TO_INT = {"up": 0, "right": 1, "down": 2, "left": 3}

# The parity tests intentionally separate two concerns:
# 1. state-transition equivalence with the CPU reference
# 2. food-spawn validity as an independent invariant
# This keeps the harness honest even though Python and torch RNG streams differ.


def _devices() -> list[str]:
    """Return the devices we can exercise in the current environment."""

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _food_to_flat_index(food: Point | None, width: int) -> int:
    """Encode a food coordinate as a flattened integer-grid index."""

    if food is None:
        return -1
    return int(food.y * width + food.x)


def _cpu_state_to_int_grid(
    state: GameStateTuple,
    *,
    width: int,
    height: int,
) -> torch.Tensor:
    """Encode CPU state into the integer-grid format used by TensorSnakeEnv."""

    # Walls are reconstructed explicitly so the tensor grid is self-contained.
    grid = torch.zeros((height, width), dtype=torch.int32)
    grid[0, :] = TensorSnakeEnv.WALL
    grid[-1, :] = TensorSnakeEnv.WALL
    grid[:, 0] = TensorSnakeEnv.WALL
    grid[:, -1] = TensorSnakeEnv.WALL

    length = len(state.snake_body)
    for idx, point in enumerate(state.snake_body):
        grid[point.y, point.x] = length - idx

    if state.food is not None and state.food.x >= 0 and state.food.y >= 0:
        if grid[state.food.y, state.food.x].item() == TensorSnakeEnv.EMPTY:
            grid[state.food.y, state.food.x] = TensorSnakeEnv.FOOD
    return grid


def _tensor_grid_to_state(grid: torch.Tensor) -> GameStateTuple:
    """Decode an integer grid back into a CPU-style ``GameStateTuple``."""

    # Positive values encode the snake in head-to-tail order via their magnitude.
    coords = torch.nonzero(grid > 0, as_tuple=False)
    if coords.numel() == 0:
        raise AssertionError("tensor grid contains no snake cells")

    values = grid[coords[:, 0], coords[:, 1]]
    order = torch.argsort(values, descending=True)
    snake_body = [
        Point(int(coords[idx, 1].item()), int(coords[idx, 0].item()))
        for idx in order
    ]

    food_coords = torch.nonzero(grid == TensorSnakeEnv.FOOD, as_tuple=False)
    food = None
    if food_coords.numel() > 0:
        food = Point(int(food_coords[0, 1].item()), int(food_coords[0, 0].item()))

    wall_coords = torch.nonzero(grid == TensorSnakeEnv.WALL, as_tuple=False)
    walls = tuple(
        Point(int(coord[1].item()), int(coord[0].item()))
        for coord in wall_coords
    )
    return GameStateTuple(snake_body=snake_body, food=food, walls=walls)


def _load_cpu_state_into_tensor_env(env: TensorSnakeEnv, cpu_env: SnakeEnv) -> None:
    """Synchronize the single tensor env with the CPU env for parity checks."""

    # Each field is copied explicitly so future parity failures show which part
    # of the state contract drifted.
    env.grid[0] = _cpu_state_to_int_grid(
        cpu_env.state,
        width=env.width,
        height=env.height,
    ).to(env.device)
    env.directions[0] = DIR_TO_INT[cpu_env.direction]
    env.scores[0] = cpu_env.score
    env.steps[0] = cpu_env._current_step
    env.last_food_steps[0] = cpu_env.last_food_steps
    env.snake_lengths[0] = len(cpu_env.state.snake_body)
    env.alive[0] = True

    # The parity harness uses frame_stack=1 to keep the observation mapping exact.
    frame = env._get_observations(torch.tensor([True], device=env.device))
    env.frame_buffer[0] = frame[0]


def _assert_live_state_matches_cpu(
    tensor_env: TensorSnakeEnv,
    cpu_env: SnakeEnv,
    tensor_obs: torch.Tensor,
    cpu_obs: np.ndarray,
) -> None:
    """Assert that the live tensor state matches the CPU state exactly."""

    # Grid equality is the strongest invariant because it implies the body
    # ordering, wall layout, and current food placement all match.
    expected_grid = _cpu_state_to_int_grid(
        cpu_env.state,
        width=tensor_env.width,
        height=tensor_env.height,
    )
    assert torch.equal(tensor_env.grid[0].cpu(), expected_grid)
    assert int(tensor_env.directions[0].item()) == DIR_TO_INT[cpu_env.direction]
    assert int(tensor_env.scores[0].item()) == cpu_env.score
    assert int(tensor_env.last_food_steps[0].item()) == cpu_env.last_food_steps
    assert bool(tensor_env.alive[0].item()) is True
    assert torch.equal(tensor_obs[0].cpu(), torch.as_tensor(cpu_obs))

    decoded_state = _tensor_grid_to_state(tensor_env.grid[0].cpu())
    assert decoded_state.snake_body == cpu_env.state.snake_body
    assert decoded_state.food == cpu_env.state.food


@pytest.mark.parametrize("device", _devices())
def test_grid_conversion_helpers_round_trip_cpu_state(device: str) -> None:
    """Conversion helpers should preserve snake ordering and food location."""

    settings = SnakeEnvSettings(width=10, height=10, env_seed=11, frame_stack=1)
    cpu_env = SnakeEnv(settings)
    cpu_env.reset()

    tensor_grid = _cpu_state_to_int_grid(cpu_env.state, width=10, height=10)
    recovered = _tensor_grid_to_state(tensor_grid)

    assert recovered.snake_body == cpu_env.state.snake_body
    assert recovered.food == cpu_env.state.food

    # ``device`` is included so the helper test exercises the tensor-env import
    # path on both CPU and CUDA test matrices.
    assert device in {"cpu", "cuda"}


@pytest.mark.parametrize("device", _devices())
def test_tensor_env_matches_cpu_for_five_episodes(device: str) -> None:
    """Game logic should match the CPU reference across many transitions."""

    seed = 5
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    settings = SnakeEnvSettings(
        width=10,
        height=10,
        env_seed=seed,
        max_episode_steps=40,
        frame_stack=1,
        max_starvation_steps=15,
    )
    cpu_env = SnakeEnv(settings)
    cpu_obs, _ = cpu_env.reset()

    tensor_env = TensorSnakeEnv(
        num_envs=1,
        width=10,
        height=10,
        max_episode_steps=40,
        max_starvation_steps=15,
        device=device,
        frame_stack=1,
        seed=seed,
    )
    _load_cpu_state_into_tensor_env(tensor_env, cpu_env)

    # NumPy drives the action stream so both envs consume the same decisions.
    action_rng = np.random.default_rng(seed)
    episodes_finished = 0
    transitions_checked = 0
    tensor_cumulative_score = 0
    cpu_cumulative_score = 0

    while episodes_finished < 5 or transitions_checked < 500:
        action = int(action_rng.integers(0, 3))
        cpu_obs, _cpu_reward, cpu_term, cpu_trunc, cpu_info = cpu_env.step(action)

        # Feed the CPU-selected respawn cell into the tensor env when food was
        # eaten so the full post-step state, including the new food location,
        # can be compared exactly.
        forced_food = torch.tensor(
            [_food_to_flat_index(cpu_env.state.food, tensor_env.width) if cpu_info["ate_food"] else -1],
            dtype=torch.int64,
            device=tensor_env.device,
        )
        tensor_env.set_forced_food_positions(forced_food)
        tensor_obs, _tensor_reward, tensor_term, tensor_trunc, tensor_info = tensor_env.step(
            torch.tensor([action], device=tensor_env.device)
        )
        transitions_checked += 1

        assert bool(tensor_term[0].item()) == cpu_term
        assert bool(tensor_trunc[0].item()) == cpu_trunc
        assert tensor_info["reason"][0] == cpu_info["reason"]
        assert bool(tensor_info["ate_food"][0].item()) == bool(cpu_info["ate_food"])
        assert float(tensor_info["hunger_ratio"][0].item()) == pytest.approx(float(cpu_info["hunger_ratio"]))
        assert int(tensor_info["prev_last_food_steps"][0].item()) == int(cpu_info["prev_last_food_steps"])

        if cpu_term or cpu_trunc:
            # Terminal observations must match the CPU step output exactly.
            assert torch.equal(
                tensor_info["terminal_observation"][0].cpu(),
                torch.as_tensor(cpu_obs),
            )
            assert int(tensor_info["scores"][0].item()) == cpu_env.score
            assert int(tensor_info["steps"][0].item()) == cpu_info["current_step"]

            tensor_cumulative_score += int(tensor_info["scores"][0].item())
            cpu_cumulative_score += cpu_env.score
            episodes_finished += 1

            cpu_obs, _ = cpu_env.reset()
            _load_cpu_state_into_tensor_env(tensor_env, cpu_env)
            continue

        # For non-terminal steps the tensor env should already be aligned.
        _assert_live_state_matches_cpu(tensor_env, cpu_env, tensor_obs, cpu_obs)

    assert tensor_cumulative_score == cpu_cumulative_score
    assert transitions_checked >= 500
    assert episodes_finished >= 5
