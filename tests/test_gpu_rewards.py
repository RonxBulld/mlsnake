"""Reward-parity tests for the tensor Snake environment.

Phase 3 adds GPU-side reward shaping, so these tests verify three things:
1. the reward tensor API shape/dtype contract
2. annealing schedule parity with the CPU environment
3. end-to-end reward component parity over long synchronized runs
"""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from mlsnake.core import GameStateTuple, Point
from mlsnake.env.reward_shaper import RewardShaper
from mlsnake.env.settings import RewardSettings, SnakeEnvSettings
from mlsnake.env.snake_env import SnakeEnv
from mlsnake.env.tensor_reward_support import finalize_batched_rewards
from mlsnake.env.tensor_snake_env import TensorSnakeEnv

DIR_TO_INT = {"up": 0, "right": 1, "down": 2, "left": 3}


def _devices() -> list[str]:
    """Return the devices available for this test session."""

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _cpu_state_to_int_grid(
    state: GameStateTuple,
    *,
    width: int,
    height: int,
) -> torch.Tensor:
    """Encode CPU state into the tensor-env integer grid format."""

    # The reward tests reuse the same state sync strategy as the parity tests:
    # CPU logic stays the source of truth, tensor state is aligned to it.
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


def _load_cpu_state_into_tensor_env(env: TensorSnakeEnv, cpu_env: SnakeEnv) -> None:
    """Synchronize the single tensor env to the CPU env state."""

    # Frame stack is 1 in these tests, so the latest observation is enough.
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
    env.frame_buffer[0] = env._get_observations(torch.tensor([True], device=env.device))[0]


def _food_to_flat_index(food: Point | None, width: int) -> int:
    """Convert a food position into ``y * width + x`` format."""

    # ``-1`` means "leave the tensor env on random sampling" for that step.
    if food is None:
        return -1
    return int(food.y * width + food.x)


def test_compute_rewards_returns_expected_shapes_and_masks_shape_term() -> None:
    """The reward helper should return float32 vectors and mask shape when needed."""

    env = TensorSnakeEnv(
        num_envs=3,
        width=10,
        height=10,
        max_episode_steps=50,
        max_starvation_steps=20,
        device="cpu",
        frame_stack=1,
        reward_settings=RewardSettings(),
    )

    # Three rows cover the important masking cases:
    # row 0 = ate food, row 1 = terminated, row 2 = ordinary live transition.
    parts = env._compute_rewards(
        ate_food=torch.tensor([True, False, False]),
        terminated=torch.tensor([False, True, False]),
        hit_wall=torch.tensor([False, False, False]),
        hit_self=torch.tensor([False, True, False]),
        starvation=torch.tensor([False, False, False]),
        score=torch.tensor([2, 2, 2], dtype=torch.int32),
        prev_last_food_steps=torch.tensor([4, 4, 4], dtype=torch.int32),
        curr_distance=torch.tensor([3.0, 3.0, 3.0]),
        next_distance=torch.tensor([2.0, 2.0, 2.0]),
        has_curr_food=torch.tensor([True, True, True]),
        has_next_food=torch.tensor([True, True, True]),
        shape_factor=torch.ones(3, dtype=torch.float32),
        speed_factor=torch.ones(3, dtype=torch.float32),
    )

    assert set(parts.keys()) == {"total", "food", "speed", "shape", "step", "death"}
    for value in parts.values():
        assert value.shape == (3,)
        assert value.dtype == torch.float32

    # Shape reward is disabled when food was eaten or the step terminated.
    assert parts["shape"][0].item() == pytest.approx(0.0)
    assert parts["shape"][1].item() == pytest.approx(0.0)
    assert parts["shape"][2].item() != pytest.approx(0.0)


def test_hunger_shaping_boosts_shape_near_starvation_threshold() -> None:
    env = TensorSnakeEnv(
        num_envs=2,
        width=10,
        height=10,
        max_episode_steps=50,
        max_starvation_steps=20,
        device="cpu",
        frame_stack=1,
        reward_settings=RewardSettings(
            use_hunger_shaping=True,
            hunger_shape_start_ratio=0.5,
            hunger_shape_max_multiplier=2.0,
            max_starvation_steps=20,
        ),
    )

    parts = env._compute_rewards(
        ate_food=torch.tensor([False, False]),
        terminated=torch.tensor([False, False]),
        hit_wall=torch.tensor([False, False]),
        hit_self=torch.tensor([False, False]),
        starvation=torch.tensor([False, False]),
        score=torch.tensor([2, 2], dtype=torch.int32),
        prev_last_food_steps=torch.tensor([2, 18], dtype=torch.int32),
        curr_distance=torch.tensor([3.0, 3.0]),
        next_distance=torch.tensor([2.0, 2.0]),
        has_curr_food=torch.tensor([True, True]),
        has_next_food=torch.tensor([True, True]),
        shape_factor=torch.ones(2, dtype=torch.float32),
        speed_factor=torch.ones(2, dtype=torch.float32),
    )

    assert parts["shape"][0].item() == pytest.approx(0.0204, abs=1e-4)
    assert parts["shape"][1].item() == pytest.approx(0.03672, abs=1e-4)
    assert parts["shape"][1].item() > parts["shape"][0].item()


def test_hunger_gated_speed_bonus_scales_speed_and_matches_scalar_reward_shaper() -> None:
    reward_settings = RewardSettings(
        food_speed_bonus_c=0.25,
        food_speed_bonus_T=50,
        use_hunger_gated_speed_bonus=True,
        speed_hunger_start_ratio=0.5,
        speed_hunger_min_scale=0.4,
        speed_hunger_power=2.0,
        max_starvation_steps=20,
    )
    env = TensorSnakeEnv(
        num_envs=3,
        width=10,
        height=10,
        max_episode_steps=50,
        max_starvation_steps=20,
        device="cpu",
        frame_stack=1,
        reward_settings=reward_settings,
    )
    shaper = RewardShaper(reward_settings)

    prev_last_food_steps = torch.tensor([4, 18, 20], dtype=torch.int32)
    parts = env._compute_rewards(
        ate_food=torch.tensor([True, True, True]),
        terminated=torch.tensor([False, False, False]),
        hit_wall=torch.tensor([False, False, False]),
        hit_self=torch.tensor([False, False, False]),
        starvation=torch.tensor([False, False, False]),
        score=torch.tensor([2, 2, 2], dtype=torch.int32),
        prev_last_food_steps=prev_last_food_steps,
        curr_distance=torch.tensor([3.0, 3.0, 3.0]),
        next_distance=torch.tensor([2.0, 2.0, 2.0]),
        has_curr_food=torch.tensor([True, True, True]),
        has_next_food=torch.tensor([True, True, True]),
        shape_factor=torch.ones(3, dtype=torch.float32),
        speed_factor=torch.ones(3, dtype=torch.float32),
    )

    scalar_parts = [
        shaper.compute_reward(
            ate_food=True,
            terminated=False,
            reason=None,
            score=2,
            prev_last_food_steps=int(value.item()),
            curr_distance=3.0,
            next_distance=2.0,
            shape_factor=1.0,
            speed_factor=1.0,
        )
        for value in prev_last_food_steps
    ]

    assert parts["speed"][0].item() == pytest.approx(0.23, abs=1e-5)
    assert parts["speed"][1].item() == pytest.approx(0.09856, abs=1e-5)
    assert parts["speed"][2].item() == pytest.approx(0.06, abs=1e-5)
    assert parts["speed"][1].item() < parts["speed"][0].item()
    assert parts["speed"][2].item() < parts["speed"][1].item()
    assert parts["speed"].tolist() == pytest.approx([item["speed"] for item in scalar_parts], abs=1e-5)


def test_factor_schedule_matches_cpu_reference() -> None:
    """The tensor schedule should numerically match the CPU schedule."""

    cpu_schedule = SnakeEnv._build_factor_schedule(start=100, duration=400)
    tensor_schedule = TensorSnakeEnv._build_factor_schedule(start=100, duration=400)

    # Sample both boundary points and interior points of the annealing window.
    sample_steps = torch.tensor([0, 50, 100, 101, 250, 500, 700], dtype=torch.int64)
    tensor_values = tensor_schedule(sample_steps, batch_size=sample_steps.numel(), device=torch.device("cpu"))
    cpu_values = torch.tensor([cpu_schedule(int(step)) for step in sample_steps.tolist()], dtype=torch.float32)

    assert torch.allclose(tensor_values.cpu(), cpu_values, atol=1e-6)

    repeated = tensor_schedule(250, batch_size=3, device=torch.device("cpu"))
    assert repeated.shape == (3,)
    assert torch.allclose(repeated, torch.full((3,), cpu_schedule(250), dtype=torch.float32))


@pytest.mark.parametrize("device", _devices())
def test_reward_components_match_cpu_for_500_steps(device: str) -> None:
    """Reward components should match the CPU env over a long synchronized run."""

    seed = 9
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    settings = SnakeEnvSettings(
        width=10,
        height=10,
        env_seed=seed,
        max_episode_steps=60,
        frame_stack=1,
        max_starvation_steps=20,
        reward=RewardSettings(),
    )
    cpu_env = SnakeEnv(settings)
    cpu_env.reset()

    tensor_env = TensorSnakeEnv(
        num_envs=1,
        width=10,
        height=10,
        max_episode_steps=60,
        max_starvation_steps=20,
        device=device,
        frame_stack=1,
        seed=seed,
        reward_settings=settings.reward,
    )
    _load_cpu_state_into_tensor_env(tensor_env, cpu_env)

    action_rng = np.random.default_rng(seed)
    transitions_checked = 0

    while transitions_checked < 500:
        action = int(action_rng.integers(0, 3))
        _cpu_obs, cpu_reward, cpu_term, cpu_trunc, cpu_info = cpu_env.step(action)

        # Reuse the forced spawn hook so reward parity can include food events.
        forced_food = torch.tensor(
            [_food_to_flat_index(cpu_env.state.food, tensor_env.width) if cpu_info["ate_food"] else -1],
            dtype=torch.int64,
            device=tensor_env.device,
        )
        tensor_env.set_forced_food_positions(forced_food)
        _tensor_obs, tensor_reward, tensor_term, tensor_trunc, tensor_info = tensor_env.step(
            torch.tensor([action], device=tensor_env.device)
        )
        transitions_checked += 1

        # Start with the control-flow parity checks before comparing floats.
        assert bool(tensor_term[0].item()) == cpu_term
        assert bool(tensor_trunc[0].item()) == cpu_trunc
        # Compare both the returned reward and each named component.
        assert tensor_reward[0].item() == pytest.approx(float(cpu_reward), abs=1e-5)
        assert tensor_info["r_total"][0].item() == pytest.approx(float(cpu_info["r_total"]), abs=1e-5)
        assert tensor_info["r_food"][0].item() == pytest.approx(float(cpu_info["r_food"]), abs=1e-5)
        assert tensor_info["r_speed"][0].item() == pytest.approx(float(cpu_info["r_speed"]), abs=1e-5)
        assert tensor_info["r_shape"][0].item() == pytest.approx(float(cpu_info["r_shape"]), abs=1e-5)
        assert tensor_info["r_step"][0].item() == pytest.approx(float(cpu_info["r_step"]), abs=1e-5)
        assert tensor_info["r_death"][0].item() == pytest.approx(float(cpu_info["r_death"]), abs=1e-5)
        assert tensor_info["r_short"][0].item() == pytest.approx(float(cpu_info.get("r_short", 0.0)), abs=1e-5)
        assert tensor_info["r_starvation_extra"][0].item() == pytest.approx(float(cpu_info.get("r_starvation_extra", 0.0)), abs=1e-5)

        # Potential-based shaping should vanish on food or termination boundaries.
        if cpu_info["ate_food"] or cpu_term:
            assert tensor_info["r_shape"][0].item() == pytest.approx(0.0, abs=1e-6)

        if cpu_term or cpu_trunc:
            # CPU global-step schedules continue across episode resets, so the
            # tensor env keeps its internal global counter too.
            cpu_env.reset()
            _load_cpu_state_into_tensor_env(tensor_env, cpu_env)


def test_reward_breakdown_finalize_parity_with_cpu_reward_shaper() -> None:
    """CPU reward contract and tensor finalize helper should agree exactly."""

    reward = RewardSettings(
        short_ep_min_len=6,
        short_ep_penalty=-0.3,
        short_ep_from_steps=0,
        starvation_extra_penalty=-0.7,
        starvation_extra_from_steps=0,
    )
    shaper = RewardShaper(reward)

    base_rewards = [1.0, 1.0, 1.0]
    reasons = ["hit_wall", "starvation", None]
    ep_lengths = [3, 9, 12]
    ep_foods = [0, 1, 2]
    starvation = torch.tensor([False, True, False])
    episode_ends = torch.tensor([True, True, False])

    tensor_final = finalize_batched_rewards(
        reward_settings=reward,
        rewards=torch.tensor(base_rewards, dtype=torch.float32),
        episode_ends=episode_ends,
        starvation=starvation,
        ep_lengths=torch.tensor(ep_lengths, dtype=torch.int64),
        ep_foods=torch.tensor(ep_foods, dtype=torch.int32),
        global_step=100,
    )

    cpu_final = [
        shaper.finalize_episode_reward(
            base_reward=base_rewards[i],
            ep_len=ep_lengths[i],
            foods_this_ep=ep_foods[i],
            reason=reasons[i],
            global_step=100,
        )
        for i in range(3)
    ]

    assert tensor_final["final_total"].tolist() == pytest.approx([item.final_total for item in cpu_final])
    assert tensor_final["episode_short_penalty"].tolist() == pytest.approx(
        [item.episode_short_penalty for item in cpu_final]
    )
    assert tensor_final["episode_starvation_penalty"].tolist() == pytest.approx(
        [item.episode_starvation_penalty for item in cpu_final]
    )
