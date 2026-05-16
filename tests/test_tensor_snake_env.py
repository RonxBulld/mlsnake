"""Phase 1 regression tests for the tensor Snake environment.

These tests deliberately focus on the Phase 1 contract:
- batched reset/step interfaces
- device-correct tensor outputs
- auto-reset behavior
- invariant preservation during long random runs
"""

from __future__ import annotations

import pytest
import torch

from mlsnake.env.tensor_snake_env import TensorSnakeEnv

DIR_TO_INT = {"up": 0, "right": 1, "down": 2, "left": 3}


def _devices() -> list[str]:
    """Return the devices we can verify in the current test session."""

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _make_env(
    *,
    device: str,
    num_envs: int = 8,
    width: int = 10,
    height: int = 10,
    max_episode_steps: int = 50,
    max_starvation_steps: int = 20,
    frame_stack: int = 4,
) -> TensorSnakeEnv:
    """Build a small env with deterministic sampling for repeatable tests."""

    # A fixed seed keeps the food spawn path stable across test runs.
    return TensorSnakeEnv(
        num_envs=num_envs,
        width=width,
        height=height,
        max_episode_steps=max_episode_steps,
        max_starvation_steps=max_starvation_steps,
        device=device,
        frame_stack=frame_stack,
        seed=123,
    )


def _state_to_grid(
    *,
    width: int,
    height: int,
    snake_body: list[tuple[int, int]],
    food: tuple[int, int] | None,
) -> torch.Tensor:
    """Encode a simple snake state into the tensor-env integer grid."""

    # The helper mirrors the production integer-grid contract so the tests can
    # inject exact board layouts without depending on private reset logic.
    grid = torch.zeros((height, width), dtype=torch.int32)
    grid[0, :] = TensorSnakeEnv.WALL
    grid[-1, :] = TensorSnakeEnv.WALL
    grid[:, 0] = TensorSnakeEnv.WALL
    grid[:, -1] = TensorSnakeEnv.WALL

    length = len(snake_body)
    for idx, (x, y) in enumerate(snake_body):
        grid[y, x] = length - idx

    if food is not None:
        food_x, food_y = food
        if grid[food_y, food_x].item() == TensorSnakeEnv.EMPTY:
            grid[food_y, food_x] = TensorSnakeEnv.FOOD
    return grid


def _load_single_env_state(
    env: TensorSnakeEnv,
    *,
    snake_body: list[tuple[int, int]],
    food: tuple[int, int] | None,
    direction: str,
    score: int = 0,
    steps: int = 0,
    last_food_steps: int = 0,
) -> None:
    """Inject a deterministic single-env state for transition tests."""

    # These tests operate on one environment at a time so the intent stays
    # obvious when a specific transition assertion fails.
    env.grid[0] = _state_to_grid(
        width=env.width,
        height=env.height,
        snake_body=snake_body,
        food=food,
    ).to(env.device)
    env.directions[0] = DIR_TO_INT[direction]
    env.scores[0] = score
    env.steps[0] = steps
    env.last_food_steps[0] = last_food_steps
    env.snake_lengths[0] = len(snake_body)
    env.alive[0] = True

    # Keep the stacked observation aligned with the injected board state.
    frame = env._get_observations(torch.tensor([True], device=env.device))
    env.frame_buffer[0] = frame.repeat(1, env.frame_stack, 1, 1)[0]


@pytest.mark.parametrize("device", _devices())
def test_reset_returns_stacked_uint8_observations_on_target_device(device: str) -> None:
    """Reset should respect the CHW uint8 interface on the requested device."""

    env = _make_env(device=device, num_envs=16, frame_stack=4)
    obs, info = env.reset()

    assert obs.shape == (16, 16, 10, 10)
    assert obs.dtype == torch.uint8
    assert obs.device.type == device
    assert bool(info["reset_mask"].all())


@pytest.mark.parametrize("device", _devices())
def test_step_returns_expected_shapes_and_devices(device: str) -> None:
    """Step outputs should stay batched and remain on the env device."""

    env = _make_env(device=device, num_envs=32)
    env.reset()
    actions = torch.randint(0, 3, (32,), device=env.device)

    obs, reward, terminated, truncated, info = env.step(actions)

    assert obs.shape == (32, 16, 10, 10)
    assert reward.shape == (32,)
    assert terminated.shape == (32,)
    assert truncated.shape == (32,)
    assert obs.device.type == device
    assert reward.device.type == device
    assert terminated.device.type == device
    assert truncated.device.type == device
    assert info["reason_codes"].device.type == device
    assert info["terminal_observation"].shape == obs.shape


def test_auto_reset_preserves_terminal_observation_and_restores_valid_state() -> None:
    """Terminal envs should reset immediately and keep a terminal snapshot."""

    env = _make_env(device="cpu", num_envs=1, width=5, height=5, max_episode_steps=50)
    env.reset()

    # Step 1 moves from center (2,2) to (3,2).
    # Step 2 then collides with the border wall at x=4.
    env.step(torch.tensor([1], device=env.device))
    obs, _reward, terminated, truncated, info = env.step(torch.tensor([1], device=env.device))

    assert bool(terminated[0]) is True
    assert bool(truncated[0]) is False
    assert info["reason"][0] == "hit_wall"
    assert torch.count_nonzero(info["terminal_observation"][0]).item() > 0

    # Auto-reset must leave the env ready for the next call.
    # The internal episode counters should already be back at zero.
    assert env.steps[0].item() == 0
    assert env.scores[0].item() == 0
    assert env.last_food_steps[0].item() == 0
    assert obs.shape == (1, 16, 5, 5)

    # The reset state should still satisfy the single-head invariant.
    head_cells = (env.grid == env.snake_lengths.view(-1, 1, 1)).sum(dim=(1, 2))
    assert head_cells.tolist() == [1]


def test_time_limit_truncation_auto_resets() -> None:
    """The env should auto-reset on truncation as well as on termination."""

    env = _make_env(
        device="cpu",
        num_envs=1,
        width=6,
        height=6,
        max_episode_steps=1,
        max_starvation_steps=100,
    )
    env.reset()

    # One step is enough to hit the configured time limit.
    _obs, _reward, terminated, truncated, info = env.step(torch.tensor([1], device=env.device))

    assert bool(terminated[0]) is False
    assert bool(truncated[0]) is True
    assert info["reason"][0] == "time_limit"
    assert env.steps[0].item() == 0


def test_self_collision_sets_reason_and_resets() -> None:
    """Moving into a non-tail body cell should terminate with hit_self."""

    env = _make_env(device="cpu", num_envs=1, width=7, height=7, max_episode_steps=50)
    env.reset()
    _load_single_env_state(
        env,
        snake_body=[(3, 3), (4, 3), (4, 2), (3, 2), (2, 2), (2, 3)],
        food=(5, 5),
        direction="right",
    )

    # Action 0 turns left relative to "right", which points the snake upward
    # into the body segment at (3,2) instead of into the safe tail cell.
    _obs, _reward, terminated, truncated, info = env.step(torch.tensor([0], device=env.device))

    assert bool(terminated[0]) is True
    assert bool(truncated[0]) is False
    assert info["reason"][0] == "hit_self"
    assert env.steps[0].item() == 0


def test_food_respawn_uses_one_empty_cell_after_eating() -> None:
    """Eating should grow the snake and respawn exactly one food item."""

    env = _make_env(device="cpu", num_envs=1, width=6, height=6, frame_stack=1)
    env.reset()
    _load_single_env_state(
        env,
        snake_body=[(2, 2)],
        food=(3, 2),
        direction="right",
    )

    # Action 1 means "straight", so the head moves directly onto the food.
    _obs, _reward, terminated, truncated, info = env.step(torch.tensor([1], device=env.device))

    assert bool(terminated[0]) is False
    assert bool(truncated[0]) is False
    assert bool(info["ate_food"][0]) is True

    # Exactly one new food cell should exist after the head consumes the old one.
    food_cells = torch.nonzero(env.grid[0] == TensorSnakeEnv.FOOD, as_tuple=False)
    assert food_cells.shape[0] == 1

    food_y, food_x = food_cells[0].tolist()
    # New food must appear in the playable interior, never on walls or body.
    assert 0 < food_x < env.width - 1
    assert 0 < food_y < env.height - 1
    assert env.snake_lengths[0].item() == 2


def test_starvation_termination_auto_resets() -> None:
    """The starvation threshold should terminate after a non-food move."""

    env = _make_env(
        device="cpu",
        num_envs=1,
        width=6,
        height=6,
        max_episode_steps=50,
        max_starvation_steps=3,
        frame_stack=1,
    )
    env.reset()
    _load_single_env_state(
        env,
        snake_body=[(2, 2)],
        food=(4, 4),
        direction="right",
        last_food_steps=2,
    )

    # The snake moves to an empty cell, increments ``last_food_steps`` to 3,
    # then terminates because that equals ``max_starvation_steps``.
    _obs, _reward, terminated, truncated, info = env.step(torch.tensor([1], device=env.device))

    assert bool(terminated[0]) is True
    assert bool(truncated[0]) is False
    assert info["reason"][0] == "starvation"
    assert int(info["prev_last_food_steps"][0]) == 2
    assert env.steps[0].item() == 0


@pytest.mark.parametrize(
    ("device", "num_envs", "num_steps"),
    [
        ("cpu", 128, 100),
        pytest.param(
            "cuda",
            1024,
            1000,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(),
                reason="CUDA is not available in this test environment",
            ),
        ),
    ],
)
def test_random_steps_keep_single_head_invariant(
    device: str,
    num_envs: int,
    num_steps: int,
) -> None:
    """Long random runs should keep the state valid after every step."""

    env = _make_env(
        device=device,
        num_envs=num_envs,
        width=10,
        height=10,
        max_episode_steps=200,
        max_starvation_steps=50,
    )
    env.reset()

    for _ in range(num_steps):
        # Random actions stress the transition logic and the auto-reset path.
        actions = torch.randint(0, 3, (num_envs,), device=env.device)
        obs, _reward, _terminated, _truncated, _info = env.step(actions)

        assert obs.shape == (num_envs, 16, 10, 10)
        assert obs.device.type == device
        # Every live board must contain exactly one cell with the max body value.
        head_cells = (env.grid == env.snake_lengths.view(-1, 1, 1)).sum(dim=(1, 2))
        assert torch.all(head_cells == 1), head_cells


# --------------------------------------------------------------------
# Track 2 Phase 2.1: reachability channel integration
# --------------------------------------------------------------------


def test_reachability_channel_off_by_default_keeps_4_channels() -> None:
    """The reachability feature must be opt-in: default constructor yields
    the original 4*frame_stack channel observation space."""

    env = _make_env(device="cpu", num_envs=4, frame_stack=4)
    assert env.use_reachability_channel is False
    assert env.observation_space.shape == (16, 10, 10)
    assert env.frame_buffer.shape == (4, 16, 10, 10)

    obs, _ = env.reset()
    assert obs.shape == (4, 16, 10, 10)
    assert obs.dtype == torch.uint8


def test_reachability_channel_on_extends_to_5_channels() -> None:
    """With use_reachability_channel=True the obs space grows by one
    channel per stacked frame (4 → 5 per frame)."""

    env = TensorSnakeEnv(
        num_envs=4,
        width=10,
        height=10,
        max_episode_steps=50,
        max_starvation_steps=20,
        device="cpu",
        frame_stack=4,
        seed=123,
        use_reachability_channel=True,
    )
    assert env.use_reachability_channel is True
    assert env.observation_space.shape == (20, 10, 10)
    assert env.frame_buffer.shape == (4, 20, 10, 10)

    obs, _ = env.reset()
    assert obs.shape == (4, 20, 10, 10)
    assert obs.dtype == torch.uint8

    # After a couple of steps the shape must remain stable.
    for _ in range(3):
        actions = torch.ones(4, dtype=torch.int64)  # go straight
        obs, _, _, _, _ = env.step(actions)
        assert obs.shape == (4, 20, 10, 10)


def test_reachability_channel_marks_head_cell_reachable() -> None:
    """The 5th (reachability) channel must be non-zero at the head cell
    after reset — the head is always in its own reachability set."""

    env = TensorSnakeEnv(
        num_envs=2,
        width=10,
        height=10,
        max_episode_steps=50,
        max_starvation_steps=20,
        device="cpu",
        frame_stack=1,  # keep obs small for direct inspection
        seed=123,
        use_reachability_channel=True,
    )
    obs, _ = env.reset()
    # frame_stack=1, channels per frame = 5, so obs[:, 4] is the reachability plane.
    reach_plane = obs[:, 4]
    head_y, head_x = env._find_heads()
    for i in range(2):
        assert reach_plane[i, int(head_y[i]), int(head_x[i])].item() == 255
