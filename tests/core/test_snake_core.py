import numpy as np
import pytest

from mlsnake.core import (
    Point,
    GameStateTuple,
    snake_game_step,
    state_to_grid,
    grid_to_state,
    GameState,
)


def test_tail_overlap_is_not_self_collision():
    """Moving into the current tail cell without eating must be legal."""
    width, height = 6, 6
    # head at (3,3), tail at (2,3)
    state = GameStateTuple(snake_body=[Point(3, 3), Point(2, 3)], food=None)

    # Move left (straight) with direction 'left' so new_head == (2,3) (tail cell)
    new_state, game_over, reason = snake_game_step(
        state, width, height, direction="left", action="straight"
    )

    assert game_over is False, f"Unexpected game over: {reason}"
    # New head should be at the old tail position
    assert new_state.snake_body[0] == Point(2, 3)


def test_state_to_grid_does_not_consume_walls_iterable():
    """Walls provided as a generator should be applied even if iterated multiple times internally."""
    width, height = 5, 5

    # Single interior wall at (2,2)
    walls_gen = ((2, 2) for _ in range(1))
    grid = state_to_grid(
        width,
        height,
        snake_body=[Point(1, 1)],
        snake_head=Point(1, 1),
        food=None,
        walls=walls_gen,
    )

    # Empty channel should be 0 at wall coordinate
    assert grid[0, 2, 2] == 0, "Empty channel should be zero at wall positions"
    # And 1 at a non-occupied interior position
    assert grid[0, 1, 2] == 1


def test_grid_to_state_returns_points():
    """grid_to_state should return Point objects as annotated."""
    width, height = 5, 5
    grid = np.full((height, width), GameState.EMPTY.value, dtype=np.int32)

    # Place head, body and food
    grid[2, 2] = GameState.SNAKE_HEAD.value
    grid[3, 2] = GameState.SNAKE_BODY.value
    grid[4, 4] = GameState.FOOD.value

    snake_body, snake_head, food = grid_to_state(grid)

    assert isinstance(snake_head, Point)
    assert all(isinstance(p, Point) for p in snake_body)
    assert isinstance(food, Point)
    assert snake_head == Point(2, 2)
    assert snake_body[0] == Point(2, 2)
    assert Point(2, 3) in snake_body
    assert food == Point(4, 4)

