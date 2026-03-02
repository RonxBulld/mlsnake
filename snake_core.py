"""Backward-compatible import surface for Snake core game logic."""

from snake_core_impl import (
    GameState,
    GameStateTuple,
    Point,
    check_collision,
    create_initial_state,
    generate_random_food,
    get_new_direction,
    get_new_head_position,
    grid_to_state,
    snake_game_step,
    state_to_grid,
)

__all__ = [
    "Point",
    "GameState",
    "GameStateTuple",
    "get_new_direction",
    "get_new_head_position",
    "check_collision",
    "snake_game_step",
    "generate_random_food",
    "create_initial_state",
    "state_to_grid",
    "grid_to_state",
]
