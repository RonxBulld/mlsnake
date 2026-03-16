"""Snake core game logic (zero external deps)."""

from .gameplay import (
    check_collision,
    create_initial_state,
    generate_random_food,
    snake_game_step,
)
from .grid_codec import grid_to_state, state_to_grid
from .movement import get_new_direction, get_new_head_position
from .step_result import StepResult
from .types import GameState, GameStateTuple, Point

__all__ = [
    "Point",
    "GameState",
    "GameStateTuple",
    "StepResult",
    "get_new_direction",
    "get_new_head_position",
    "check_collision",
    "snake_game_step",
    "generate_random_food",
    "create_initial_state",
    "state_to_grid",
    "grid_to_state",
]
