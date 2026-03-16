"""Type definitions for game step results."""

from __future__ import annotations

from typing import NamedTuple, Optional

from .types import GameStateTuple


class StepResult(NamedTuple):
    """Result of a single game step.
    
    单步游戏结果。
    
    Attributes:
        state: New game state after the step
        game_over: Whether the game has ended
        reason: Termination reason if game_over is True
    """
    state: GameStateTuple
    game_over: bool
    reason: Optional[str]
