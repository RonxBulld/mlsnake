"""Core value types for Snake game logic."""

from __future__ import annotations

from enum import Enum
from typing import List, NamedTuple, Optional, Tuple


class Point:
    """2D coordinate point."""

    __slots__ = ("x", "y")

    def __init__(self, x: int, y: int):
        self.x = x
        self.y = y

    def __add__(self, other: "Point") -> "Point":
        if isinstance(other, Point):
            return Point(self.x + other.x, self.y + other.y)
        raise TypeError(f"不支持与类型 {type(other)} 的加法运算")

    def __sub__(self, other: "Point") -> "Point":
        if isinstance(other, Point):
            return Point(self.x - other.x, self.y - other.y)
        raise TypeError(f"不支持与类型 {type(other)} 的减法运算")

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Point):
            return self.x == other.x and self.y == other.y
        return False

    def __hash__(self) -> int:
        return hash((self.x, self.y))

    def __repr__(self) -> str:
        return f"Point({self.x}, {self.y})"

    def __iter__(self):
        yield self.x
        yield self.y


class GameState(Enum):
    """Grid label encoding."""

    EMPTY = 0
    SNAKE_BODY = 1
    SNAKE_HEAD = 2
    FOOD = 3
    WALL = 4

    def __str__(self) -> str:
        return self.name.lower()

    def __int__(self) -> int:
        return self.value


class GameStateTuple(NamedTuple):
    """Snake game state tuple.

    ``snake_body[0]`` is always the head position.
    """

    snake_body: List[Point]
    food: Optional[Point]
    walls: Tuple[Point, ...] = ()

    @property
    def snake_head(self) -> Point:
        return self.snake_body[0] if self.snake_body else Point(-1, -1)

    @property
    def head(self) -> Point:
        return self.snake_body[0] if self.snake_body else Point(-1, -1)
