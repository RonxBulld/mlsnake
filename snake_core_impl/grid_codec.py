"""Grid encoders/decoders for Snake game state."""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple, Union

import numpy as np

from .types import GameState, Point


def state_to_grid(
    width: int,
    height: int,
    snake_body: List[Union[Point, Tuple[int, int]]],
    snake_head: Union[Point, Tuple[int, int]],
    food: Union[Point, Tuple[int, int], None],
    walls: Optional[Iterable[Union[Point, Tuple[int, int]]]] = None,
) -> np.ndarray:
    """Encode game entities into a 4-channel float32 grid in [0, 1]."""

    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"无效的width: {width}，必须是正整数")
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"无效的height: {height}，必须是正整数")

    grid = np.zeros((4, height, width), dtype=np.float32)
    walls_coords = set()
    walls_list = list(walls) if walls is not None else []
    if (not walls_list) and height > 1 and width > 1:
        for x in range(width):
            walls_coords.add((x, 0))
            walls_coords.add((x, height - 1))
        for y in range(height):
            walls_coords.add((0, y))
            walls_coords.add((width - 1, y))

    def to_coords(pos):
        if isinstance(pos, Point):
            return (pos.x, pos.y)
        if isinstance(pos, tuple) and len(pos) == 2:
            return pos
        raise TypeError(f"位置必须是Point对象或(x,y)元组，得到{type(pos)}")

    body_coords: List[Tuple[int, int]] = []
    if snake_body:
        for body_part in snake_body:
            body_coords.append(to_coords(body_part))

    length = len(body_coords)
    if length > 1:
        for idx, (x, y) in enumerate(body_coords[1:], start=1):
            j = idx - 1
            val = 1.0 - float(j + 1) / float(length + 1)
            if 0 < x < width - 1 and 0 < y < height - 1:
                grid[1, y, x] = val

    if snake_head is not None:
        x, y = to_coords(snake_head)
        if (0 < x < width - 1 and 0 < y < height - 1) or (width == 1 and height == 1):
            grid[1, y, x] = 0.0
            grid[2, y, x] = 1.0

    if food is not None:
        x, y = to_coords(food)
        if (0 < x < width - 1 and 0 < y < height - 1) or (width == 1 and height == 1):
            if (width == 1 and height == 1) or not (
                snake_head is not None and (x, y) == to_coords(snake_head)
            ):
                grid[3, y, x] = 1.0

    if walls_list:
        for wall in walls_list:
            x, y = to_coords(wall)
            if 0 <= x < width and 0 <= y < height:
                walls_coords.add((x, y))

    for y in range(height):
        for x in range(width):
            if (x, y) not in walls_coords:
                occupied = bool(grid[1, y, x]) or bool(grid[2, y, x]) or bool(grid[3, y, x])
                if not occupied:
                    grid[0, y, x] = 1.0

    return grid


def grid_to_state(grid: np.ndarray) -> Tuple[List[Point], Point, Optional[Point]]:
    """Decode legacy 2D label grid into ``snake_body``, ``snake_head``, ``food``."""

    if not isinstance(grid, np.ndarray):
        raise TypeError(f"grid必须是numpy数组，得到{type(grid)}")
    if grid.ndim != 2:
        raise ValueError(f"grid必须是二维数组，得到{grid.ndim}维")

    height, width = grid.shape
    snake_body: List[Point] = []
    snake_head: Optional[Point] = None
    food: Optional[Point] = None

    for y in range(height):
        for x in range(width):
            value = grid[y, x]
            point = Point(x, y)
            if value == GameState.SNAKE_HEAD.value:
                snake_head = point
            elif value == GameState.SNAKE_BODY.value:
                snake_body.append(point)
            elif value == GameState.FOOD.value:
                food = point

    if snake_head is None and snake_body:
        snake_head = snake_body[0]
        snake_body = snake_body[1:]
    elif snake_head is None and food is not None and height == 1 and width == 1:
        snake_head = food

    if snake_head is not None and snake_head not in snake_body:
        snake_body.insert(0, snake_head)

    if (
        snake_head is not None
        and food is not None
        and snake_head == food
        and not (height == 1 and width == 1)
    ):
        food = None

    return snake_body, snake_head, food
