"""Core gameplay transitions for Snake."""

from __future__ import annotations

import random
from typing import Iterable, Optional, Tuple, Union

from .movement import get_new_direction, get_new_head_position
from .step_result import StepResult
from .types import GameStateTuple, Point


def check_collision(
    head: Point,
    body: list[Point],
    width: int,
    height: int,
    walls: Optional[Iterable[Union[Point, tuple[int, int]]]] = None,
) -> Tuple[bool, Optional[str]]:
    """Check collision status for a proposed head position."""

    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"无效的width: {width}，必须是正整数")
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"无效的height: {height}，必须是正整数")

    if not isinstance(head, Point):
        raise TypeError(f"head必须是Point对象，得到{type(head)}")
    if not isinstance(body, list):
        raise TypeError(f"body必须是列表，得到{type(body)}")
    for i, segment in enumerate(body):
        if not isinstance(segment, Point):
            raise TypeError(f"body[{i}]必须是Point对象，得到{type(segment)}")

    wall_set: set[Point] = set()
    if walls is not None:
        for i, wall in enumerate(walls):
            if isinstance(wall, Point):
                wall_set.add(wall)
            elif (
                isinstance(wall, tuple)
                and len(wall) == 2
                and all(isinstance(coord, int) for coord in wall)
            ):
                wall_set.add(Point(*wall))
            else:
                raise TypeError(f"walls[{i}]必须是Point对象或(x,y)整型元组，得到{type(wall)}")

    if head.x < 0 or head.x >= width or head.y < 0 or head.y >= height:
        return True, "hit_wall"
    if head.x == 0 or head.x == width - 1 or head.y == 0 or head.y == height - 1:
        return True, "hit_wall"
    if head in wall_set:
        return True, "hit_wall"
    if head in body:
        return True, "hit_self"
    return False, None


def snake_game_step(
    state: GameStateTuple,
    width: int,
    height: int,
    direction: str,
    action: str,
    steps: int = 0,
    score: int = 0,
    last_food_steps: int = 0,
    max_starvation_steps: int = 200,
) -> StepResult:
    """Pure transition function for one snake step.
    
    Returns:
        StepResult with new state, game_over flag, and optional reason.
    """

    if not isinstance(state, GameStateTuple):
        raise TypeError(f"state必须是GameStateTuple，得到{type(state)}")

    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"无效的width: {width}，必须是正整数")
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"无效的height: {height}，必须是正整数")
    if not isinstance(steps, int) or steps < 0:
        raise ValueError(f"无效的steps: {steps}，必须是非负整数")
    if not isinstance(score, int):
        raise TypeError(f"score必须是整数，得到{type(score)}")
    if score < 0:
        raise ValueError(f"无效的score: {score}，必须是非负整数")
    if not isinstance(last_food_steps, int) or last_food_steps < 0:
        raise ValueError(f"无效的last_food_steps: {last_food_steps}，必须是非负整数")
    if not isinstance(max_starvation_steps, int) or max_starvation_steps < 0:
        raise ValueError(
            f"无效的max_starvation_steps: {max_starvation_steps}，必须是非负整数"
        )

    if not isinstance(direction, str):
        raise TypeError(f"direction必须是字符串，得到{type(direction)}")
    valid_directions = ["up", "down", "left", "right"]
    if direction not in valid_directions:
        raise ValueError(f"无效的direction: '{direction}'，必须是 {valid_directions} 之一")

    if not isinstance(action, str):
        raise TypeError(f"action必须是字符串，得到{type(action)}")
    valid_actions = ["left", "right", "straight"]
    if action not in valid_actions:
        raise ValueError(f"无效的action: '{action}'，必须是 {valid_actions} 之一")

    snake_body = state.snake_body
    snake_head = state.head
    food = state.food

    if not isinstance(snake_body, list):
        raise TypeError(f"snake_body必须是列表，得到{type(snake_body)}")
    for i, body_part in enumerate(snake_body):
        if not isinstance(body_part, Point):
            raise TypeError(f"snake_body[{i}]必须是Point对象，得到{type(body_part)}")

    if state.snake_body:
        snake_head = state.snake_body[0]
        if not isinstance(snake_head, Point):
            raise TypeError(f"snake_body[0]必须是Point对象，得到{type(snake_head)}")
    else:
        raise ValueError("snake_body不能为空")

    if food is not None and not isinstance(food, Point):
        raise TypeError(f"food必须是Point对象或None，得到{type(food)}")

    new_direction = get_new_direction(direction, action)
    new_head = get_new_head_position(snake_head, new_direction)

    ate_food = (snake_head == food) or (new_head == food)
    body_for_collision = snake_body if ate_food else snake_body[:-1]
    collision, collision_reason = check_collision(
        new_head, body_for_collision, width, height, state.walls
    )
    if collision:
        return StepResult(state, True, collision_reason)

    new_body = snake_body.copy()
    if ate_food:
        new_body.insert(0, new_head)
        new_last_food_steps = 0
        new_food = None
    else:
        new_body.insert(0, new_head)
        new_body.pop()
        new_last_food_steps = last_food_steps + 1
        new_food = food

    if new_last_food_steps >= max_starvation_steps:
        new_state = GameStateTuple(snake_body=new_body, food=new_food, walls=state.walls)
        return StepResult(new_state, True, "starvation")

    new_state = GameStateTuple(snake_body=new_body, food=new_food, walls=state.walls)
    return StepResult(new_state, False, None)


def generate_random_food(state: GameStateTuple, width: int, height: int) -> Point:
    """Generate food position inside playable region without overlap."""

    if not isinstance(state, GameStateTuple):
        raise TypeError(f"state必须是GameStateTuple，得到{type(state)}")
    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"无效的width: {width}，必须是正整数")
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"无效的height: {height}，必须是正整数")

    occupied = set()
    if state.snake_body:
        occupied.update(state.snake_body)
    if state.walls:
        occupied.update(state.walls)

    if width <= 2 or height <= 2:
        return Point(-1, -1)

    available_positions: list[Point] = []
    for x in range(1, width - 1):
        for y in range(1, height - 1):
            point = Point(x, y)
            if point not in occupied:
                available_positions.append(point)

    if not available_positions:
        return Point(-1, -1)
    return random.choice(available_positions)


def create_initial_state(
    width: int = 20,
    height: int = 20,
    walls: Optional[Iterable[Union[Point, tuple[int, int]]]] = None,
) -> GameStateTuple:
    """Create initial game state with border walls and random food."""

    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"无效的width: {width}，必须是正整数")
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"无效的height: {height}，必须是正整数")

    snake_head = Point(width // 2, height // 2)
    snake_body = [snake_head]

    wall_list: list[Point] = []
    if width > 1 and height > 1:
        for x in range(width):
            wall_list.append(Point(x, 0))
        for x in range(width):
            wall_list.append(Point(x, height - 1))
        for y in range(1, height - 1):
            wall_list.append(Point(0, y))
        for y in range(1, height - 1):
            wall_list.append(Point(width - 1, y))

    if walls is not None:
        for i, wall in enumerate(walls):
            if isinstance(wall, Point):
                wall_list.append(wall)
            elif (
                isinstance(wall, tuple)
                and len(wall) == 2
                and all(isinstance(coord, int) for coord in wall)
            ):
                wall_list.append(Point(*wall))
            else:
                raise TypeError(f"walls[{i}]必须是Point对象或(x,y)整型元组，得到{type(wall)}")

    wall_points = tuple(wall_list)

    if width == 1 and height == 1:
        food = snake_head
    else:
        temp_state = GameStateTuple(snake_body=snake_body, food=Point(0, 0), walls=wall_points)
        food = generate_random_food(temp_state, width, height)

    return GameStateTuple(snake_body=snake_body, food=food, walls=wall_points)
