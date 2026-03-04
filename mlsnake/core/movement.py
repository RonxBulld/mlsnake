"""Movement and orientation helpers for Snake."""

from __future__ import annotations

from .types import Point


def get_new_direction(current_direction: str, action: str) -> str:
    """Compute new direction from current orientation and relative action."""

    if not isinstance(current_direction, str):
        raise TypeError(f"current_direction必须是字符串，得到{type(current_direction)}")
    if not isinstance(action, str):
        raise TypeError(f"action必须是字符串，得到{type(action)}")

    valid_directions = ["up", "down", "left", "right"]
    valid_actions = ["left", "right", "straight"]

    if current_direction not in valid_directions:
        raise ValueError(
            f"无效的current_direction: '{current_direction}'，必须是 {valid_directions} 之一"
        )
    if action not in valid_actions:
        raise ValueError(f"无效的action: '{action}'，必须是 {valid_actions} 之一")

    directions = ["up", "right", "down", "left"]
    current_idx = directions.index(current_direction)

    if action == "left":
        new_idx = (current_idx - 1) % 4
    elif action == "right":
        new_idx = (current_idx + 1) % 4
    else:
        new_idx = current_idx
    return directions[new_idx]


def get_new_head_position(head: Point, direction: str) -> Point:
    """Move head by one cell according to direction."""

    if not isinstance(head, Point):
        raise TypeError(f"head必须是Point对象，得到{type(head)}")
    if not isinstance(direction, str):
        raise TypeError(f"direction必须是字符串，得到{type(direction)}")

    valid_directions = ["up", "down", "left", "right"]
    if direction not in valid_directions:
        raise ValueError(f"无效的direction: {direction}，必须是 {valid_directions} 之一")

    if direction == "up":
        return Point(head.x, head.y - 1)
    if direction == "down":
        return Point(head.x, head.y + 1)
    if direction == "left":
        return Point(head.x - 1, head.y)
    return Point(head.x + 1, head.y)
