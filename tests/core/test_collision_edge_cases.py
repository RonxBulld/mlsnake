"""Edge case tests for collision detection."""

import pytest

from mlsnake.core import Point, GameStateTuple, check_collision


@pytest.mark.parametrize("direction,expected_collision", [
    ("up", True),     # Moving into top wall
    ("down", True),   # Moving into bottom wall
    ("left", True),   # Moving into left wall
    ("right", True),  # Moving into right wall
])
def test_wall_collision_all_directions(direction, expected_collision):
    """Test wall collision from all four directions."""
    width, height = 10, 10
    
    # Position snake near each wall
    positions = {
        "up": Point(5, 1),      # One cell from top
        "down": Point(5, 8),    # One cell from bottom
        "left": Point(1, 5),    # One cell from left
        "right": Point(8, 5),   # One cell from right
    }
    
    moves = {
        "up": Point(5, 0),
        "down": Point(5, 9),
        "left": Point(0, 5),
        "right": Point(9, 5),
    }
    
    head = positions[direction]
    new_head = moves[direction]
    body = [head]
    
    collision, reason = check_collision(new_head, body, width, height)
    
    assert collision == expected_collision
    if expected_collision:
        assert reason == "hit_wall"


def test_self_collision_at_turn():
    """Test self-collision when turning into body."""
    width, height = 10, 10
    
    # Snake in L-shape: head at (5,5), body at (4,5), (4,6), (5,6)
    # If head moves to (5,6), it hits the tail
    body = [Point(5, 5), Point(4, 5), Point(4, 6), Point(5, 6)]
    new_head = Point(5, 6)
    
    collision, reason = check_collision(new_head, body, width, height)
    
    assert collision is True
    assert reason == "hit_self"


def test_no_collision_moving_into_tail_position():
    """Moving into current tail position should not collide (tail moves away)."""
    width, height = 10, 10
    
    # Snake: head at (5,5), tail at (6,5)
    # Moving to (6,5) is OK because tail will move
    body = [Point(5, 5), Point(6, 5)]
    new_head = Point(6, 5)
    
    # When not eating, body_for_collision excludes tail
    body_for_collision = body[:-1]
    
    collision, reason = check_collision(new_head, body_for_collision, width, height)
    
    assert collision is False
    assert reason is None


def test_collision_with_custom_walls():
    """Test collision with custom interior walls."""
    width, height = 10, 10
    
    # Add interior wall at (5, 5)
    walls = [Point(5, 5)]
    head = Point(5, 4)
    new_head = Point(5, 5)
    body = [head]
    
    collision, reason = check_collision(new_head, body, width, height, walls=walls)
    
    assert collision is True
    assert reason == "hit_wall"


def test_corner_collision():
    """Test collision at grid corners."""
    width, height = 10, 10
    
    # Try to move to corner (0, 0) - should hit wall
    body = [Point(1, 1)]
    new_head = Point(0, 0)
    
    collision, reason = check_collision(new_head, body, width, height)
    
    assert collision is True
    assert reason == "hit_wall"


def test_out_of_bounds_negative():
    """Test collision when moving to negative coordinates."""
    width, height = 10, 10
    
    body = [Point(1, 1)]
    new_head = Point(-1, 1)
    
    collision, reason = check_collision(new_head, body, width, height)
    
    assert collision is True
    assert reason == "hit_wall"


def test_out_of_bounds_exceeds_dimensions():
    """Test collision when exceeding grid dimensions."""
    width, height = 10, 10
    
    body = [Point(5, 5)]
    new_head = Point(10, 5)  # width is 10, so valid range is 0-9
    
    collision, reason = check_collision(new_head, body, width, height)
    
    assert collision is True
    assert reason == "hit_wall"


def test_long_snake_self_collision():
    """Test self-collision with a longer snake."""
    width, height = 10, 10
    
    # Create a snake that curves back on itself
    body = [
        Point(5, 5),  # head
        Point(5, 4),
        Point(5, 3),
        Point(6, 3),
        Point(6, 4),
        Point(6, 5),  # curves back
    ]
    
    # Try to move head to (6, 5) where body segment exists
    new_head = Point(6, 5)
    
    collision, reason = check_collision(new_head, body, width, height)
    
    assert collision is True
    assert reason == "hit_self"
