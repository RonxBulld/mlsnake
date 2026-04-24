"""Unit tests for ``mlsnake.env.reachability.batched_reachability``.

Runs on CPU (no GPU required) — the implementation is pure torch with no
device-specific ops, so CPU tests cover GPU correctness too.
"""

from __future__ import annotations

import torch

from mlsnake.env.reachability import batched_reachability

# Grid value conventions mirror TensorSnakeEnv.
_EMPTY = 0
_FOOD = -1
_WALL = -2


def _make_empty_room(h: int, w: int) -> torch.Tensor:
    """Return a 1-env grid (1, H, W) with only perimeter walls."""
    g = torch.zeros((1, h, w), dtype=torch.int32)
    g[0, 0, :] = _WALL
    g[0, -1, :] = _WALL
    g[0, :, 0] = _WALL
    g[0, :, -1] = _WALL
    return g


def _place_body(
    grid: torch.Tensor,
    env: int,
    body_cells: list[tuple[int, int]],
) -> int:
    """Place snake body at given (y, x) cells; last tuple is head. Returns
    length = head value. Body cells get 1..length with head = length."""
    length = len(body_cells)
    for idx, (y, x) in enumerate(body_cells, start=1):
        grid[env, y, x] = idx
    return length


# ---------------------------------------------------------------- tests


def test_empty_room_fills_interior() -> None:
    """With only walls and a single head cell, every interior cell is reachable."""
    h, w = 6, 6
    grid = _make_empty_room(h, w)
    length = _place_body(grid, 0, [(3, 3)])
    lengths = torch.tensor([length], dtype=torch.int32)
    head_y = torch.tensor([3], dtype=torch.int64)
    head_x = torch.tensor([3], dtype=torch.int64)
    reach = batched_reachability(grid, head_y, head_x, lengths)

    # Interior = all non-wall cells.
    assert reach[0, 3, 3].item() is True  # head itself
    expected = grid[0] != _WALL
    assert torch.equal(reach[0], expected)


def test_wall_blocks_propagation() -> None:
    """A wall line splits the board into two rooms; head in one room
    cannot reach the other."""
    h, w = 6, 6
    grid = _make_empty_room(h, w)
    # Vertical wall down column 3 from row 1 to row 4 (inclusive).
    for y in range(1, 5):
        grid[0, y, 3] = _WALL
    length = _place_body(grid, 0, [(2, 1)])
    lengths = torch.tensor([length], dtype=torch.int32)
    head_y = torch.tensor([2], dtype=torch.int64)
    head_x = torch.tensor([1], dtype=torch.int64)
    reach = batched_reachability(grid, head_y, head_x, lengths)

    # Left side reachable; right side (col 4) unreachable.
    assert reach[0, 2, 1].item() is True
    assert reach[0, 2, 2].item() is True
    assert reach[0, 2, 4].item() is False
    assert reach[0, 3, 4].item() is False


def test_body_blocks_but_head_seeds() -> None:
    """Body cells are obstacles; head cell is reachable (it's the seed)."""
    h, w = 6, 6
    grid = _make_empty_room(h, w)
    # Snake: tail at (3,1), body (3,2), head at (3,3). length=3, head value=3.
    length = _place_body(grid, 0, [(3, 1), (3, 2), (3, 3)])
    lengths = torch.tensor([length], dtype=torch.int32)
    head_y = torch.tensor([3], dtype=torch.int64)
    head_x = torch.tensor([3], dtype=torch.int64)
    reach = batched_reachability(grid, head_y, head_x, lengths)

    # Head is reachable (seed).
    assert reach[0, 3, 3].item() is True
    # Body cells (tail, mid-body) are obstacles → not reachable.
    assert reach[0, 3, 1].item() is False
    assert reach[0, 3, 2].item() is False
    # Neighbours of head that are free must be reachable.
    assert reach[0, 2, 3].item() is True
    assert reach[0, 4, 3].item() is True


def test_fully_enclosed_head_has_only_itself() -> None:
    """Head boxed in on all 4 neighbours by body → only head reachable."""
    h, w = 6, 6
    grid = _make_empty_room(h, w)
    # Head at (2,2) with body surrounding the 4 cardinal neighbours.
    # Snake path: tail(2,1)-body(1,2)-body(3,2)-body(2,3)-head(2,2). Not
    # physically possible in real game, but the reachability function
    # only cares about the static obstacle map.
    grid[0, 2, 1] = 1
    grid[0, 1, 2] = 2
    grid[0, 3, 2] = 3
    grid[0, 2, 3] = 4
    grid[0, 2, 2] = 5  # head, length=5
    lengths = torch.tensor([5], dtype=torch.int32)
    head_y = torch.tensor([2], dtype=torch.int64)
    head_x = torch.tensor([2], dtype=torch.int64)
    reach = batched_reachability(grid, head_y, head_x, lengths)

    # Only head cell is reachable.
    assert reach[0].sum().item() == 1
    assert reach[0, 2, 2].item() is True


def test_food_is_walkable() -> None:
    """FOOD cells must be treated as reachable (snake can move onto food)."""
    h, w = 6, 6
    grid = _make_empty_room(h, w)
    grid[0, 1, 1] = _FOOD
    length = _place_body(grid, 0, [(3, 3)])
    lengths = torch.tensor([length], dtype=torch.int32)
    head_y = torch.tensor([3], dtype=torch.int64)
    head_x = torch.tensor([3], dtype=torch.int64)
    reach = batched_reachability(grid, head_y, head_x, lengths)

    assert reach[0, 1, 1].item() is True


def test_batch_independence() -> None:
    """Two envs in the same batch must produce independent reach maps."""
    h, w = 5, 5
    grid = torch.zeros((2, h, w), dtype=torch.int32)
    # Env 0: fully walled perimeter, head at center.
    grid[0] = _make_empty_room(h, w)[0]
    grid[0, 2, 2] = 1
    # Env 1: head trapped (no neighbours free).
    grid[1] = _make_empty_room(h, w)[0]
    grid[1, 1, 2] = 1
    grid[1, 3, 2] = 2
    grid[1, 2, 1] = 3
    grid[1, 2, 3] = 4
    grid[1, 2, 2] = 5

    lengths = torch.tensor([1, 5], dtype=torch.int32)
    head_y = torch.tensor([2, 2], dtype=torch.int64)
    head_x = torch.tensor([2, 2], dtype=torch.int64)
    reach = batched_reachability(grid, head_y, head_x, lengths)

    # Env 0: every interior cell reachable → 9 cells.
    assert reach[0].sum().item() == 9
    # Env 1: only head reachable → 1 cell.
    assert reach[1].sum().item() == 1


def test_no_wrap_across_walls() -> None:
    """The implementation must not wrap around board edges."""
    # Setup: 4x4 grid whose outer row is ALL walls (no interior rim).
    # A proper flood-fill should NOT leak from (1,3) to (1,0) via wrap.
    h, w = 4, 4
    grid = torch.full((1, h, w), _WALL, dtype=torch.int32)
    grid[0, 1, 1] = _EMPTY
    grid[0, 1, 2] = _EMPTY
    grid[0, 1, 3] = 1  # head, length=1
    lengths = torch.tensor([1], dtype=torch.int32)
    head_y = torch.tensor([1], dtype=torch.int64)
    head_x = torch.tensor([3], dtype=torch.int64)
    reach = batched_reachability(grid, head_y, head_x, lengths)

    # Only (1,1), (1,2), (1,3) reachable; (1,0) is wall; no wrap.
    assert reach[0, 1, 0].item() is False  # wall cell
    assert reach[0, 1, 1].item() is True
    assert reach[0, 1, 2].item() is True
    assert reach[0, 1, 3].item() is True
    # Other rows are all walls.
    assert reach[0].sum().item() == 3


def test_early_stop_saves_iterations() -> None:
    """Passing max_iters=1 should only grow one step from the head."""
    h, w = 6, 6
    grid = _make_empty_room(h, w)
    grid[0, 3, 3] = 1  # head
    lengths = torch.tensor([1], dtype=torch.int32)
    head_y = torch.tensor([3], dtype=torch.int64)
    head_x = torch.tensor([3], dtype=torch.int64)
    reach = batched_reachability(grid, head_y, head_x, lengths, max_iters=1)

    # After 1 dilation: head + 4 neighbours reachable (5 cells total).
    assert reach[0].sum().item() == 5
    assert reach[0, 3, 3].item() is True
    assert reach[0, 2, 3].item() is True
    assert reach[0, 4, 3].item() is True
    assert reach[0, 3, 2].item() is True
    assert reach[0, 3, 4].item() is True
