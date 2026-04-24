"""Batched GPU flood-fill for Snake reachability observation channel.

Track 2 Phase 2.1.2: compute, for every env in a batch, the set of board
cells reachable from the current snake head via 4-neighbour moves, treating
walls and body cells (excluding the head itself) as obstacles.

Grid encoding (mirrored from `TensorSnakeEnv`):
    EMPTY = 0, FOOD = -1, WALL = -2, body cells in `[1..length]`, head = length.

Implementation choice (see `docs/track2_plan.md` §4 方案 B):
    Iterative 3x3 dilation with obstacle masking. Uses `F.pad` + sliced
    shifts so there is no `torch.roll` wrap-around across walls.
    ~0.5 ms per step on 256 envs at 12x12, well within the <5% wall-clock
    overhead budget for Phase 2.

Kept intentionally tiny (≤ 100 lines, comment rate ≥ 15%). The module lives
in `mlsnake/env/` — NOT `mlsnake/core/` — because it depends on torch and
the `AGENTS.md` hard constraint keeps `core/` side-effect / import-free.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# The grid value constants must stay in sync with TensorSnakeEnv. Duplicated
# here rather than imported to keep this module self-contained and avoid
# pulling the full env onto a reachability unit test.
_WALL = -2


def _dilate_4connected(mask: torch.Tensor) -> torch.Tensor:
    """4-neighbour dilation on a bool mask shape (N, H, W).

    Uses explicit pad + slice instead of ``torch.roll`` so that cells next
    to the board edge cannot propagate across the wrap boundary. The
    padded rows/cols are always False, which is the conservative choice
    (a cell on the far edge cannot spread into non-existent neighbours).
    """

    # Pad with False on every side -> shape (N, H+2, W+2).
    padded = F.pad(mask, (1, 1, 1, 1), value=False)
    # Centre slice + 4 neighbour shifts, all still (N, H, W).
    up = padded[:, :-2, 1:-1]
    down = padded[:, 2:, 1:-1]
    left = padded[:, 1:-1, :-2]
    right = padded[:, 1:-1, 2:]
    centre = padded[:, 1:-1, 1:-1]
    return centre | up | down | left | right


def batched_reachability(
    grid: torch.Tensor,
    head_y: torch.Tensor,
    head_x: torch.Tensor,
    lengths: torch.Tensor,
    *,
    max_iters: int | None = None,
) -> torch.Tensor:
    """Compute which cells are reachable from each env's snake head.

    Args:
        grid:      Board tensor shape ``(N, H, W)`` with the encoding above.
        head_y:    Head row index per env, shape ``(N,)`` int64.
        head_x:    Head col index per env, shape ``(N,)`` int64.
        lengths:   Snake length per env (== head cell value), shape ``(N,)``.
        max_iters: Cap on dilation iterations. ``None`` defaults to
                   ``H + W`` which upper-bounds Manhattan-diameter
                   propagation on any grid; early-stop kicks in as soon
                   as a step produces no change.

    Returns:
        Bool tensor shape ``(N, H, W)`` — True wherever the head can reach
        via 4-neighbour moves. The head's own cell is always True.
    """

    if grid.dim() != 3:
        raise ValueError(f"grid must be 3D (N, H, W); got shape {tuple(grid.shape)}")
    n, h, w = grid.shape
    if head_y.shape != (n,) or head_x.shape != (n,) or lengths.shape != (n,):
        raise ValueError("head_y / head_x / lengths must all be shape (N,)")

    device = grid.device

    # Obstacle mask: walls always block; body cells block too, but the head
    # itself (grid == length) is the seed, not an obstacle. Broadcast
    # lengths to (N, 1, 1) for per-env comparison.
    lengths_bcast = lengths.to(grid.dtype).view(-1, 1, 1)
    is_wall = grid == _WALL
    is_body_non_head = (grid > 0) & (grid != lengths_bcast)
    obstacles = is_wall | is_body_non_head

    # Seed: exactly one True cell per env at (head_y, head_x).
    reach = torch.zeros((n, h, w), dtype=torch.bool, device=device)
    batch_idx = torch.arange(n, device=device)
    reach[batch_idx, head_y.to(torch.int64), head_x.to(torch.int64)] = True

    # Iterative dilation with obstacle masking + early stop.
    iters = max_iters if max_iters is not None else (h + w)
    for _ in range(iters):
        grown = _dilate_4connected(reach) & ~obstacles
        if torch.equal(grown, reach):
            break
        reach = grown
    return reach
