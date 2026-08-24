"""Episode-level helper labels for delayed auxiliary supervision."""

from __future__ import annotations


def food_survival_aux_labels(
    ate_food_flags: list[bool],
    *,
    food_horizon: int,
    survival_horizon: int,
) -> tuple[list[bool], list[bool]]:
    """Build per-transition food/survival labels from one episode trace."""

    total = len(ate_food_flags)
    if total <= 0:
        return [], []

    food_window = max(1, int(food_horizon))
    survival_window = max(1, int(survival_horizon))
    food_targets: list[bool] = []
    survival_targets: list[bool] = []

    for idx in range(total):
        food_targets.append(any(ate_food_flags[idx : min(total, idx + food_window)]))
        survival_targets.append((total - 1 - idx) >= survival_window)

    return food_targets, survival_targets


__all__ = ["food_survival_aux_labels"]
