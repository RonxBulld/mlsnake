"""Statistics helpers for evaluation reports."""

from __future__ import annotations

import numpy as np


def safe_stats(xs: list[float]) -> tuple[float, float, float, float]:
    """Return mean/min/max/std for a numeric list."""
    arr = np.asarray(xs, dtype=np.float64)
    return float(arr.mean()), float(arr.min()), float(arr.max()), float(arr.std(ddof=0))


def summarize_and_print(
    *,
    episodes: int,
    foods: list[int],
    lengths: list[int],
    returns: list[float],
    reasons: list[str],
) -> None:
    """Print evaluation summary metrics with reason counts."""
    avg_foods, min_foods, max_foods, std_foods = safe_stats(foods)
    avg_len, min_len, max_len, std_len = safe_stats(lengths)
    avg_ret, min_ret, max_ret, std_ret = safe_stats(returns)

    reason_counts: dict[str, int] = {}
    for reason in reasons:
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    print("\n==== Evaluation Summary ====")
    print(f"Episodes            : {episodes}")
    print(
        f"Foods per episode   : avg={avg_foods:.2f}, min={min_foods}, "
        f"max={max_foods}, std={std_foods:.2f}"
    )
    print(
        f"Steps per episode   : avg={avg_len:.1f}, min={min_len}, "
        f"max={max_len}, std={std_len:.1f}"
    )
    print(
        f"Total return        : avg={avg_ret:.3f}, min={min_ret:.3f}, "
        f"max={max_ret:.3f}, std={std_ret:.3f}"
    )
    print("End reasons         :")
    for reason, count in sorted(reason_counts.items(), key=lambda item: (-item[1], item[0])):
        print(f"  - {reason}: {count}")
