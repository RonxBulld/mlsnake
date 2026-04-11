"""Statistics helpers for evaluation reports."""

from __future__ import annotations

import json
import os

import numpy as np


def safe_stats(xs: list[float]) -> tuple[float, float, float, float]:
    """Return mean/min/max/std for a numeric list."""
    arr = np.asarray(xs, dtype=np.float64)
    return float(arr.mean()), float(arr.min()), float(arr.max()), float(arr.std(ddof=0))


def _tail_stats(xs: list[float]) -> dict[str, float]:
    """Return percentile and lower-tail summary metrics."""

    arr = np.asarray(xs, dtype=np.float64)
    if arr.size == 0:
        return {"p10": 0.0, "p25": 0.0, "bottom_decile_mean": 0.0}

    p10 = float(np.percentile(arr, 10))
    p25 = float(np.percentile(arr, 25))
    bottom_count = max(1, int(np.ceil(arr.size * 0.10)))
    sorted_arr = np.sort(arr)
    bottom_decile_mean = float(sorted_arr[:bottom_count].mean())
    return {
        "p10": p10,
        "p25": p25,
        "bottom_decile_mean": bottom_decile_mean,
    }


def build_summary(
    *,
    episodes: int,
    foods: list[int],
    lengths: list[int],
    returns: list[float],
    reasons: list[str],
) -> dict[str, object]:
    """Build a structured evaluation summary for printing and export."""

    avg_foods, min_foods, max_foods, std_foods = safe_stats(foods)
    avg_len, min_len, max_len, std_len = safe_stats(lengths)
    avg_ret, min_ret, max_ret, std_ret = safe_stats(returns)

    reason_counts: dict[str, int] = {}
    for reason in reasons:
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    total_episodes = max(1, int(episodes))
    food_tail = _tail_stats(foods)
    return_tail = _tail_stats(returns)

    return {
        "episodes": int(episodes),
        "foods": {
            "avg": float(avg_foods),
            "min": float(min_foods),
            "max": float(max_foods),
            "std": float(std_foods),
            **food_tail,
        },
        "lengths": {
            "avg": float(avg_len),
            "min": float(min_len),
            "max": float(max_len),
            "std": float(std_len),
        },
        "returns": {
            "avg": float(avg_ret),
            "min": float(min_ret),
            "max": float(max_ret),
            "std": float(std_ret),
            **return_tail,
        },
        "reasons": dict(sorted(reason_counts.items())),
        "reasons_ratio": {
            reason: float(count) / float(total_episodes)
            for reason, count in sorted(reason_counts.items())
        },
    }


def print_summary(summary: dict[str, object]) -> None:
    """Render an evaluation summary using the existing terminal format."""

    foods = summary["foods"]
    lengths = summary["lengths"]
    returns = summary["returns"]
    reason_counts = summary["reasons"]

    print("\n==== Evaluation Summary ====")
    print(f"Episodes            : {int(summary['episodes'])}")
    print(
        f"Foods per episode   : avg={float(foods['avg']):.2f}, min={float(foods['min']):.0f}, "
        f"max={float(foods['max']):.0f}, std={float(foods['std']):.2f}"
    )
    print(
        f"Foods tail stats    : p10={float(foods['p10']):.2f}, p25={float(foods['p25']):.2f}, "
        f"bottom10% mean={float(foods['bottom_decile_mean']):.2f}"
    )
    print(
        f"Steps per episode   : avg={float(lengths['avg']):.1f}, min={float(lengths['min']):.0f}, "
        f"max={float(lengths['max']):.0f}, std={float(lengths['std']):.1f}"
    )
    print(
        f"Total return        : avg={float(returns['avg']):.3f}, min={float(returns['min']):.3f}, "
        f"max={float(returns['max']):.3f}, std={float(returns['std']):.3f}"
    )
    print(
        f"Return tail stats   : p10={float(returns['p10']):.3f}, p25={float(returns['p25']):.3f}, "
        f"bottom10% mean={float(returns['bottom_decile_mean']):.3f}"
    )
    print("End reasons         :")
    for reason, count in sorted(
        dict(reason_counts).items(),
        key=lambda item: (-item[1], item[0]),
    ):
        ratio = float(summary["reasons_ratio"].get(reason, 0.0)) * 100.0
        print(f"  - {reason}: {count} ({ratio:.1f}%)")


def save_summary_json(summary: dict[str, object], output_path: str) -> str:
    """Persist an evaluation summary as JSON for experiment comparison."""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(f"Evaluation summary saved to: {output_path}")
    return output_path


def summarize_and_print(
    *,
    episodes: int,
    foods: list[int],
    lengths: list[int],
    returns: list[float],
    reasons: list[str],
) -> dict[str, object]:
    """Print evaluation summary metrics and return the structured payload."""

    summary = build_summary(
        episodes=episodes,
        foods=foods,
        lengths=lengths,
        returns=returns,
        reasons=reasons,
    )
    print_summary(summary)
    return summary
