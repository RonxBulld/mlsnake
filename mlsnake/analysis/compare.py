"""Helpers for comparing multiple experiment artifact directories."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from typing import Any


def _read_json(path: str) -> dict[str, Any]:
    """Read JSON data or return an empty mapping for missing files."""

    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def _nested(mapping: dict[str, Any], *keys: str) -> float | None:
    """Traverse nested dictionaries and coerce the leaf into a float."""

    current: Any = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    try:
        value = float(current)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _format_metric(value: float | None, *, digits: int = 2, suffix: str = "") -> str:
    """Format optional numeric values for compact Markdown tables."""

    if value is None:
        return "-"
    return f"{value:.{digits}f}{suffix}"


def build_experiment_row(experiment_dir: str) -> dict[str, Any]:
    """Collect the comparable metrics for one experiment artifact directory."""

    abs_dir = os.path.abspath(experiment_dir)
    exp_name = os.path.basename(abs_dir.rstrip(os.sep))
    if exp_name in {"analysis", "eval", "logs"}:
        exp_name = os.path.basename(os.path.dirname(abs_dir.rstrip(os.sep)))

    training_stats = _read_json(os.path.join(experiment_dir, "training_stats.json"))
    eval_summary = _read_json(os.path.join(experiment_dir, "eval_summary.json"))

    episodes = _nested(eval_summary, "episodes")
    starvation_count = _nested(eval_summary, "reasons", "starvation")
    starvation_ratio = None
    if episodes and starvation_count is not None and episodes > 0:
        starvation_ratio = 100.0 * float(starvation_count) / float(episodes)

    return {
        "experiment": exp_name,
        "path": abs_dir,
        "train_late_foods": _nested(training_stats, "episode/foods", "trend", "late_mean"),
        "train_foods_std": _nested(training_stats, "episode/foods", "statistics", "std"),
        "train_late_return": _nested(training_stats, "episode/return", "trend", "late_mean"),
        "eval_avg_foods": _nested(eval_summary, "foods", "avg"),
        "eval_std_foods": _nested(eval_summary, "foods", "std"),
        "eval_avg_return": _nested(eval_summary, "returns", "avg"),
        "starvation_ratio": starvation_ratio,
    }


def _sort_key(row: dict[str, Any]) -> tuple[float, float, float]:
    """Rank experiments by eval foods first, then stability, then train foods."""

    eval_avg_foods = float(row["eval_avg_foods"] or float("-inf"))
    eval_std_foods = float(row["eval_std_foods"] or float("inf"))
    train_late_foods = float(row["train_late_foods"] or float("-inf"))
    return (eval_avg_foods, -eval_std_foods, train_late_foods)


def generate_experiment_comparison(
    experiment_dirs: list[str],
    output_path: str,
) -> str:
    """Generate a compact Markdown comparison report for multiple experiments."""

    rows = [build_experiment_row(path) for path in experiment_dirs]
    rows.sort(key=_sort_key, reverse=True)

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    lines = [
        "# Experiment Comparison",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    if not rows:
        lines.append("No experiment directories were provided.")
    else:
        winner = rows[0]
        lines.append(
            f"Best candidate: **{winner['experiment']}** "
            f"(eval_avg_foods={_format_metric(winner['eval_avg_foods'])})"
        )
        lines.append("")
        lines.append(
            "| Experiment | Eval Avg Foods | Eval Std Foods | Eval Avg Return | "
            "Train Late Foods | Train Foods Std | Starvation |"
        )
        lines.append(
            "|------------|----------------|----------------|-----------------|"
            "------------------|-----------------|------------|"
        )
        for row in rows:
            lines.append(
                f"| {row['experiment']} | "
                f"{_format_metric(row['eval_avg_foods'])} | "
                f"{_format_metric(row['eval_std_foods'])} | "
                f"{_format_metric(row['eval_avg_return'], digits=3)} | "
                f"{_format_metric(row['train_late_foods'])} | "
                f"{_format_metric(row['train_foods_std'])} | "
                f"{_format_metric(row['starvation_ratio'], suffix='%') if row['starvation_ratio'] is not None else '-'} |"
            )
        lines.append("")
        lines.append("## Paths")
        lines.append("")
        for row in rows:
            lines.append(f"- `{row['experiment']}` -> `{row['path']}`")

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return output_path


__all__ = ["build_experiment_row", "generate_experiment_comparison"]
