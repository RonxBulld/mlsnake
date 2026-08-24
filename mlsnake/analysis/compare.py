"""Helpers for comparing multiple experiment artifact directories."""

from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime
from typing import Any


def _read_json(path: str) -> dict[str, Any]:
    """Read JSON data or return an empty mapping for missing files."""

    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def _read_first_json(experiment_dir: str, *relative_paths: str) -> dict[str, Any]:
    """Read the first existing JSON artifact from a small fallback list."""

    for rel_path in relative_paths:
        data = _read_json(os.path.join(experiment_dir, rel_path))
        if data:
            return data
    return {}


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


def _iqm(values: list[float]) -> float | None:
    """Return the interquartile mean for a list of numeric values."""

    if not values:
        return None
    sorted_values = sorted(float(v) for v in values)
    if len(sorted_values) < 4:
        return float(sum(sorted_values) / len(sorted_values))
    trim = len(sorted_values) // 4
    core = sorted_values[trim : len(sorted_values) - trim]
    return float(sum(core) / len(core))


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    values = sorted(float(v) for v in values)
    mid = len(values) // 2
    if len(values) % 2 == 1:
        return float(values[mid])
    return float((values[mid - 1] + values[mid]) / 2.0)


def _numeric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isnan(numeric) or math.isinf(numeric):
            continue
        values.append(numeric)
    return values


def _seed_group_name(experiment: str) -> str:
    """Collapse trailing `_seedN` suffixes into one comparable group name."""

    name = str(experiment)
    name = re.sub(r"_\d{8}-\d{6}_seed\d+$", "", name, flags=re.IGNORECASE)
    name = re.sub(r"_seed\d+$", "", name, flags=re.IGNORECASE)
    return name


def build_experiment_row(experiment_dir: str) -> dict[str, Any]:
    """Collect the comparable metrics for one experiment artifact directory."""

    abs_dir = os.path.abspath(experiment_dir)
    exp_name = os.path.basename(abs_dir.rstrip(os.sep))
    if exp_name in {"analysis", "eval", "logs"}:
        exp_name = os.path.basename(os.path.dirname(abs_dir.rstrip(os.sep)))

    training_stats = _read_first_json(
        experiment_dir,
        "training_stats.json",
        os.path.join("analysis", "training_stats.json"),
    )
    eval_summary = _read_first_json(
        experiment_dir,
        "eval_summary.json",
        os.path.join("analysis", "eval_summary.json"),
    )
    eval_summary_safe = _read_first_json(
        experiment_dir,
        "eval_summary_safe.json",
        os.path.join("analysis", "eval_summary_safe.json"),
    )

    episodes = _nested(eval_summary, "episodes")
    reasons_ratio = eval_summary.get("reasons_ratio")
    starvation_ratio = _nested(eval_summary, "reasons_ratio", "starvation")
    if starvation_ratio is not None:
        starvation_ratio *= 100.0
    if starvation_ratio is None:
        starvation_count = _nested(eval_summary, "reasons", "starvation")
        if episodes and starvation_count is not None and episodes > 0:
            starvation_ratio = 100.0 * float(starvation_count) / float(episodes)

    hit_wall_ratio = _nested(eval_summary, "reasons_ratio", "hit_wall")
    if hit_wall_ratio is not None:
        hit_wall_ratio *= 100.0

    hit_self_ratio = _nested(eval_summary, "reasons_ratio", "hit_self")
    if hit_self_ratio is not None:
        hit_self_ratio *= 100.0

    eval_std_foods = _nested(eval_summary, "foods", "std")
    eval_bottom_decile = _nested(eval_summary, "foods", "bottom_decile_mean")
    eval_p10_foods = _nested(eval_summary, "foods", "p10")
    safe_eval_avg_foods = _nested(eval_summary_safe, "foods", "avg")
    safe_eval_std_foods = _nested(eval_summary_safe, "foods", "std")
    safe_eval_p10_foods = _nested(eval_summary_safe, "foods", "p10")
    safe_eval_bottom_decile = _nested(
        eval_summary_safe,
        "foods",
        "bottom_decile_mean",
    )
    safe_eval_avg_return = _nested(eval_summary_safe, "returns", "avg")

    safe_greedy_uplift_foods = None
    base_eval_avg_foods = _nested(eval_summary, "foods", "avg")
    if base_eval_avg_foods is not None and safe_eval_avg_foods is not None:
        safe_greedy_uplift_foods = float(safe_eval_avg_foods - base_eval_avg_foods)

    safe_greedy_uplift_return = None
    base_eval_avg_return = _nested(eval_summary, "returns", "avg")
    if base_eval_avg_return is not None and safe_eval_avg_return is not None:
        safe_greedy_uplift_return = float(safe_eval_avg_return - base_eval_avg_return)

    stability_pass = (
        starvation_ratio is not None
        and eval_std_foods is not None
        and eval_bottom_decile is not None
        and starvation_ratio <= 10.0
        and eval_std_foods <= 4.50
    )

    return {
        "experiment": exp_name,
        "seed_group": _seed_group_name(exp_name),
        "path": abs_dir,
        "train_late_foods": _nested(training_stats, "episode/foods", "trend", "late_mean"),
        "train_foods_std": _nested(training_stats, "episode/foods", "statistics", "std"),
        "train_late_return": _nested(training_stats, "episode/return", "trend", "late_mean"),
        "train_reach20_step": _nested(training_stats, "episode/foods_ma100_step_reach_20"),
        "eval_avg_foods": base_eval_avg_foods,
        "eval_std_foods": eval_std_foods,
        "eval_foods_p10": eval_p10_foods,
        "eval_foods_bottom_decile_mean": eval_bottom_decile,
        "eval_avg_return": base_eval_avg_return,
        "safe_eval_avg_foods": safe_eval_avg_foods,
        "safe_eval_std_foods": safe_eval_std_foods,
        "safe_eval_foods_p10": safe_eval_p10_foods,
        "safe_eval_foods_bottom_decile_mean": safe_eval_bottom_decile,
        "safe_eval_avg_return": safe_eval_avg_return,
        "safe_greedy_uplift_foods": safe_greedy_uplift_foods,
        "safe_greedy_uplift_return": safe_greedy_uplift_return,
        "starvation_ratio": starvation_ratio,
        "hit_wall_ratio": hit_wall_ratio,
        "hit_self_ratio": hit_self_ratio,
        "stability_pass": stability_pass,
        "reasons_ratio": reasons_ratio if isinstance(reasons_ratio, dict) else {},
    }


def build_seed_group_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate same-experiment rows across multiple seeds using robust summaries."""

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("seed_group") or row["experiment"]), []).append(row)

    summaries: list[dict[str, Any]] = []
    for group_name, group_rows in grouped.items():
        summary = {
            "seed_group": group_name,
            "num_runs": len(group_rows),
            "paths": [row["path"] for row in group_rows],
            "median_eval_avg_foods": _median(_numeric_values(group_rows, "eval_avg_foods")),
            "iqm_eval_avg_foods": _iqm(_numeric_values(group_rows, "eval_avg_foods")),
            "median_eval_foods_p10": _median(_numeric_values(group_rows, "eval_foods_p10")),
            "iqm_eval_foods_p10": _iqm(_numeric_values(group_rows, "eval_foods_p10")),
            "median_eval_bottom_decile": _median(
                _numeric_values(group_rows, "eval_foods_bottom_decile_mean")
            ),
            "iqm_eval_bottom_decile": _iqm(
                _numeric_values(group_rows, "eval_foods_bottom_decile_mean")
            ),
            "median_eval_std_foods": _median(_numeric_values(group_rows, "eval_std_foods")),
            "median_safe_uplift_foods": _median(
                _numeric_values(group_rows, "safe_greedy_uplift_foods")
            ),
            "median_starvation_ratio": _median(
                _numeric_values(group_rows, "starvation_ratio")
            ),
        }
        summaries.append(summary)

    summaries.sort(
        key=lambda row: (
            float(row["median_eval_avg_foods"] or float("-inf")),
            float(row["median_eval_bottom_decile"] or float("-inf")),
            -float(row["median_eval_std_foods"] or float("inf")),
        ),
        reverse=True,
    )
    return summaries


def _sort_key(row: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Rank experiments by stability gate first, then mean, then tail metrics."""

    stability_pass = 1.0 if bool(row["stability_pass"]) else 0.0
    eval_avg_foods = float(row["eval_avg_foods"] or float("-inf"))
    eval_std_foods = float(row["eval_std_foods"] or float("inf"))
    bottom_decile = float(row["eval_foods_bottom_decile_mean"] or float("-inf"))
    starvation_ratio = float(row["starvation_ratio"] or float("inf"))
    return (stability_pass, eval_avg_foods, bottom_decile, -starvation_ratio, -eval_std_foods)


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
        seed_groups = build_seed_group_rows(rows)
        lines.append(
            f"Best candidate: **{winner['experiment']}** "
            f"(eval_avg_foods={_format_metric(winner['eval_avg_foods'])})"
        )
        lines.append("")
        lines.append("Stability gate: `starvation_ratio <= 10%` and `eval_std_foods <= 4.50`.")
        lines.append("")
        lines.append(
            "| Experiment | Stable | Eval Avg Foods | Eval Std Foods | Eval Foods P10 | "
            "Eval Bottom10% | Safe Avg Foods | Foods Uplift | Eval Avg Return | "
            "Return Uplift | Train Late Foods | Reach20 Step | Train Foods Std | "
            "Starvation | Hit Wall | Hit Self |"
        )
        lines.append(
            "|------------|--------|----------------|----------------|----------------|"
            "----------------|----------------|--------------|-----------------|"
            "---------------|------------------|--------------|-----------------|"
            "------------|----------|----------|"
        )
        for row in rows:
            lines.append(
                f"| {row['experiment']} | "
                f"{'PASS' if row['stability_pass'] else 'FAIL'} | "
                f"{_format_metric(row['eval_avg_foods'])} | "
                f"{_format_metric(row['eval_std_foods'])} | "
                f"{_format_metric(row['eval_foods_p10'])} | "
                f"{_format_metric(row['eval_foods_bottom_decile_mean'])} | "
                f"{_format_metric(row['safe_eval_avg_foods'])} | "
                f"{_format_metric(row['safe_greedy_uplift_foods'])} | "
                f"{_format_metric(row['eval_avg_return'], digits=3)} | "
                f"{_format_metric(row['safe_greedy_uplift_return'], digits=3)} | "
                f"{_format_metric(row['train_late_foods'])} | "
                f"{_format_metric(row['train_reach20_step'], digits=0)} | "
                f"{_format_metric(row['train_foods_std'])} | "
                f"{_format_metric(row['starvation_ratio'], suffix='%') if row['starvation_ratio'] is not None else '-'} | "
                f"{_format_metric(row['hit_wall_ratio'], suffix='%') if row['hit_wall_ratio'] is not None else '-'} | "
                f"{_format_metric(row['hit_self_ratio'], suffix='%') if row['hit_self_ratio'] is not None else '-'} |"
            )
        lines.append("")
        lines.append("## Paths")
        lines.append("")
        for row in rows:
            lines.append(f"- `{row['experiment']}` -> `{row['path']}`")
        if any(int(group["num_runs"]) > 1 for group in seed_groups):
            lines.append("")
            lines.append("## Seed Groups")
            lines.append("")
            lines.append(
                "| Group | Runs | Median Avg Foods | IQM Avg Foods | Median P10 | IQM P10 | "
                "Median Bottom10% | IQM Bottom10% | Median Std Foods | Median Safe Uplift | "
                "Median Starvation |"
            )
            lines.append(
                "|-------|------|------------------|---------------|------------|---------|"
                "------------------|----------------|------------------|--------------------|"
                "-------------------|"
            )
            for group in seed_groups:
                lines.append(
                    f"| {group['seed_group']} | "
                    f"{int(group['num_runs'])} | "
                    f"{_format_metric(group['median_eval_avg_foods'])} | "
                    f"{_format_metric(group['iqm_eval_avg_foods'])} | "
                    f"{_format_metric(group['median_eval_foods_p10'])} | "
                    f"{_format_metric(group['iqm_eval_foods_p10'])} | "
                    f"{_format_metric(group['median_eval_bottom_decile'])} | "
                    f"{_format_metric(group['iqm_eval_bottom_decile'])} | "
                    f"{_format_metric(group['median_eval_std_foods'])} | "
                    f"{_format_metric(group['median_safe_uplift_foods'])} | "
                    f"{_format_metric(group['median_starvation_ratio'], suffix='%') if group['median_starvation_ratio'] is not None else '-'} |"
                )

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return output_path


__all__ = ["build_experiment_row", "build_seed_group_rows", "generate_experiment_comparison"]
