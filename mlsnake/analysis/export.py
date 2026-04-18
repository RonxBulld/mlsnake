"""Structured export helpers for analysis results."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

from .stats import analyze_trend, calculate_statistics, moving_average_reach_step


def save_statistics_json(metrics: Dict[str, List[Tuple[float, float]]], output_dir: str):
    """Save per-tag statistics/trends as JSON."""

    stats = {}
    for tag, values in metrics.items():
        if values:
            _, vals = zip(*values)
            vals_list = list(vals)
            stats[tag] = {
                "count": len(values),
                "statistics": calculate_statistics(vals_list),
                "trend": analyze_trend(vals_list) if len(values) > 200 else {},
            }

    episode_foods = metrics.get("episode/foods")
    if episode_foods:
        stats["episode/foods_ma100_step_reach_20"] = moving_average_reach_step(
            list(episode_foods),
            threshold=20.0,
            window_size=100,
        )

    output_path = os.path.join(output_dir, "training_stats.json")
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, ensure_ascii=False)
    print(f"统计数据已保存至: {output_path}")
    return output_path
