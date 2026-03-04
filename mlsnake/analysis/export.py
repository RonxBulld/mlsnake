"""Structured export helpers for analysis results."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

from .stats import analyze_trend, calculate_statistics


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

    output_path = os.path.join(output_dir, "training_stats.json")
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, ensure_ascii=False)
    print(f"统计数据已保存至: {output_path}")
    return output_path
