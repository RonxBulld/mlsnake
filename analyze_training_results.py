#!/usr/bin/env python3
"""Backward-compatible entrypoint for training-result analysis."""

from analyze_results_impl import (
    analyze_early_late_split,
    analyze_max_score_trend,
    analyze_trend,
    analyze_volatility,
    calculate_statistics,
    extract_metrics_from_subdirs,
    generate_report,
    generate_visualizations,
    main,
    read_tensorboard_events,
    save_statistics_json,
)

__all__ = [
    "read_tensorboard_events",
    "extract_metrics_from_subdirs",
    "calculate_statistics",
    "analyze_trend",
    "analyze_early_late_split",
    "analyze_max_score_trend",
    "analyze_volatility",
    "generate_visualizations",
    "generate_report",
    "save_statistics_json",
    "main",
]


if __name__ == "__main__":
    main()
