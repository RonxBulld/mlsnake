"""Modular analysis package for training-result processing."""

from .app import main
from .export import save_statistics_json
from .plots import generate_visualizations
from .reader import extract_metrics_from_subdirs, read_tensorboard_events
from .report import generate_report
from .stats import (
    analyze_early_late_split,
    analyze_max_score_trend,
    analyze_trend,
    analyze_volatility,
    calculate_statistics,
)

__all__ = [
    "main",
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
]
