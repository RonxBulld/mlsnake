"""Training result analysis."""

from .app import main
from .compare import build_experiment_row, generate_experiment_comparison
from .export import save_statistics_json
from .plots import generate_visualizations
from .reader import extract_metrics_from_subdirs, find_latest_log_dir, read_tensorboard_events
from .report import generate_report
from .stats import (
    analyze_early_late_split,
    analyze_max_score_trend,
    analyze_trend,
    analyze_volatility,
    calculate_statistics,
    select_key_series,
)

__all__ = [
    "main",
    "build_experiment_row",
    "read_tensorboard_events",
    "extract_metrics_from_subdirs",
    "find_latest_log_dir",
    "generate_experiment_comparison",
    "calculate_statistics",
    "analyze_trend",
    "analyze_early_late_split",
    "analyze_max_score_trend",
    "analyze_volatility",
    "select_key_series",
    "generate_visualizations",
    "generate_report",
    "save_statistics_json",
]
