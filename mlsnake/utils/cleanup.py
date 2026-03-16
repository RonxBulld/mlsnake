"""Data models and safety rules for repository cleanup.

English: Lightweight cleanup contracts used by tests and future CLI work.
中文：为清理工具提供轻量数据模型与保护规则，不在此模块执行删除。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time


# The current test contract only relies on category labels, not executors.
VALID_CATEGORIES = frozenset({"cache", "log", "model", "analysis", "other"})

# Source-like extensions are always protected from cleanup plans.
PROTECTED_SUFFIXES = frozenset({".py", ".yaml", ".yml", ".md", ".txt", ".toml"})

# Generated artifacts may still use a source-like suffix such as `.md`.
GENERATED_BASENAMES = frozenset(
    {
        "food_curve.png",
        "snake_rewards_final.png",
        "training_analysis_report.md",
        "training_metrics_plots.png",
        "training_stats.json",
    }
)


@dataclass(slots=True)
class FileInfo:
    """Describe a candidate file discovered by a cleanup scan."""

    path: Path | str
    size_bytes: int
    modified_time: float
    category: str

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if int(self.size_bytes) < 0:
            raise ValueError("size_bytes must be non-negative")
        self.size_bytes = int(self.size_bytes)
        self.modified_time = float(self.modified_time)
        if self.category not in VALID_CATEGORIES:
            raise ValueError(f"Invalid category: {self.category}")

    def age_days(self) -> float:
        """Return age in days using wall-clock time."""

        return (time.time() - float(self.modified_time)) / 86400.0


@dataclass(slots=True)
class CleanupConfig:
    """Retention and safety settings for cleanup planning."""

    keep_latest_training_runs: int = 3
    keep_latest_models: int = 2
    dry_run: bool = True
    require_confirmation: bool = True
    remove_all_cache: bool = True
    remove_analysis_artifacts: bool = True
    cache_patterns: list[str] = field(
        default_factory=lambda: [
            "__pycache__",
            "*.pyc",
            "*.pyo",
            ".pytest_cache",
        ]
    )
    log_patterns: list[str] = field(
        default_factory=lambda: [
            "logs/snake_dqn/Snake_DQN_*",
            "logs/search_cvar_alpha/**/*",
            "events.out.tfevents*",
        ]
    )
    model_patterns: list[str] = field(
        default_factory=lambda: [
            "models/snake_dqn/*.pth",
            "models/search_cvar_alpha*/**/*.pth",
        ]
    )
    analysis_patterns: list[str] = field(
        default_factory=lambda: [
            "training_analysis_report.md",
            "training_metrics_plots.png",
            "training_stats.json",
            "food_curve.png",
            "snake_rewards_final.png",
            "logs/snake_dqn/previews/*.gif",
        ]
    )

    def __post_init__(self) -> None:
        if int(self.keep_latest_training_runs) < 0:
            raise ValueError("keep_latest_training_runs must be non-negative")
        if int(self.keep_latest_models) < 0:
            raise ValueError("keep_latest_models must be non-negative")
        self.keep_latest_training_runs = int(self.keep_latest_training_runs)
        self.keep_latest_models = int(self.keep_latest_models)

    def all_patterns(self) -> list[str]:
        """Return all active cleanup glob patterns."""

        patterns: list[str] = []
        if self.remove_all_cache:
            patterns.extend(self.cache_patterns)
        patterns.extend(self.log_patterns)
        patterns.extend(self.model_patterns)
        if self.remove_analysis_artifacts:
            patterns.extend(self.analysis_patterns)
        return patterns

    def is_protected_file(self, path: Path | str) -> bool:
        """Return whether a path must never be auto-removed."""

        candidate = Path(path)
        parts = candidate.parts

        if candidate.name in GENERATED_BASENAMES:
            return False

        # The git database is always sacred.
        if parts and parts[0] == ".git":
            return True

        # Source tree under mlsnake/ is protected, except generated caches.
        if parts and parts[0] == "mlsnake":
            return "__pycache__" not in parts

        # Flat source/config/docs files stay protected repo-wide.
        return candidate.suffix.lower() in PROTECTED_SUFFIXES


@dataclass(slots=True)
class CleanupPlan:
    """Partition files into removal and retention sets."""

    to_remove: list[FileInfo]
    to_keep: list[FileInfo]
    total_size_freed: int
    summary_by_category: dict[str, int]

    def __post_init__(self) -> None:
        self.to_remove = list(self.to_remove)
        self.to_keep = list(self.to_keep)
        self.total_size_freed = int(self.total_size_freed)

        remove_paths = {item.path for item in self.to_remove}
        keep_paths = {item.path for item in self.to_keep}
        if remove_paths & keep_paths:
            raise ValueError("Files appear in both to_remove and to_keep")

        expected_size = sum(item.size_bytes for item in self.to_remove)
        if self.total_size_freed != expected_size:
            raise ValueError(
                "total_size_freed does not match the sum of files in to_remove"
            )


@dataclass(slots=True)
class CleanupResult:
    """Summarize a cleanup run or dry-run outcome."""

    files_removed: int
    bytes_freed: int
    errors: list[str]
    duration_seconds: float

    def __post_init__(self) -> None:
        if int(self.files_removed) < 0:
            raise ValueError("files_removed must be non-negative")
        if int(self.bytes_freed) < 0:
            raise ValueError("bytes_freed must be non-negative")
        if float(self.duration_seconds) < 0:
            raise ValueError("duration_seconds must be non-negative")

        self.files_removed = int(self.files_removed)
        self.bytes_freed = int(self.bytes_freed)
        self.errors = list(self.errors)
        self.duration_seconds = float(self.duration_seconds)

    def success_rate(self) -> float:
        """Return the successful-operation ratio in [0, 1]."""

        total_attempts = self.files_removed + len(self.errors)
        if total_attempts <= 0:
            return 1.0
        return float(self.files_removed) / float(total_attempts)

    def freed_mb(self) -> float:
        """Return reclaimed space in MiB rounded to one decimal place."""

        return round(float(self.bytes_freed) / float(1024 * 1024), 1)


__all__ = [
    "CleanupConfig",
    "CleanupPlan",
    "CleanupResult",
    "FileInfo",
]
