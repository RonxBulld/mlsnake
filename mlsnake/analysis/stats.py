"""Statistical helpers for training analysis."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def calculate_statistics(values: List[float]) -> Dict[str, float]:
    """Calculate basic descriptive statistics."""

    if not values:
        return {}

    arr = np.array(values)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
    }


def analyze_trend(values: List[float], window_size: int = 100) -> Dict[str, float]:
    """Compare early/late means and report relative improvement."""

    if len(values) < window_size * 2:
        return {}

    early_values = values[:window_size]
    late_values = values[-window_size:]
    early_mean = float(np.mean(early_values))
    late_mean = float(np.mean(late_values))
    return {
        "early_mean": early_mean,
        "late_mean": late_mean,
        "improvement": late_mean - early_mean,
        "improvement_pct": float((late_mean - early_mean) / (abs(early_mean) + 1e-8) * 100),
    }


def analyze_early_late_split(values: List[float], early_ratio: float = 0.2) -> Dict[str, float]:
    """Compare first ``early_ratio`` portion against the rest."""

    if len(values) < 10:
        return {}

    split_idx = int(len(values) * early_ratio)
    early_values = values[:split_idx]
    late_values = values[split_idx:]

    return {
        "early_count": len(early_values),
        "late_count": len(late_values),
        "early_mean": float(np.mean(early_values)),
        "late_mean": float(np.mean(late_values)),
        "early_std": float(np.std(early_values)),
        "late_std": float(np.std(late_values)),
        "early_max": float(np.max(early_values)),
        "late_max": float(np.max(late_values)),
        "improvement_mean": float(np.mean(late_values) - np.mean(early_values)),
        "improvement_max": float(np.max(late_values) - np.max(early_values)),
        "early_cv": float(np.std(early_values) / (abs(np.mean(early_values)) + 1e-8)),
        "late_cv": float(np.std(late_values) / (abs(np.mean(late_values)) + 1e-8)),
    }


def analyze_max_score_trend(values: List[float], window_size: int = 200) -> Dict[str, List[float]]:
    """Analyze rolling max score trend."""

    if len(values) < window_size:
        return {}

    rolling_max: List[float] = []
    rolling_max_episodes: List[float] = []
    step = max(1, window_size // 4)
    for i in range(window_size, len(values) + 1, step):
        window_values = values[:i]
        rolling_max.append(float(np.max(window_values)))
        rolling_max_episodes.append(i)
    return {"episodes": rolling_max_episodes, "max_scores": rolling_max}


def analyze_volatility(values: List[float], window_size: int = 100) -> Dict[str, List[float]]:
    """Analyze rolling std/mean/CV trends."""

    if len(values) < window_size:
        return {}

    rolling_std: List[float] = []
    rolling_mean: List[float] = []
    rolling_cv: List[float] = []
    episodes: List[float] = []
    step = max(1, window_size // 4)
    for i in range(window_size, len(values) + 1, step):
        window_values = values[i - window_size : i]
        std = float(np.std(window_values))
        mean = float(np.mean(window_values))
        cv = std / (abs(mean) + 1e-8)
        rolling_std.append(std)
        rolling_mean.append(mean)
        rolling_cv.append(cv)
        episodes.append(i)

    return {
        "episodes": episodes,
        "rolling_std": rolling_std,
        "rolling_mean": rolling_mean,
        "rolling_cv": rolling_cv,
    }


def moving_average_reach_step(
    series: List[Tuple[float, float]],
    *,
    threshold: float,
    window_size: int = 100,
) -> float | None:
    """Return the first recorded step whose rolling mean reaches ``threshold``."""

    if int(window_size) <= 0 or len(series) < int(window_size):
        return None

    values = [float(value) for _step, value in series]
    steps = [float(step) for step, _value in series]
    for end_idx in range(int(window_size), len(values) + 1):
        window = values[end_idx - int(window_size) : end_idx]
        if float(np.mean(window)) >= float(threshold):
            return float(steps[end_idx - 1])
    return None


def select_key_series(
    metrics: Dict[str, List[Tuple[float, float]]],
) -> Dict[str, List[Tuple[float, float]] | Dict[str, List[Tuple[float, float]]] | None]:
    """Select commonly used training series from all TensorBoard tags."""

    episode_rewards = None
    episode_steps = None
    episode_foods = None
    end_reason_series: Dict[str, List[Tuple[float, float]]] = {}

    for tag, values in metrics.items():
        tag_lower = tag.lower()
        if "reward" in tag_lower or "return" in tag_lower:
            episode_rewards = values
        elif "step" in tag_lower and "episode" in tag_lower:
            episode_steps = values
        elif (
            tag_lower.endswith("/foods")
            or tag_lower.endswith("episode/foods")
            or tag_lower == "episode/foods"
        ):
            episode_foods = values
        elif tag_lower.startswith("window/end_reasons/"):
            reason = tag.split("/", 2)[-1]
            end_reason_series[reason] = values

    return {
        "episode_rewards": episode_rewards,
        "episode_steps": episode_steps,
        "episode_foods": episode_foods,
        "end_reason_series": end_reason_series,
    }
