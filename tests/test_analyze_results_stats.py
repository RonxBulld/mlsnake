from analyze_results_impl.stats import (
    analyze_early_late_split,
    analyze_trend,
    calculate_statistics,
    select_key_series,
)


def test_calculate_statistics_basic():
    stats = calculate_statistics([1, 2, 3, 4])
    assert stats["mean"] == 2.5
    assert stats["min"] == 1.0
    assert stats["max"] == 4.0
    assert stats["median"] == 2.5


def test_analyze_trend_reports_positive_improvement():
    values = [0.0] * 100 + [2.0] * 100
    trend = analyze_trend(values, window_size=100)
    assert trend["early_mean"] == 0.0
    assert trend["late_mean"] == 2.0
    assert trend["improvement"] == 2.0


def test_select_key_series_detects_rewards_steps_foods_reasons():
    metrics = {
        "episode/return": [(1, 1.0)],
        "episode/steps": [(1, 10.0)],
        "episode/foods": [(1, 3.0)],
        "window/end_reasons/hit_self": [(1, 5.0)],
        "other/tag": [(1, 7.0)],
    }
    selected = select_key_series(metrics)
    assert selected["episode_rewards"] == metrics["episode/return"]
    assert selected["episode_steps"] == metrics["episode/steps"]
    assert selected["episode_foods"] == metrics["episode/foods"]
    end_reasons = selected["end_reason_series"]
    assert isinstance(end_reasons, dict)
    assert end_reasons["hit_self"] == metrics["window/end_reasons/hit_self"]


def test_early_late_split_counts():
    result = analyze_early_late_split(list(range(10)), early_ratio=0.2)
    assert result["early_count"] == 2
    assert result["late_count"] == 8
