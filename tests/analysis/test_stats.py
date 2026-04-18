from mlsnake.analysis.report import _append_suggestions
from mlsnake.analysis.export import save_statistics_json
from mlsnake.analysis.stats import (
    analyze_early_late_split,
    analyze_trend,
    calculate_statistics,
    moving_average_reach_step,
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


def test_moving_average_reach_step_returns_first_step_crossing_threshold() -> None:
    series = [(float(i), 0.0) for i in range(99)]
    series.append((99.0, 40.0))

    step = moving_average_reach_step(series, threshold=0.4, window_size=100)

    assert step == 99.0


def test_save_statistics_json_exports_episode_foods_milestone(tmp_path) -> None:
    metrics = {"episode/foods": [(float(i), 25.0) for i in range(120)]}

    output_path = save_statistics_json(metrics, str(tmp_path))
    saved = __import__("json").loads((tmp_path / "training_stats.json").read_text(encoding="utf-8"))

    assert output_path.endswith("training_stats.json")
    assert saved["episode/foods_ma100_step_reach_20"] == 99.0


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


def test_append_suggestions_prefers_tau_for_soft_updates():
    lines: list[str] = []
    rewards = [float(i) for i in range(200)] + [200.0] * 200
    _append_suggestions(
        lines,
        rewards,
        {"target_update_type": "soft", "target_tau": 0.0025, "gamma": 0.97},
    )
    joined = "\n".join(lines)
    assert "target_tau=0.0025" in joined
    assert "gamma=0.97" in joined
    assert "sync_frequency" not in joined


def test_append_suggestions_prefers_sync_frequency_for_hard_updates():
    lines: list[str] = []
    rewards = [float(i) for i in range(200)] + [200.0] * 200
    _append_suggestions(lines, rewards, {"target_update_type": "hard", "sync_frequency": 750})
    joined = "\n".join(lines)
    assert "sync_frequency=750" in joined
    assert "target_tau" not in joined


def test_append_suggestions_uses_actual_stability_config_values():
    lines: list[str] = []
    rewards = [0.0] * 200 + [100.0] * 10 + [0.0] * 190
    _append_suggestions(
        lines,
        rewards,
        {
            "batch_size": 3072,
            "grad_clip_norm": 0.3,
            "buffer_size": 500000,
        },
    )
    joined = "\n".join(lines)
    assert "batch_size=3072" in joined
    assert "grad_clip_norm=0.3" in joined
    assert "buffer_size=500000" in joined
