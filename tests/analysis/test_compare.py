from __future__ import annotations

import json

from mlsnake.analysis.compare import build_experiment_row, generate_experiment_comparison


def test_build_experiment_row_reads_training_and_eval_artifacts(tmp_path) -> None:
    exp_dir = tmp_path / "exp_a"
    exp_dir.mkdir()
    (exp_dir / "training_stats.json").write_text(
        json.dumps(
            {
                "episode/foods": {
                    "statistics": {"std": 1.25},
                    "trend": {"late_mean": 11.5},
                },
                "episode/return": {
                    "trend": {"late_mean": 13.75},
                },
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "eval_summary.json").write_text(
        json.dumps(
            {
                "episodes": 20,
                "foods": {"avg": 12.0, "std": 2.0},
                "returns": {"avg": 14.2},
                "reasons": {"starvation": 3, "hit_wall": 5},
            }
        ),
        encoding="utf-8",
    )

    row = build_experiment_row(str(exp_dir))

    assert row["experiment"] == "exp_a"
    assert row["train_late_foods"] == 11.5
    assert row["train_foods_std"] == 1.25
    assert row["train_late_return"] == 13.75
    assert row["eval_avg_foods"] == 12.0
    assert row["eval_std_foods"] == 2.0
    assert row["eval_avg_return"] == 14.2
    assert row["starvation_ratio"] == 15.0


def test_generate_experiment_comparison_sorts_best_candidate_first(tmp_path) -> None:
    exp_a = tmp_path / "exp_a"
    exp_b = tmp_path / "exp_b"
    exp_a.mkdir()
    exp_b.mkdir()

    (exp_a / "training_stats.json").write_text(
        json.dumps({"episode/foods": {"trend": {"late_mean": 8.0}, "statistics": {"std": 2.0}}}),
        encoding="utf-8",
    )
    (exp_b / "training_stats.json").write_text(
        json.dumps({"episode/foods": {"trend": {"late_mean": 9.0}, "statistics": {"std": 1.0}}}),
        encoding="utf-8",
    )
    (exp_a / "eval_summary.json").write_text(
        json.dumps({"episodes": 10, "foods": {"avg": 7.0, "std": 2.5}, "returns": {"avg": 9.0}}),
        encoding="utf-8",
    )
    (exp_b / "eval_summary.json").write_text(
        json.dumps({"episodes": 10, "foods": {"avg": 8.0, "std": 1.5}, "returns": {"avg": 10.0}}),
        encoding="utf-8",
    )

    output_path = tmp_path / "comparison.md"
    saved = generate_experiment_comparison(
        [str(exp_a), str(exp_b)],
        str(output_path),
    )

    assert saved == str(output_path)
    report = output_path.read_text(encoding="utf-8")
    assert "Best candidate: **exp_b**" in report
    assert "| exp_b | 8.00 | 1.50 | 10.000 | 9.00 | 1.00 | - |" in report


def test_build_experiment_row_uses_parent_name_for_analysis_dirs(tmp_path) -> None:
    exp_dir = tmp_path / "exp_parent" / "analysis"
    exp_dir.mkdir(parents=True)
    (exp_dir / "training_stats.json").write_text("{}", encoding="utf-8")
    (exp_dir / "eval_summary.json").write_text("{}", encoding="utf-8")

    row = build_experiment_row(str(exp_dir))

    assert row["experiment"] == "exp_parent"
