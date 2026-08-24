from __future__ import annotations

import json

from mlsnake.analysis.compare import (
    build_experiment_row,
    build_seed_group_rows,
    generate_experiment_comparison,
)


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
                "episode/foods_ma100_step_reach_20": 12345,
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "eval_summary.json").write_text(
        json.dumps(
            {
                "episodes": 20,
                "foods": {
                    "avg": 12.0,
                    "std": 2.0,
                    "p10": 7.0,
                    "bottom_decile_mean": 6.5,
                },
                "returns": {"avg": 14.2},
                "reasons": {"starvation": 3, "hit_wall": 5},
                "reasons_ratio": {"starvation": 0.15, "hit_wall": 0.25},
            }
        ),
        encoding="utf-8",
    )

    row = build_experiment_row(str(exp_dir))

    assert row["experiment"] == "exp_a"
    assert row["train_late_foods"] == 11.5
    assert row["train_foods_std"] == 1.25
    assert row["train_late_return"] == 13.75
    assert row["train_reach20_step"] == 12345
    assert row["eval_avg_foods"] == 12.0
    assert row["eval_std_foods"] == 2.0
    assert row["eval_foods_p10"] == 7.0
    assert row["eval_foods_bottom_decile_mean"] == 6.5
    assert row["eval_avg_return"] == 14.2
    assert row["safe_eval_avg_foods"] is None
    assert row["safe_greedy_uplift_foods"] is None
    assert row["starvation_ratio"] == 15.0
    assert row["hit_wall_ratio"] == 25.0
    assert row["stability_pass"] is False


def test_build_experiment_row_reads_optional_safe_eval_summary(tmp_path) -> None:
    exp_dir = tmp_path / "exp_safe"
    exp_dir.mkdir()
    (exp_dir / "training_stats.json").write_text("{}", encoding="utf-8")
    (exp_dir / "eval_summary.json").write_text(
        json.dumps(
            {
                "episodes": 20,
                "foods": {"avg": 10.0, "std": 2.0, "p10": 5.0, "bottom_decile_mean": 4.0},
                "returns": {"avg": 12.5},
                "reasons_ratio": {"starvation": 0.0, "hit_wall": 0.3, "hit_self": 0.7},
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "eval_summary_safe.json").write_text(
        json.dumps(
            {
                "episodes": 20,
                "foods": {"avg": 15.5, "std": 1.5, "p10": 10.0, "bottom_decile_mean": 9.0},
                "returns": {"avg": 18.0},
            }
        ),
        encoding="utf-8",
    )

    row = build_experiment_row(str(exp_dir))

    assert row["safe_eval_avg_foods"] == 15.5
    assert row["safe_eval_std_foods"] == 1.5
    assert row["safe_eval_foods_p10"] == 10.0
    assert row["safe_eval_foods_bottom_decile_mean"] == 9.0
    assert row["safe_eval_avg_return"] == 18.0
    assert row["safe_greedy_uplift_foods"] == 5.5
    assert row["safe_greedy_uplift_return"] == 5.5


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
        json.dumps(
            {
                "episodes": 10,
                "foods": {"avg": 7.0, "std": 2.5, "p10": 4.0, "bottom_decile_mean": 4.0},
                "returns": {"avg": 9.0},
                "reasons_ratio": {"starvation": 0.0, "hit_wall": 0.1, "hit_self": 0.9},
            }
        ),
        encoding="utf-8",
    )
    (exp_b / "eval_summary.json").write_text(
        json.dumps(
            {
                "episodes": 10,
                "foods": {"avg": 8.0, "std": 1.5, "p10": 6.0, "bottom_decile_mean": 6.0},
                "returns": {"avg": 10.0},
                "reasons_ratio": {"starvation": 0.0, "hit_wall": 0.1, "hit_self": 0.9},
            }
        ),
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
    assert "Stability gate" in report
    assert "| exp_b | PASS | 8.00 | 1.50 | 6.00 | 6.00 | - | - | 10.000 | - | 9.00 | - | 1.00 | 0.00% | 10.00% | 90.00% |" in report


def test_build_experiment_row_uses_parent_name_for_analysis_dirs(tmp_path) -> None:
    exp_dir = tmp_path / "exp_parent" / "analysis"
    exp_dir.mkdir(parents=True)
    (exp_dir / "training_stats.json").write_text("{}", encoding="utf-8")
    (exp_dir / "eval_summary.json").write_text("{}", encoding="utf-8")

    row = build_experiment_row(str(exp_dir))

    assert row["experiment"] == "exp_parent"


def test_build_experiment_row_falls_back_to_nested_analysis_artifacts(tmp_path) -> None:
    exp_dir = tmp_path / "exp_nested"
    analysis_dir = exp_dir / "analysis"
    analysis_dir.mkdir(parents=True)
    (analysis_dir / "training_stats.json").write_text(
        json.dumps(
            {
                "episode/foods": {
                    "trend": {"late_mean": 12.5},
                    "statistics": {"std": 2.25},
                }
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "eval_summary.json").write_text(
        json.dumps(
            {
                "episodes": 20,
                "foods": {"avg": 11.0, "std": 2.0, "p10": 6.0, "bottom_decile_mean": 5.5},
                "returns": {"avg": 13.0},
                "reasons_ratio": {"starvation": 0.05, "hit_wall": 0.10, "hit_self": 0.85},
            }
        ),
        encoding="utf-8",
    )

    row = build_experiment_row(str(exp_dir))

    assert row["train_late_foods"] == 12.5
    assert row["train_foods_std"] == 2.25


def test_generate_experiment_comparison_prefers_stable_candidate_over_higher_mean(tmp_path) -> None:
    stable = tmp_path / "stable"
    risky = tmp_path / "risky"
    stable.mkdir()
    risky.mkdir()

    (stable / "training_stats.json").write_text(
        json.dumps({"episode/foods": {"trend": {"late_mean": 11.0}, "statistics": {"std": 2.0}}}),
        encoding="utf-8",
    )
    (risky / "training_stats.json").write_text(
        json.dumps({"episode/foods": {"trend": {"late_mean": 12.0}, "statistics": {"std": 2.5}}}),
        encoding="utf-8",
    )
    (stable / "eval_summary.json").write_text(
        json.dumps(
            {
                "episodes": 100,
                "foods": {"avg": 22.0, "std": 4.0, "p10": 16.0, "bottom_decile_mean": 15.5},
                "returns": {"avg": 30.0},
                "reasons_ratio": {"starvation": 0.05, "hit_wall": 0.02, "hit_self": 0.93},
            }
        ),
        encoding="utf-8",
    )
    (risky / "eval_summary.json").write_text(
        json.dumps(
            {
                "episodes": 100,
                "foods": {"avg": 24.0, "std": 4.1, "p10": 11.0, "bottom_decile_mean": 10.0},
                "returns": {"avg": 33.0},
                "reasons_ratio": {"starvation": 0.25, "hit_wall": 0.01, "hit_self": 0.74},
            }
        ),
        encoding="utf-8",
    )

    output_path = tmp_path / "comparison.md"
    generate_experiment_comparison([str(risky), str(stable)], str(output_path))
    report = output_path.read_text(encoding="utf-8")

    assert "Best candidate: **stable**" in report
    assert "| risky | FAIL | 24.00 | 4.10 | 11.00 | 10.00 | - | - | 33.000 | - | 12.00 | - | 2.50 | 25.00% | 1.00% | 74.00% |" in report


def test_build_seed_group_rows_aggregates_seed_suffixes() -> None:
    rows = [
        {
            "experiment": "stage14_a0_seed1",
            "seed_group": "stage14_a0",
            "path": "/tmp/a0_seed1",
            "eval_avg_foods": 20.0,
            "eval_foods_p10": 15.0,
            "eval_foods_bottom_decile_mean": 14.0,
            "eval_std_foods": 4.0,
            "safe_greedy_uplift_foods": 1.0,
            "starvation_ratio": 5.0,
        },
        {
            "experiment": "stage14_a0_seed2",
            "seed_group": "stage14_a0",
            "path": "/tmp/a0_seed2",
            "eval_avg_foods": 24.0,
            "eval_foods_p10": 18.0,
            "eval_foods_bottom_decile_mean": 17.0,
            "eval_std_foods": 3.0,
            "safe_greedy_uplift_foods": 0.5,
            "starvation_ratio": 0.0,
        },
    ]

    grouped = build_seed_group_rows(rows)

    assert len(grouped) == 1
    assert grouped[0]["seed_group"] == "stage14_a0"
    assert grouped[0]["num_runs"] == 2
    assert grouped[0]["median_eval_avg_foods"] == 22.0
    assert grouped[0]["iqm_eval_avg_foods"] == 22.0
    assert grouped[0]["median_eval_foods_p10"] == 16.5


def test_seed_group_name_collapses_timestamped_run_names(tmp_path) -> None:
    exp_dir = tmp_path / "Stage14_M0_A1_Mainline_Seed2_20260418-210353_seed2"
    exp_dir.mkdir()
    (exp_dir / "training_stats.json").write_text("{}", encoding="utf-8")
    (exp_dir / "eval_summary.json").write_text("{}", encoding="utf-8")

    row = build_experiment_row(str(exp_dir))

    assert row["seed_group"] == "Stage14_M0_A1_Mainline"


def test_generate_experiment_comparison_adds_seed_group_section(tmp_path) -> None:
    for seed, avg in ((1, 20.0), (2, 24.0)):
        exp_dir = tmp_path / f"stage14_a0_seed{seed}"
        exp_dir.mkdir()
        (exp_dir / "training_stats.json").write_text("{}", encoding="utf-8")
        (exp_dir / "eval_summary.json").write_text(
            json.dumps(
                {
                    "episodes": 20,
                    "foods": {
                        "avg": avg,
                        "std": 4.0,
                        "p10": avg - 5.0,
                        "bottom_decile_mean": avg - 6.0,
                    },
                    "returns": {"avg": avg + 5.0},
                    "reasons_ratio": {"starvation": 0.05, "hit_wall": 0.05, "hit_self": 0.90},
                }
            ),
            encoding="utf-8",
        )

    output_path = tmp_path / "comparison.md"
    generate_experiment_comparison(
        [
            str(tmp_path / "stage14_a0_seed1"),
            str(tmp_path / "stage14_a0_seed2"),
        ],
        str(output_path),
    )
    report = output_path.read_text(encoding="utf-8")

    assert "## Seed Groups" in report
    assert "| stage14_a0 | 2 | 22.00 | 22.00 | 17.00 | 17.00 | 16.00 | 16.00 | 4.00 | - | 5.00% |" in report
