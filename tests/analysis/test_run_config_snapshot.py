from __future__ import annotations

from mlsnake.analysis.app import main as analyze_main
from mlsnake.analysis.report import generate_report
from mlsnake.training.io_helpers import save_run_config_snapshot


class _DummyLogger:
    def __init__(self, log_dir: str) -> None:
        self.log_dir = log_dir


def test_save_run_config_snapshot_copies_yaml(tmp_path) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text("learning_rate: 0.123\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    saved = save_run_config_snapshot(str(cfg), _DummyLogger(str(run_dir)))

    assert saved == str(run_dir / "run_config.yaml")
    assert (run_dir / "run_config.yaml").read_text(encoding="utf-8") == "learning_rate: 0.123\n"


def test_analyze_main_prefers_run_config_snapshot(tmp_path, monkeypatch) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run_config.yaml").write_text("algo: qrdqn\nlearning_rate: 0.123\n", encoding="utf-8")

    captured = {}

    def fake_find_latest_log_dir(default_root: str) -> str:
        return str(run_dir)

    def fake_extract_metrics(_resolved_log: str):
        return {"episode/return": [(0, 1.0), (1, 2.0)], "episode/foods": [(0, 1.0), (1, 2.0)]}

    def fake_generate_visualizations(metrics, out_dir, cfg_path):
        captured["viz_cfg_path"] = cfg_path

    def fake_generate_report(metrics, out_dir, cfg_path):
        captured["report_cfg_path"] = cfg_path

    def fake_save_statistics_json(metrics, out_dir):
        captured["saved"] = True

    monkeypatch.setattr("mlsnake.analysis.app.find_latest_log_dir", fake_find_latest_log_dir)
    monkeypatch.setattr("mlsnake.analysis.app.extract_metrics_from_subdirs", fake_extract_metrics)
    monkeypatch.setattr("mlsnake.analysis.app.generate_visualizations", fake_generate_visualizations)
    monkeypatch.setattr("mlsnake.analysis.app.generate_report", fake_generate_report)
    monkeypatch.setattr("mlsnake.analysis.app.save_statistics_json", fake_save_statistics_json)

    analyze_main(log_dir=str(tmp_path), output_dir=str(tmp_path), config_path=None)

    assert captured["viz_cfg_path"] == str(run_dir / "run_config.yaml")
    assert captured["report_cfg_path"] == str(run_dir / "run_config.yaml")
    assert captured["saved"] is True


def test_generate_report_uses_loaded_config_for_suggestions(tmp_path) -> None:
    cfg = tmp_path / "run_config.yaml"
    cfg.write_text(
        "\n".join(
            [
                "seed: 1",
                "env_seed: 1",
                "frame_stack: 4",
                "buffer_size: 256",
                "batch_size: 32",
                "start_training: 64",
                "learning_rate: 0.001",
                "gamma: 0.99",
                "start_greedy: 1.0",
                "end_greedy: 0.05",
                "use_potential_shaping: true",
                "shape_anneal_duration_steps: 100",
                "food_speed_bonus_c: 0.0",
                "speed_anneal_duration_steps: 100",
                "PER_alpha: 0.6",
                "PER_beta0: 0.4",
                "target_update_type: \"soft\"",
                "target_tau: 0.002",
                "filters: [8, 16, 32]",
            ]
        ),
        encoding="utf-8",
    )
    metrics = {
        "episode/return": [(i, float(i)) for i in range(200)] + [(200 + i, 0.0) for i in range(200)],
        "episode/foods": [(i, float(i % 3)) for i in range(400)],
    }

    report_path = generate_report(metrics, str(tmp_path), str(cfg))
    report_text = (tmp_path / "training_analysis_report.md").read_text(encoding="utf-8")

    assert report_path.endswith("training_analysis_report.md")
    assert "target_tau" in report_text
    assert "sync_frequency" not in report_text
