from __future__ import annotations

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from mlsnake.analysis.reader import find_latest_log_dir, read_tensorboard_events


def test_read_tensorboard_events_reads_all_scalar_points(tmp_path) -> None:
    log_dir = tmp_path / "tb"
    writer = SummaryWriter(log_dir=str(log_dir))
    for step in range(12050):
        writer.add_scalar("episode/foods", float(step), step)
    writer.flush()
    writer.close()

    metrics = read_tensorboard_events(str(log_dir))

    assert "episode/foods" in metrics
    values = metrics["episode/foods"]
    assert len(values) == 12050
    assert values[0] == (0, 0.0)
    assert values[-1] == (12049, 12049.0)

    ea = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    ea.Reload()
    assert len(ea.Scalars("episode/foods")) == 12050


def test_find_latest_log_dir_keeps_explicit_run_dir(tmp_path) -> None:
    run_dir = tmp_path / "run_a"
    run_dir.mkdir()
    writer = SummaryWriter(log_dir=str(run_dir))
    writer.add_scalar("episode/foods", 1.0, 1)
    writer.flush()
    writer.close()
    (run_dir / "run_config.yaml").write_text("algo: qrdqn\n", encoding="utf-8")

    nested = run_dir / "window_end_reasons_hit_wall"
    nested.mkdir()
    nested_writer = SummaryWriter(log_dir=str(nested))
    nested_writer.add_scalar("window/end_reasons", 1.0, 1)
    nested_writer.flush()
    nested_writer.close()

    resolved = find_latest_log_dir(str(run_dir))

    assert resolved == str(run_dir)
