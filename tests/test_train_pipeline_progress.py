from mlsnake.train_pipeline_impl.progress import EpisodeWindowAggregator
from mlsnake.train_pipeline_impl.timefmt import format_duration


class _DummyLogger:
    def __init__(self) -> None:
        self.calls = []

    def add_scalars(self, tag, scalars, step):
        self.calls.append((tag, dict(scalars), step))


def test_format_duration_zero_and_hour_rollover():
    assert format_duration(None) == "00:00:00"
    assert format_duration(3661.0) == "01:01:01"


def test_episode_window_aggregator_flushes_and_resets():
    logger = _DummyLogger()
    agg = EpisodeWindowAggregator(interval=1, logger=logger)
    agg.on_episode_end(
        {
            "episode": 3,
            "foods_this_ep": 2,
            "ep_len": 10,
            "max_foods_ever": 5,
            "end_reason": "hit_wall",
            "elapsed_sec": 60.0,
            "eta_sec": 120.0,
        }
    )

    assert agg.count == 0
    assert agg.window_start_ep == 4
    assert agg.window_end_ep == 3
    assert logger.calls
    tag, scalars, step = logger.calls[0]
    assert tag == "window/end_reasons"
    assert scalars["hit_wall"] == 1
    assert step == 3
