from __future__ import annotations

from mlsnake.training.episode_aux import food_survival_aux_labels


def test_food_survival_aux_labels_marks_near_future_food_events() -> None:
    food_targets, survival_targets = food_survival_aux_labels(
        [False, False, True, False, False],
        food_horizon=3,
        survival_horizon=2,
    )

    assert food_targets == [True, True, True, False, False]
    assert survival_targets == [True, True, True, False, False]


def test_food_survival_aux_labels_handles_empty_episode_trace() -> None:
    food_targets, survival_targets = food_survival_aux_labels(
        [],
        food_horizon=5,
        survival_horizon=5,
    )

    assert food_targets == []
    assert survival_targets == []
