from __future__ import annotations

import pytest
import torch

from mlsnake.training.episode_outcome import (
    OUTCOME_HIT_SELF,
    OUTCOME_HIT_WALL,
    OUTCOME_STARVATION,
    OUTCOME_UNKNOWN,
    outcome_code_from_reason,
    outcome_codes_from_reason_codes,
    summarize_episode_outcomes,
)


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("hit_wall", OUTCOME_HIT_WALL),
        ("hit_self", OUTCOME_HIT_SELF),
        ("starvation", OUTCOME_STARVATION),
        ("time_limit", OUTCOME_UNKNOWN),
        (None, OUTCOME_UNKNOWN),
    ],
)
def test_outcome_code_from_reason_maps_terminal_reasons(reason: str | None, expected: int) -> None:
    assert outcome_code_from_reason(reason) == expected


def test_outcome_codes_from_reason_codes_normalizes_tensor_env_codes() -> None:
    codes, valid = outcome_codes_from_reason_codes(torch.tensor([1, 2, 3, 4, 0], dtype=torch.int64))

    assert codes.tolist() == [1, 2, 3, 0, 0]
    assert valid.tolist() == [True, True, True, False, False]


def test_summarize_episode_outcomes_reports_label_and_bucket_rates() -> None:
    stats = summarize_episode_outcomes(
        outcome_codes=[1, 2, 3, 0],
        outcome_valid=[True, True, True, False],
    )

    assert stats["episode_outcome_labeled_rate"] == pytest.approx(0.75)
    assert stats["episode_outcome_hit_wall_rate"] == pytest.approx(0.25)
    assert stats["episode_outcome_hit_self_rate"] == pytest.approx(0.25)
    assert stats["episode_outcome_starvation_rate"] == pytest.approx(0.25)
