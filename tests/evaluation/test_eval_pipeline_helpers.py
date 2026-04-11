import numpy as np
import pytest
import torch

from mlsnake.core import GameStateTuple, Point
from mlsnake.evaluation.policy import choose_action, qrdqn_values
from mlsnake.evaluation.stats import build_summary, safe_stats, save_summary_json


class _DummyActionSpace:
    def sample(self):
        return 2


class _DummyEnv:
    action_space = _DummyActionSpace()


class _DummyDqnModel(torch.nn.Module):
    def forward(self, x):
        batch = x.shape[0]
        return torch.tensor([[0.1, 0.2, 0.9]], dtype=torch.float32).repeat(batch, 1)


class _DummyUnsafeGreedyModel(torch.nn.Module):
    def forward(self, x):
        batch = x.shape[0]
        return torch.tensor([[0.1, 0.9, 0.8]], dtype=torch.float32).repeat(batch, 1)


class _SafeGreedyEnv:
    action_space = _DummyActionSpace()
    width = 5
    height = 5
    direction = "up"
    score = 0
    last_food_steps = 0
    max_starvation_steps = 200
    _current_step = 0
    state = GameStateTuple(
        snake_body=[Point(1, 1)],
        food=Point(3, 3),
        walls=tuple(),
    )


def test_qrdqn_values_cvar_alpha_one_equals_mean():
    dist = torch.tensor([[[1.0, 3.0], [2.0, 6.0]]], dtype=torch.float32)  # (1,2,2)
    out = qrdqn_values(dist, cvar_alpha=1.0)
    expected = dist.mean(dim=-1)
    assert torch.allclose(out, expected)


def test_safe_stats_returns_expected_tuple():
    mean, min_v, max_v, std = safe_stats([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert min_v == 1.0
    assert max_v == 3.0
    assert np.isclose(std, np.std([1.0, 2.0, 3.0], ddof=0))


def test_build_summary_counts_reasons_and_metrics():
    summary = build_summary(
        episodes=4,
        foods=[1, 3, 2, 4],
        lengths=[10, 12, 8, 16],
        returns=[1.0, 2.0, 1.5, 2.5],
        reasons=["hit_wall", "starvation", "hit_wall", "time_limit"],
    )

    assert summary["episodes"] == 4
    assert summary["foods"]["avg"] == 2.5
    assert summary["foods"]["p10"] == pytest.approx(1.3)
    assert summary["foods"]["p25"] == pytest.approx(1.75)
    assert summary["foods"]["bottom_decile_mean"] == 1.0
    assert summary["lengths"]["max"] == 16.0
    assert summary["returns"]["min"] == 1.0
    assert summary["returns"]["bottom_decile_mean"] == 1.0
    assert summary["reasons"]["hit_wall"] == 2
    assert summary["reasons"]["starvation"] == 1
    assert summary["reasons_ratio"]["hit_wall"] == 0.5
    assert summary["reasons_ratio"]["starvation"] == 0.25


def test_save_summary_json_persists_payload(tmp_path):
    summary = build_summary(
        episodes=2,
        foods=[2, 4],
        lengths=[20, 22],
        returns=[3.5, 4.5],
        reasons=["hit_self", "time_limit"],
    )
    output_path = tmp_path / "eval_summary.json"

    saved = save_summary_json(summary, str(output_path))

    assert saved == str(output_path)
    assert output_path.exists()
    text = output_path.read_text(encoding="utf-8")
    assert "\"episodes\": 2" in text
    assert "\"hit_self\": 1" in text


def test_choose_action_uses_epsilon_sampling_path():
    obs = np.zeros((4, 8, 8), dtype=np.uint8)
    act = choose_action(
        model=_DummyDqnModel(),
        obs=obs,
        algo="dqn",
        cvar_alpha=1.0,
        epsilon=1.0,
        env=_DummyEnv(),
        device=torch.device("cpu"),
    )
    assert act == 2


def test_choose_action_safe_greedy_avoids_one_step_wall_self_death():
    obs = np.zeros((4, 8, 8), dtype=np.uint8)

    act_without_guard = choose_action(
        model=_DummyUnsafeGreedyModel(),
        obs=obs,
        algo="dqn",
        cvar_alpha=1.0,
        epsilon=0.0,
        env=_SafeGreedyEnv(),
        device=torch.device("cpu"),
        safe_greedy=False,
    )
    act_with_guard = choose_action(
        model=_DummyUnsafeGreedyModel(),
        obs=obs,
        algo="dqn",
        cvar_alpha=1.0,
        epsilon=0.0,
        env=_SafeGreedyEnv(),
        device=torch.device("cpu"),
        safe_greedy=True,
    )

    assert act_without_guard == 1
    assert act_with_guard == 2
