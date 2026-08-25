from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mlsnake.agents.factory import build_agent
from mlsnake.agents.learning import _DqnLearningMixin
from mlsnake.config import parse_config


class _DummyFailureAuxAgent(_DqnLearningMixin):
    def __init__(self, *, enabled: bool, start_step: int, weight: float, global_step: int) -> None:
        self.agent_config = SimpleNamespace(
            use_failure_mode_aux_head=enabled,
            failure_mode_aux_start_step=start_step,
            failure_mode_aux_loss_weight=weight,
        )
        self.global_step = int(global_step)


def test_failure_mode_aux_terms_ignore_unlabeled_rows() -> None:
    agent = _DummyFailureAuxAgent(enabled=True, start_step=0, weight=0.05, global_step=10)

    scaled, raw, valid_rate, active = agent._failure_mode_aux_terms(
        logits=torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]),
        episode_outcome_codes=torch.tensor([1, 2, 3], dtype=torch.int64),
        episode_outcome_valid=torch.tensor([True, False, True], dtype=torch.bool),
    )

    assert float(scaled.item()) > 0.0
    assert raw is not None and raw > 0.0
    assert valid_rate == pytest.approx(2.0 / 3.0)
    assert active == 2


def test_failure_mode_aux_terms_ignore_out_of_range_code() -> None:
    agent = _DummyFailureAuxAgent(enabled=True, start_step=0, weight=0.05, global_step=10)

    scaled, raw, valid_rate, active = agent._failure_mode_aux_terms(
        logits=torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]),
        episode_outcome_codes=torch.tensor([4, 1, 3], dtype=torch.int64),
        episode_outcome_valid=torch.ones((3,), dtype=torch.bool),
    )

    # time_limit code=4 is out of the 3-class head's range; it must be dropped
    # without crashing cross_entropy while the valid codes still contribute.
    assert float(scaled.item()) > 0.0
    assert raw is not None and raw > 0.0
    assert valid_rate == pytest.approx(1.0)
    assert active == 3


def test_failure_mode_aux_terms_all_out_of_range_returns_zero() -> None:
    agent = _DummyFailureAuxAgent(enabled=True, start_step=0, weight=0.05, global_step=10)

    scaled, raw, valid_rate, active = agent._failure_mode_aux_terms(
        logits=torch.zeros((2, 3), dtype=torch.float32),
        episode_outcome_codes=torch.tensor([4, 4], dtype=torch.int64),
        episode_outcome_valid=torch.ones((2,), dtype=torch.bool),
    )

    assert float(scaled.item()) == pytest.approx(0.0)
    assert raw is not None and raw == pytest.approx(0.0)
    assert active == 2


def test_failure_mode_aux_terms_respect_start_step_gate() -> None:
    agent = _DummyFailureAuxAgent(enabled=True, start_step=100, weight=0.05, global_step=10)

    scaled, raw, valid_rate, active = agent._failure_mode_aux_terms(
        logits=torch.zeros((4, 3), dtype=torch.float32),
        episode_outcome_codes=torch.ones((4,), dtype=torch.int64),
        episode_outcome_valid=torch.ones((4,), dtype=torch.bool),
    )

    assert float(scaled.item()) == pytest.approx(0.0)
    assert raw is None
    assert valid_rate is None
    assert active is None


def test_qrdqn_failure_mode_head_outputs_three_logits() -> None:
    config = parse_config(
        {
            "project_name": "failure-head-shape",
            "device": "cpu",
            "seed": 1,
            "env_seed": 1,
            "frame_stack": 4,
            "buffer_size": 128,
            "batch_size": 8,
            "start_training": 16,
            "learning_rate": 0.001,
            "gamma": 0.99,
            "start_greedy": 1.0,
            "end_greedy": 0.1,
            "use_potential_shaping": True,
            "shape_anneal_duration_steps": 100,
            "food_speed_bonus_c": 0.0,
            "speed_anneal_duration_steps": 100,
            "PER_alpha": 0.6,
            "PER_beta0": 0.4,
            "target_update_type": "soft",
            "target_tau": 0.01,
            "filters": [8, 16, 32],
            "fc_hidden_sizes": [32, 16],
            "algo": "qrdqn",
            "vector_backend": "gpu",
            "use_amp": False,
            "use_failure_mode_aux_head": True,
        }
    )
    agent = build_agent(config, obs_shape=(16, 6, 6), n_actions=3, logger=None)

    obs = torch.randint(0, 255, (5, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    _dist, latent = agent.online.forward_with_latent(obs)
    logits = agent.failure_mode_head(latent)

    assert logits.shape == (5, 3)
