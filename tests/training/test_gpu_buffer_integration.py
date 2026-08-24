"""Integration checks for GPU replay buffer wiring."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mlsnake.agents.factory import build_agent
from mlsnake.config import parse_config
from mlsnake.replay import GPUReplayBuffer, PrioritizedReplayBuffer


class _DummyLogger:
    def __init__(self) -> None:
        self.calls: list[tuple[str, float, int]] = []

    def add_scalar(self, tag, value, step) -> None:
        self.calls.append((tag, float(value), int(step)))

    def add_scalars(self, tag, values, step) -> None:
        for key, value in dict(values).items():
            self.calls.append((f"{tag}/{key}", float(value), int(step)))


def _agent_config(*, algo: str, backend: str) -> dict[str, object]:
    """Build a small valid flat config for agent-side integration tests."""

    return {
        "project_name": "gpu-buffer-test",
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "seed": 7,
        "env_seed": 11,
        "frame_stack": 4,
        "buffer_size": 512,
        "batch_size": 32,
        "start_training": 64,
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
        "num_envs": 4,
        "algo": algo,
        "vector_backend": backend,
        "use_noisy": False,
        "use_amp": False,
    }


@pytest.mark.parametrize("algo", ["dqn", "qrdqn"])
def test_gpu_buffer_learn_step(algo: str) -> None:
    """Agents should learn from device-local replay batches without conversion errors."""

    config = parse_config(_agent_config(algo=algo, backend="gpu"))
    agent = build_agent(
        config,
        obs_shape=(16, 6, 6),
        n_actions=3,
        logger=None,
    )

    assert isinstance(agent.buffer, GPUReplayBuffer)
    batch_size = 96
    obs = torch.randint(0, 255, (batch_size, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    next_obs = torch.randint(0, 255, (batch_size, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    actions = torch.randint(0, 3, (batch_size,), dtype=torch.int64, device=agent.device)
    rewards = torch.randn((batch_size,), dtype=torch.float32, device=agent.device)
    dones = torch.zeros((batch_size,), dtype=torch.bool, device=agent.device)
    discounts = torch.full((batch_size,), 0.99, dtype=torch.float32, device=agent.device)
    agent.buffer.add_batch(obs, actions, rewards, next_obs, dones, discounts)

    agent.global_step = 128
    agent._learn_step()

    assert agent._updates == 1
    assert hasattr(agent, "_last_td_loss")


def test_agent_buffer_selection_respects_backend() -> None:
    """GPU backend should use the device-resident buffer without affecting CPU backends."""

    gpu_agent = build_agent(
        parse_config(_agent_config(algo="dqn", backend="gpu")),
        obs_shape=(16, 6, 6),
        n_actions=3,
        logger=None,
    )
    cpu_agent = build_agent(
        parse_config(_agent_config(algo="dqn", backend="async")),
        obs_shape=(16, 6, 6),
        n_actions=3,
        logger=None,
    )

    assert isinstance(gpu_agent.buffer, GPUReplayBuffer)
    assert isinstance(cpu_agent.buffer, PrioritizedReplayBuffer)


def test_gpu_loop_source_removes_numpy_bridge() -> None:
    """The GPU runner should no longer contain the old NumPy replay bridge."""

    path = Path(__file__).resolve().parents[2] / "mlsnake" / "training" / "runners" / "gpu_vector.py"
    source = path.read_text(encoding="utf-8")

    assert "_tensor_to_numpy_batch" not in source
    assert ".numpy()" not in source
    assert "for i in range(n_envs)" not in source
    assert "add_batch(" in source


def test_current_tau_uses_warmup_then_base_tau() -> None:
    """Soft-update tau should respect warmup before falling back to target_tau."""

    agent = build_agent(
        parse_config(
            {
                **_agent_config(algo="dqn", backend="gpu"),
                "target_tau": 0.0015,
                "target_tau_warmup_value": 0.01,
                "target_tau_warmup_steps": 200,
            }
        ),
        obs_shape=(16, 6, 6),
        n_actions=3,
        logger=None,
    )

    agent.global_step = 0
    assert agent._current_tau() == pytest.approx(0.01)

    agent.global_step = 199
    assert agent._current_tau() == pytest.approx(0.01)

    agent.global_step = 200
    assert agent._current_tau() == pytest.approx(0.0015)



def test_gpu_agent_passes_recency_bias_into_gpu_buffer() -> None:
    """GPU backend should no longer silently drop recency-bias config."""

    agent = build_agent(
        parse_config({**_agent_config(algo="dqn", backend="gpu"), "recency_bias": 0.25, "recency_power": 2.0}),
        obs_shape=(16, 6, 6),
        n_actions=3,
        logger=None,
    )

    assert isinstance(agent.buffer, GPUReplayBuffer)
    assert agent.buffer._recency_bias == pytest.approx(0.25)
    assert agent.buffer._recency_power == pytest.approx(2.0)


@pytest.mark.parametrize("algo", ["dqn", "qrdqn"])
def test_gpu_buffer_learn_step_logs_distillation_when_teacher_rows_exist(algo: str) -> None:
    config = parse_config(
        {
            **_agent_config(algo=algo, backend="gpu"),
            "use_safe_greedy_distill": True,
            "safe_greedy_distill_loss_weight": 0.05,
            "safe_greedy_distill_start_step": 0,
        }
    )
    logger = _DummyLogger()
    agent = build_agent(
        config,
        obs_shape=(16, 6, 6),
        n_actions=3,
        logger=logger,
    )

    assert isinstance(agent.buffer, GPUReplayBuffer)
    batch_size = 96
    obs = torch.randint(0, 255, (batch_size, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    next_obs = torch.randint(0, 255, (batch_size, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    actions = torch.randint(0, 3, (batch_size,), dtype=torch.int64, device=agent.device)
    rewards = torch.randn((batch_size,), dtype=torch.float32, device=agent.device)
    dones = torch.zeros((batch_size,), dtype=torch.bool, device=agent.device)
    discounts = torch.full((batch_size,), 0.99, dtype=torch.float32, device=agent.device)
    teacher_actions = torch.ones((batch_size,), dtype=torch.int64, device=agent.device)
    teacher_valid = torch.ones((batch_size,), dtype=torch.bool, device=agent.device)
    agent.buffer.add_batch(
        obs,
        actions,
        rewards,
        next_obs,
        dones,
        discounts,
        None,
        teacher_actions,
        teacher_valid,
    )

    agent.global_step = 128
    agent._learn_step()

    logged_tags = {tag for tag, _value, _step in logger.calls}
    assert "distill/loss" in logged_tags
    assert "distill/teacher_rate" in logged_tags
    assert "distill/active_samples" in logged_tags


def test_qrdqn_failure_mode_aux_logs_and_uses_outcome_labels() -> None:
    config = parse_config(
        {
            **_agent_config(algo="qrdqn", backend="gpu"),
            "use_failure_mode_aux_head": True,
            "failure_mode_aux_loss_weight": 0.05,
            "failure_mode_aux_start_step": 0,
        }
    )
    logger = _DummyLogger()
    agent = build_agent(
        config,
        obs_shape=(16, 6, 6),
        n_actions=3,
        logger=logger,
    )

    assert isinstance(agent.buffer, GPUReplayBuffer)
    batch_size = 96
    obs = torch.randint(0, 255, (batch_size, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    next_obs = torch.randint(0, 255, (batch_size, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    actions = torch.randint(0, 3, (batch_size,), dtype=torch.int64, device=agent.device)
    rewards = torch.randn((batch_size,), dtype=torch.float32, device=agent.device)
    dones = torch.zeros((batch_size,), dtype=torch.bool, device=agent.device)
    discounts = torch.full((batch_size,), 0.99, dtype=torch.float32, device=agent.device)
    outcome_codes = torch.tensor(
        ([1, 2, 3] * (batch_size // 3)) + [1] * (batch_size % 3),
        dtype=torch.int64,
        device=agent.device,
    )
    outcome_valid = torch.ones((batch_size,), dtype=torch.bool, device=agent.device)
    agent.buffer.add_batch(
        obs,
        actions,
        rewards,
        next_obs,
        dones,
        discounts,
        None,
        None,
        None,
        outcome_codes,
        outcome_valid,
    )

    agent.global_step = 128
    agent._learn_step()

    logged_tags = {tag for tag, _value, _step in logger.calls}
    assert "aux/failure_mode_loss" in logged_tags
    assert "aux/failure_mode_valid_rate" in logged_tags


def test_qrdqn_food_survival_aux_logs_when_labels_exist() -> None:
    config = parse_config(
        {
            **_agent_config(algo="qrdqn", backend="gpu"),
            "use_food_survival_aux_heads": True,
            "food_survival_aux_loss_weight": 0.02,
            "food_survival_aux_start_step": 0,
        }
    )
    logger = _DummyLogger()
    agent = build_agent(
        config,
        obs_shape=(16, 6, 6),
        n_actions=3,
        logger=logger,
    )

    batch_size = 96
    obs = torch.randint(0, 255, (batch_size, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    next_obs = torch.randint(0, 255, (batch_size, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    actions = torch.randint(0, 3, (batch_size,), dtype=torch.int64, device=agent.device)
    rewards = torch.randn((batch_size,), dtype=torch.float32, device=agent.device)
    dones = torch.zeros((batch_size,), dtype=torch.bool, device=agent.device)
    discounts = torch.full((batch_size,), 0.99, dtype=torch.float32, device=agent.device)
    indices = agent.buffer.add_batch(obs, actions, rewards, next_obs, dones, discounts)
    food_within_k = torch.arange(batch_size, device=agent.device) % 2 == 0
    survive_horizon = torch.arange(batch_size, device=agent.device) % 3 != 0
    agent.buffer.set_food_survival_aux_targets(
        indices,
        food_within_k=food_within_k,
        survive_horizon=survive_horizon,
        target_valid=True,
    )

    agent.global_step = 128
    agent._learn_step()

    logged_tags = {tag for tag, _value, _step in logger.calls}
    assert "aux/food_survival_loss" in logged_tags
    assert "aux/food_survival_valid_rate" in logged_tags


def test_gpu_learn_step_logs_stratified_sample_fraction_when_enabled() -> None:
    config = parse_config(
        {
            **_agent_config(algo="dqn", backend="gpu"),
            "use_episode_outcome_stratified_replay": True,
            "episode_outcome_replay_fraction": 0.5,
            "episode_outcome_hit_wall_share": 1.0,
            "episode_outcome_hit_self_share": 0.0,
            "episode_outcome_starvation_share": 0.0,
            "episode_outcome_min_bucket_size": 1,
        }
    )
    logger = _DummyLogger()
    agent = build_agent(
        config,
        obs_shape=(16, 6, 6),
        n_actions=3,
        logger=logger,
    )

    batch_size = 96
    obs = torch.randint(0, 255, (batch_size, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    next_obs = torch.randint(0, 255, (batch_size, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    actions = torch.randint(0, 3, (batch_size,), dtype=torch.int64, device=agent.device)
    rewards = torch.randn((batch_size,), dtype=torch.float32, device=agent.device)
    dones = torch.zeros((batch_size,), dtype=torch.bool, device=agent.device)
    discounts = torch.full((batch_size,), 0.99, dtype=torch.float32, device=agent.device)
    indices = agent.buffer.add_batch(obs, actions, rewards, next_obs, dones, discounts)
    agent.buffer.set_episode_outcomes(indices[:24], outcome_code=1, outcome_valid=True)

    agent.global_step = 128
    agent._learn_step()

    logged_tags = {tag for tag, _value, _step in logger.calls}
    assert "replay/stratified_sample_fraction" in logged_tags


def test_gpu_learn_step_logs_near_miss_sample_fraction_when_enabled() -> None:
    config = parse_config(
        {
            **_agent_config(algo="qrdqn", backend="gpu"),
            "use_near_miss_replay": True,
            "near_miss_replay_fraction": 0.25,
        }
    )
    logger = _DummyLogger()
    agent = build_agent(
        config,
        obs_shape=(16, 6, 6),
        n_actions=3,
        logger=logger,
    )

    batch_size = 128
    obs = torch.randint(0, 255, (batch_size, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    next_obs = torch.randint(0, 255, (batch_size, 16, 6, 6), dtype=torch.uint8, device=agent.device)
    actions = torch.randint(0, 3, (batch_size,), dtype=torch.int64, device=agent.device)
    rewards = torch.randn((batch_size,), dtype=torch.float32, device=agent.device)
    dones = torch.zeros((batch_size,), dtype=torch.bool, device=agent.device)
    discounts = torch.full((batch_size,), 0.99, dtype=torch.float32, device=agent.device)
    near_miss = torch.zeros((batch_size,), dtype=torch.bool, device=agent.device)
    near_miss[:48] = True
    agent.buffer.add_batch(
        obs,
        actions,
        rewards,
        next_obs,
        dones,
        discounts,
        None,
        None,
        None,
        near_miss,
    )

    agent.global_step = 128
    agent._learn_step()

    logged_tags = {tag for tag, _value, _step in logger.calls}
    assert "replay/near_miss_sample_fraction" in logged_tags


def test_coord_channel_flag_reaches_qrdqn_backbone() -> None:
    config = parse_config(
        {
            **_agent_config(algo="qrdqn", backend="gpu"),
            "use_coord_channels": True,
        }
    )

    agent = build_agent(
        config,
        obs_shape=(16, 6, 6),
        n_actions=3,
        logger=None,
    )

    assert bool(agent.online.use_coord_channels)
