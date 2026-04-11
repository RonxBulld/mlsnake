"""Focused tests for the GPU-style vector runner.

These tests run the runner on CPU because the control flow is the same there:
- tensor env stepping remains batched
- replay insertion happens via batched tensor writes
- episode-end reward finalization stays shared with the tensor env helpers
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from mlsnake.env.settings import RewardSettings
from mlsnake.env.tensor_reward_support import finalize_batched_rewards
from mlsnake.training.runners.gpu_vector import train_gpu_vector_env


class _DummyBuffer:
    """Collect transitions so the test can assert replay insertion happened."""

    def __init__(self) -> None:
        self.batches = []

    def add_batch(self, obs, actions, rewards, next_obs, dones, discounts) -> None:
        self.batches.append(
            {
                "obs": obs.clone(),
                "actions": actions.clone(),
                "rewards": rewards.clone(),
                "obs_next": next_obs.clone(),
                "terminals": dones.clone(),
                "discounts": discounts.clone(),
            }
        )


class _DummyLogger:
    """Capture scalar writes from episode-end logging."""

    def __init__(self) -> None:
        self.calls = []

    def add_scalar(self, tag, value, step) -> None:
        self.calls.append((tag, float(value), int(step)))


class _DummyAgent:
    """Small stub with the attributes used by the GPU runner."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.n_actions = 3
        self.n_step = 1
        self.gamma = 0.99
        self.buffer = _DummyBuffer()
        self.logger = _DummyLogger()
        self.global_step = 0
        self.episode = 0
        self.start_training = 10_000
        self.training_frequency = 4
        self._updates = 0
        self.config = SimpleNamespace(
            env=SimpleNamespace(
                width=6,
                height=6,
                env_seed=1,
                max_episode_steps=5,
                max_starvation_steps=20,
                frame_stack=1,
                time_limit_is_terminal=True,
            ),
            reward=RewardSettings(
                short_ep_min_len=3,
                short_ep_penalty=-0.25,
                short_ep_from_steps=0,
                starvation_extra_penalty=-0.5,
                starvation_extra_from_steps=0,
            ),
        )

    def _epsilon(self) -> float:
        return 0.0

    def _q_values_batch(self, obs_batch: torch.Tensor) -> torch.Tensor:
        q = torch.zeros((int(obs_batch.shape[0]), self.n_actions), dtype=torch.float32, device=obs_batch.device)
        q[:, 1] = 1.0
        return q

    def _learn_step(self) -> None:
        self._updates += 1


def test_finalize_batched_rewards_matches_reward_rules() -> None:
    """Short-episode and starvation penalties should apply by mask."""

    rewards = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
    episode_ends = torch.tensor([True, True, False])
    starvation = torch.tensor([False, True, False])
    ep_lengths = torch.tensor([2, 4, 10], dtype=torch.int64)
    ep_foods = torch.tensor([0, 0, 1], dtype=torch.int32)

    finalized = finalize_batched_rewards(
        reward_settings=RewardSettings(
            short_ep_min_len=3,
            short_ep_penalty=-0.25,
            short_ep_from_steps=0,
            starvation_extra_penalty=-0.5,
            starvation_extra_from_steps=0,
        ),
        rewards=rewards,
        episode_ends=episode_ends,
        starvation=starvation,
        ep_lengths=ep_lengths,
        ep_foods=ep_foods,
        global_step=100,
    )

    assert finalized["final_total"].tolist() == [0.75, 0.5, 1.0]
    assert finalized["episode_short_penalty"].tolist() == [-0.25, 0.0, 0.0]
    assert finalized["episode_starvation_penalty"].tolist() == [0.0, -0.5, 0.0]


def test_train_gpu_vector_env_runs_small_cpu_smoke() -> None:
    """The GPU runner should execute end-to-end on CPU-backed tensors too."""

    agent = _DummyAgent()

    train_gpu_vector_env(
        agent,
        env=None,
        total_env_steps=12,
        num_envs=4,
        progress_callback=None,
        progress_interval=100,
    )

    assert agent.global_step == 12
    assert agent.episode > 0
    assert sum(int(batch["obs"].shape[0]) for batch in agent.buffer.batches) > 0

    logged_tags = {tag for tag, _value, _step in agent.logger.calls}
    assert {"episode/foods", "episode/length", "episode/return"} <= logged_tags
