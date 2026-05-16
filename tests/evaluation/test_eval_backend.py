from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from mlsnake.evaluation.pipeline import _build_eval_env
from mlsnake.evaluation.policy import choose_action


class _DummyTensorEnv:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.width = int(kwargs["width"])
        self.height = int(kwargs["height"])
        self.frame_stack = int(kwargs["frame_stack"])


class _DummyCpuEnv:
    def __init__(self, *_args, **_kwargs) -> None:
        self.width = 10
        self.height = 10
        self.frame_stack = 4


class _RiskAwareModel(torch.nn.Module):
    def forward(self, x):
        batch = x.shape[0]
        dist = torch.tensor(
            [[[0.0, 10.0], [4.0, 4.0], [1.0, 1.0]]],
            dtype=torch.float32,
        )
        return dist.repeat(batch, 1, 1)


class _SafeGreedyModel(torch.nn.Module):
    def forward(self, x):
        batch = x.shape[0]
        return torch.tensor([[0.1, 0.9, 0.8]], dtype=torch.float32).repeat(batch, 1)


class _PolicyEnv:
    class action_space:
        @staticmethod
        def sample() -> int:
            return 2

    def action_safety_info(self):
        return {
            "safe_mask": np.array([True, True, True], dtype=bool),
            "distance_delta": np.zeros((3,), dtype=np.float32),
            "hunger_ratio": 0.9,
        }


class _SafeGreedyEnv:
    class action_space:
        @staticmethod
        def sample() -> int:
            return 2

    def action_safety_info(self):
        return {
            "safe_mask": np.array([[False, False, True]], dtype=bool),
            "distance_delta": np.zeros((1, 3), dtype=np.float32),
            "hunger_ratio": np.array([0.0], dtype=np.float32),
        }


def _dummy_config() -> SimpleNamespace:
    return SimpleNamespace(
        env=SimpleNamespace(
            width=10,
            height=10,
            max_episode_steps=50,
            max_starvation_steps=20,
            frame_stack=4,
            env_seed=1,
        ),
        reward=SimpleNamespace(),
        vector=SimpleNamespace(vector_backend="gpu"),
        # Track 2: mirror typed-config surface so pipeline can read
        # config.agent.use_reachability_channel without defensive getattr.
        agent=SimpleNamespace(use_reachability_channel=False),
    )


def test_build_eval_env_auto_uses_tensor_backend_for_cuda_gpu_vector(monkeypatch) -> None:
    config = _dummy_config()

    monkeypatch.setattr("mlsnake.evaluation.pipeline.TensorSnakeEnv", _DummyTensorEnv)
    monkeypatch.setattr("mlsnake.evaluation.pipeline.SnakeEnv", _DummyCpuEnv)

    env, backend = _build_eval_env(
        config=config,
        device=torch.device("cuda"),
        render=False,
        eval_backend="auto",
    )

    assert backend == "gpu"
    assert isinstance(env, _DummyTensorEnv)
    assert env.kwargs["device"] == torch.device("cuda")


def test_choose_action_uses_state_conditional_cvar_alpha_from_action_safety_info() -> None:
    obs = np.zeros((4, 8, 8), dtype=np.uint8)
    agent_cfg = SimpleNamespace(
        use_state_conditional_cvar=True,
        state_cvar_alpha_open=1.0,
        state_cvar_alpha_closed=0.4,
        state_cvar_safe_action_threshold=1,
        state_cvar_hunger_trigger=0.75,
    )

    action = choose_action(
        model=_RiskAwareModel(),
        obs=obs,
        algo="qrdqn",
        cvar_alpha=1.0,
        epsilon=0.0,
        env=_PolicyEnv(),
        device=torch.device("cpu"),
        agent_cfg=agent_cfg,
    )

    assert action == 1


def test_choose_action_safe_greedy_uses_action_safety_info_when_available() -> None:
    obs = np.zeros((4, 8, 8), dtype=np.uint8)

    action = choose_action(
        model=_SafeGreedyModel(),
        obs=obs,
        algo="dqn",
        cvar_alpha=1.0,
        epsilon=0.0,
        env=_SafeGreedyEnv(),
        device=torch.device("cpu"),
        safe_greedy=True,
    )

    assert action == 2
