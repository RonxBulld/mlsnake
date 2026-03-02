import numpy as np
import torch

from mlsnake.eval_pipeline_impl.policy import choose_action, qrdqn_values
from mlsnake.eval_pipeline_impl.stats import safe_stats


class _DummyActionSpace:
    def sample(self):
        return 2


class _DummyEnv:
    action_space = _DummyActionSpace()


class _DummyDqnModel(torch.nn.Module):
    def forward(self, x):
        batch = x.shape[0]
        return torch.tensor([[0.1, 0.2, 0.9]], dtype=torch.float32).repeat(batch, 1)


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
