import numpy as np
import pytest
import torch

from mlsnake.replay import GPUReplayBuffer, PrioritizedReplayBuffer, Transition


def test_per_add_sample_update():
    obs_shape = (8, 10, 10)
    buf = PrioritizedReplayBuffer(capacity=1024, obs_shape=obs_shape, alpha=0.6, beta0=0.4)

    # Fill a few transitions
    for i in range(100):
        o = (np.random.rand(*obs_shape) * 255).astype(np.uint8)
        o2 = (np.random.rand(*obs_shape) * 255).astype(np.uint8)
        tr = Transition(
            obs=o,
            action=i % 3,
            reward=float(i),
            next_obs=o2,
            done=(i % 10 == 0),
            discount=0.99,
        )
        buf.add(tr)

    batch = buf.sample(32)
    assert batch['obs'].shape == (32,) + obs_shape
    assert batch['actions'].shape == (32,)
    assert batch['weights'].shape == (32,)
    assert batch['indices'].shape == (32,)
    assert batch['discounts'].shape == (32,)

    # Update priorities
    td_errors = np.random.rand(32).astype(np.float32)
    buf.update_priorities(batch['indices'], td_errors)


def test_per_handles_nan_inf_td():
    obs_shape = (4, 6, 6)
    buf = PrioritizedReplayBuffer(capacity=128, obs_shape=obs_shape, alpha=0.6, beta0=0.4)

    for i in range(64):
        o = (np.random.rand(*obs_shape) * 255).astype(np.uint8)
        tr = Transition(obs=o, action=i % 3, reward=float(i), next_obs=o, done=False, discount=0.99)
        buf.add(tr)

    batch = buf.sample(32)
    # craft td with NaN/Inf
    td = np.array([np.nan, np.inf] + [0.5] * 30, dtype=np.float32)
    buf.update_priorities(batch['indices'], td)

    batch2 = buf.sample(32)
    w = batch2['weights']
    assert np.all(np.isfinite(w))
    assert w.min() >= 0.0 and w.max() <= 1.0 + 1e-6


def test_cpu_per_beta_schedule_starts_at_beta0_and_advances_per_sample_call() -> None:
    obs_shape = (4, 6, 6)
    buf = PrioritizedReplayBuffer(capacity=64, obs_shape=obs_shape, alpha=0.6, beta0=0.4, beta_steps=4)

    for i in range(32):
        o = (np.random.rand(*obs_shape) * 255).astype(np.uint8)
        tr = Transition(obs=o, action=i % 3, reward=float(i), next_obs=o, done=False, discount=0.99)
        buf.add(tr)

    assert buf._beta() == pytest.approx(0.4)
    assert buf._beta() == pytest.approx(0.55)
    assert buf._beta() == pytest.approx(0.7)
    assert buf._beta() == pytest.approx(0.85)
    assert buf._beta() == pytest.approx(1.0)


@pytest.mark.parametrize('device', [torch.device('cpu')] + ([torch.device('cuda:0')] if torch.cuda.is_available() else []))
def test_gpu_per_beta_schedule_matches_cpu_sample_call_semantics(device: torch.device) -> None:
    buf = GPUReplayBuffer(capacity=32, obs_shape=(4, 4, 4), device=device, per_alpha=0.6, per_beta0=0.4, per_beta_steps=4)

    obs = torch.randint(0, 255, (16, 4, 4, 4), dtype=torch.uint8, device=device)
    buf.add_batch(
        obs,
        torch.zeros((16,), dtype=torch.int64, device=device),
        torch.zeros((16,), dtype=torch.float32, device=device),
        obs,
        torch.zeros((16,), dtype=torch.bool, device=device),
        torch.ones((16,), dtype=torch.float32, device=device),
    )

    assert buf._beta() == pytest.approx(0.4)
    assert buf._beta() == pytest.approx(0.55)
    assert buf._beta() == pytest.approx(0.7)
    assert buf._beta() == pytest.approx(0.85)
    assert buf._beta() == pytest.approx(1.0)
