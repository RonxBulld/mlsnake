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


def test_cpu_per_priority_scale_persists_through_priority_updates() -> None:
    obs_shape = (4, 6, 6)
    buf = PrioritizedReplayBuffer(capacity=128, obs_shape=obs_shape, alpha=0.6, beta0=0.4)

    obs = (np.random.rand(*obs_shape) * 255).astype(np.uint8)
    tr = Transition(
        obs=obs,
        action=1,
        reward=0.0,
        next_obs=obs,
        done=False,
        discount=0.99,
        priority_scale=1.5,
    )
    idx = buf.add(tr)

    buf.update_priorities(np.asarray([idx], dtype=np.int64), np.asarray([1.0], dtype=np.float32))

    assert buf.priority_scales[idx] == pytest.approx(1.5)
    leaf = idx + buf.tree.capacity
    expected = ((1.0 + 1e-6) ** buf.alpha) * 1.5
    assert float(buf.tree.tree[leaf]) == pytest.approx(expected, rel=1e-5)


def test_cpu_per_episode_outcome_labels_can_be_stamped_post_hoc() -> None:
    obs_shape = (4, 6, 6)
    buf = PrioritizedReplayBuffer(capacity=64, obs_shape=obs_shape, alpha=0.6, beta0=0.4)

    indices = []
    for i in range(4):
        obs = (np.random.rand(*obs_shape) * 255).astype(np.uint8)
        indices.append(
            buf.add(
                Transition(
                    obs=obs,
                    action=i % 3,
                    reward=0.0,
                    next_obs=obs,
                    done=False,
                    discount=0.99,
                )
            )
        )

    buf.set_episode_outcomes(indices[:3], outcome_code=2, outcome_valid=True)

    assert buf.episode_outcome_codes[indices[:3]].tolist() == [2, 2, 2]
    assert buf.episode_outcome_valid[indices[:3]].tolist() == [True, True, True]
    assert not bool(buf.episode_outcome_valid[indices[3]])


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


def test_cpu_per_stratified_replay_can_focus_a_requested_outcome_bucket() -> None:
    obs_shape = (4, 4, 4)
    buf = PrioritizedReplayBuffer(
        capacity=64,
        obs_shape=obs_shape,
        alpha=0.6,
        beta0=0.4,
        use_episode_outcome_stratified_replay=True,
        episode_outcome_replay_fraction=1.0,
        episode_outcome_hit_wall_share=1.0,
        episode_outcome_hit_self_share=0.0,
        episode_outcome_starvation_share=0.0,
        episode_outcome_min_bucket_size=1,
    )

    wall_indices: list[int] = []
    for i in range(16):
        obs = (np.random.rand(*obs_shape) * 255).astype(np.uint8)
        idx = buf.add(
            Transition(
                obs=obs,
                action=i % 3,
                reward=float(i),
                next_obs=obs,
                done=False,
                discount=0.99,
            )
        )
        if i < 6:
            wall_indices.append(idx)

    buf.set_episode_outcomes(wall_indices, outcome_code=1, outcome_valid=True)
    batch = buf.sample(32)

    assert np.all(batch["episode_outcome_valid"])
    assert np.all(batch["episode_outcome_codes"] == 1)
    assert buf.last_sample_stats["stratified_sample_fraction"] == pytest.approx(1.0)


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


@pytest.mark.parametrize('device', [torch.device('cpu')] + ([torch.device('cuda:0')] if torch.cuda.is_available() else []))
def test_gpu_per_priority_scale_persists_through_priority_updates(device: torch.device) -> None:
    buf = GPUReplayBuffer(capacity=32, obs_shape=(4, 4, 4), device=device, per_alpha=0.6, per_beta0=0.4)

    obs = torch.randint(0, 255, (8, 4, 4, 4), dtype=torch.uint8, device=device)
    scales = torch.linspace(1.0, 1.7, 8, dtype=torch.float32, device=device)
    buf.add_batch(
        obs,
        torch.zeros((8,), dtype=torch.int64, device=device),
        torch.zeros((8,), dtype=torch.float32, device=device),
        obs,
        torch.zeros((8,), dtype=torch.bool, device=device),
        torch.ones((8,), dtype=torch.float32, device=device),
        scales,
    )

    idx = torch.tensor([3], dtype=torch.int64, device=device)
    buf.update_priorities(idx, torch.tensor([1.0], dtype=torch.float32, device=device))

    expected = ((1.0 + 1e-6) ** 0.6) * float(scales[3].item())
    assert float(buf.priority_scales[3].item()) == pytest.approx(float(scales[3].item()))
    assert float(buf._priorities[3].item()) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize('device', [torch.device('cpu')] + ([torch.device('cuda:0')] if torch.cuda.is_available() else []))
def test_gpu_per_episode_outcome_labels_can_be_stamped_post_hoc(device: torch.device) -> None:
    buf = GPUReplayBuffer(capacity=32, obs_shape=(4, 4, 4), device=device, per_alpha=0.6, per_beta0=0.4)

    obs = torch.randint(0, 255, (8, 4, 4, 4), dtype=torch.uint8, device=device)
    indices = buf.add_batch(
        obs,
        torch.zeros((8,), dtype=torch.int64, device=device),
        torch.zeros((8,), dtype=torch.float32, device=device),
        obs,
        torch.zeros((8,), dtype=torch.bool, device=device),
        torch.ones((8,), dtype=torch.float32, device=device),
    )

    buf.set_episode_outcomes(indices[:4], outcome_code=3, outcome_valid=True)

    assert buf.episode_outcome_codes[:4].tolist() == [3, 3, 3, 3]
    assert buf.episode_outcome_valid[:4].tolist() == [True, True, True, True]
