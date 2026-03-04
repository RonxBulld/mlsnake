import numpy as np

from mlsnake.replay import PrioritizedReplayBuffer, Transition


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
