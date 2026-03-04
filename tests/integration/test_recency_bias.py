import numpy as np

from mlsnake.replay import PrioritizedReplayBuffer, Transition


def test_newer_samples_get_higher_probability():
    cap = 128
    obs_shape = (8, 10, 10)
    buf = PrioritizedReplayBuffer(
        capacity=cap,
        obs_shape=obs_shape,
        alpha=0.6,
        beta0=0.4,
        recency_bias=0.5,  # strong bias for test
        recency_power=1.0,
    )

    # Fill buffer with dummy transitions (equal rewards/td initially)
    for i in range(cap):
        o = (np.zeros(obs_shape, dtype=np.uint8) + i % 255).astype(np.uint8)
        tr = Transition(obs=o, action=0, reward=0.0, next_obs=o, done=False, discount=0.99)
        buf.add(tr)

    # Sample many times and count indices
    counts = np.zeros(cap, dtype=np.int64)
    for _ in range(2000):
        batch = buf.sample(32)
        idx = batch['indices']
        for k in idx:
            counts[int(k)] += 1

    # Define newest as last 25% and oldest as first 25% by insertion order
    q = cap // 4
    oldest = counts[:q].sum()
    newest = counts[-q:].sum()

    # Newest should be noticeably larger than oldest with high probability
    assert newest > oldest, (newest, oldest)
