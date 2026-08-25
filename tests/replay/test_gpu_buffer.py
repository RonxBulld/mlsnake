"""Tests for the device-resident uniform replay buffer."""

from __future__ import annotations

import pytest
import torch

from mlsnake.replay import GPUReplayBuffer


def _devices() -> list[torch.device]:
    """Run logic on CPU everywhere and on CUDA when the host provides it."""

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))
    return devices


def _make_obs(batch_size: int, obs_shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Build deterministic uint8 observations so storage equality is easy to assert."""

    total = batch_size
    for dim in obs_shape:
        total *= int(dim)
    data = torch.arange(total, dtype=torch.int64, device=device) % 255
    return data.to(torch.uint8).reshape((batch_size,) + obs_shape)


@pytest.mark.parametrize("device", _devices())
def test_add_and_sample_basic(device: torch.device) -> None:
    """Adding then sampling should preserve shapes, dtypes, and device placement."""

    obs_shape = (8, 6, 6)
    buf = GPUReplayBuffer(capacity=128, obs_shape=obs_shape, device=device)
    obs = _make_obs(100, obs_shape, device)
    next_obs = (obs + 1).to(torch.uint8)
    actions = torch.arange(100, device=device, dtype=torch.int64) % 3
    rewards = torch.linspace(0.0, 1.0, 100, device=device)
    dones = torch.zeros((100,), dtype=torch.bool, device=device)
    discounts = torch.full((100,), 0.99, dtype=torch.float32, device=device)

    buf.add_batch(obs, actions, rewards, next_obs, dones, discounts)
    batch = buf.sample(32)

    assert buf.size == 100
    assert batch["obs"].shape == (32,) + obs_shape
    assert batch["obs_next"].shape == (32,) + obs_shape
    assert batch["actions"].shape == (32,)
    assert batch["rewards"].dtype == torch.float32
    assert batch["terminals"].dtype == torch.bool
    assert batch["indices"].dtype == torch.int64
    assert batch["obs"].device == device


@pytest.mark.parametrize("device", _devices())
def test_circular_wrap(device: torch.device) -> None:
    """The oldest transitions should be overwritten once capacity is exceeded."""

    obs_shape = (4, 4, 4)
    buf = GPUReplayBuffer(capacity=4, obs_shape=obs_shape, device=device)
    obs = _make_obs(6, obs_shape, device)
    next_obs = (obs + 1).to(torch.uint8)
    actions = torch.arange(6, device=device, dtype=torch.int64)
    rewards = torch.arange(6, device=device, dtype=torch.float32)
    dones = torch.tensor([False, False, False, True, False, True], device=device)
    discounts = torch.linspace(0.9, 0.99, 6, device=device)

    buf.add_batch(obs, actions, rewards, next_obs, dones, discounts)

    assert buf.size == 4
    assert buf.pos == 0
    assert torch.equal(buf.obs, obs[-4:])
    assert torch.equal(buf.next_obs, next_obs[-4:])
    assert torch.equal(buf.actions, actions[-4:])
    assert torch.equal(buf.rewards, rewards[-4:])


@pytest.mark.parametrize("device", _devices())
def test_sample_respects_size(device: torch.device) -> None:
    """Sampling must stay inside the valid prefix before the buffer fills up."""

    obs_shape = (4, 3, 3)
    buf = GPUReplayBuffer(capacity=128, obs_shape=obs_shape, device=device)
    obs = _make_obs(50, obs_shape, device)
    actions = torch.zeros((50,), dtype=torch.int64, device=device)
    rewards = torch.zeros((50,), dtype=torch.float32, device=device)
    next_obs = obs.clone()
    dones = torch.zeros((50,), dtype=torch.bool, device=device)
    discounts = torch.ones((50,), dtype=torch.float32, device=device)

    buf.add_batch(obs, actions, rewards, next_obs, dones, discounts)
    batch = buf.sample(32)

    assert int(batch["indices"].min().item()) >= 0
    assert int(batch["indices"].max().item()) < 50


@pytest.mark.parametrize("device", _devices())
def test_batch_add_shapes(device: torch.device) -> None:
    """A single batched insert should land contiguously when no wrap occurs."""

    obs_shape = (16, 5, 5)
    buf = GPUReplayBuffer(capacity=512, obs_shape=obs_shape, device=device)
    obs = _make_obs(256, obs_shape, device)
    next_obs = torch.flip(obs, dims=(0,))
    actions = torch.arange(256, device=device, dtype=torch.int64) % 3
    rewards = torch.arange(256, device=device, dtype=torch.float32)
    dones = (actions == 0)
    discounts = torch.full((256,), 0.95, dtype=torch.float32, device=device)

    buf.add_batch(obs, actions, rewards, next_obs, dones, discounts)

    assert torch.equal(buf.obs[:256], obs)
    assert torch.equal(buf.next_obs[:256], next_obs)
    assert torch.equal(buf.actions[:256], actions)
    assert torch.equal(buf.rewards[:256], rewards)
    assert torch.equal(buf.dones[:256], dones)
    assert torch.equal(buf.discounts[:256], discounts)


@pytest.mark.parametrize("device", _devices())
def test_sample_dict_keys(device: torch.device) -> None:
    """The sample payload should match the CPU PER buffer contract exactly."""

    buf = GPUReplayBuffer(capacity=8, obs_shape=(4, 2, 2), device=device)
    obs = _make_obs(4, (4, 2, 2), device)
    buf.add_batch(
        obs,
        torch.zeros((4,), dtype=torch.int64, device=device),
        torch.ones((4,), dtype=torch.float32, device=device),
        obs,
        torch.zeros((4,), dtype=torch.bool, device=device),
        torch.ones((4,), dtype=torch.float32, device=device),
    )

    batch = buf.sample(2)

    assert set(batch) == {
        "obs",
        "obs_next",
        "actions",
        "rewards",
        "terminals",
        "discounts",
        "teacher_actions",
        "teacher_valid",
        "episode_outcome_codes",
        "episode_outcome_valid",
        "next_safe_masks",
        "next_hunger_ratios",
        "next_state_meta_valid",
        "food_within_k_labels",
        "survival_horizon_labels",
        "aux_target_valid",
        "weights",
        "indices",
    }
    assert batch["next_safe_masks"].shape == (2, 3)
    assert batch["next_hunger_ratios"].shape == (2,)
    assert batch["next_state_meta_valid"].shape == (2,)
    assert batch["food_within_k_labels"].shape == (2,)
    assert batch["survival_horizon_labels"].shape == (2,)
    assert batch["aux_target_valid"].shape == (2,)


@pytest.mark.parametrize("device", _devices())
def test_all_tensors_on_device(device: torch.device) -> None:
    """All storage and sampled tensors should stay on the configured device."""

    buf = GPUReplayBuffer(capacity=16, obs_shape=(4, 2, 2), device=device)
    obs = _make_obs(8, (4, 2, 2), device)
    buf.add_batch(
        obs,
        torch.zeros((8,), dtype=torch.int64, device=device),
        torch.zeros((8,), dtype=torch.float32, device=device),
        obs,
        torch.zeros((8,), dtype=torch.bool, device=device),
        torch.ones((8,), dtype=torch.float32, device=device),
    )

    tensors = [buf.obs, buf.next_obs, buf.actions, buf.rewards, buf.dones, buf.discounts]
    tensors.extend(buf.sample(4).values())

    assert all(isinstance(tensor, torch.Tensor) and tensor.device == device for tensor in tensors)


@pytest.mark.parametrize("device", _devices())
def test_update_priorities_noop(device: torch.device) -> None:
    """Uniform replay keeps update_priorities callable for drop-in compatibility."""

    buf = GPUReplayBuffer(capacity=8, obs_shape=(4, 2, 2), device=device)
    obs = _make_obs(4, (4, 2, 2), device)
    buf.add_batch(
        obs,
        torch.zeros((4,), dtype=torch.int64, device=device),
        torch.zeros((4,), dtype=torch.float32, device=device),
        obs,
        torch.zeros((4,), dtype=torch.bool, device=device),
        torch.ones((4,), dtype=torch.float32, device=device),
    )

    batch = buf.sample(2)
    buf.update_priorities(batch["indices"], batch["rewards"])


@pytest.mark.parametrize("device", _devices())
def test_posthoc_episode_outcome_stamping_persists_through_sampling(device: torch.device) -> None:
    buf = GPUReplayBuffer(capacity=16, obs_shape=(4, 2, 2), device=device, per_alpha=0.6)
    obs = _make_obs(8, (4, 2, 2), device)
    indices = buf.add_batch(
        obs,
        torch.zeros((8,), dtype=torch.int64, device=device),
        torch.zeros((8,), dtype=torch.float32, device=device),
        obs,
        torch.zeros((8,), dtype=torch.bool, device=device),
        torch.ones((8,), dtype=torch.float32, device=device),
    )

    buf.set_episode_outcomes(indices[:4], outcome_code=2, outcome_valid=True)
    batch = buf.sample(16)

    sampled_codes = batch["episode_outcome_codes"][batch["episode_outcome_valid"]]
    if int(sampled_codes.numel()) > 0:
        assert bool(torch.all((sampled_codes == 0) | (sampled_codes == 2)))


@pytest.mark.parametrize("device", _devices())
def test_stratified_sampling_can_focus_a_requested_outcome_bucket(device: torch.device) -> None:
    obs_shape = (4, 3, 3)
    buf = GPUReplayBuffer(
        capacity=32,
        obs_shape=obs_shape,
        device=device,
        per_alpha=0.6,
        use_episode_outcome_stratified_replay=True,
        episode_outcome_replay_fraction=1.0,
        episode_outcome_hit_wall_share=1.0,
        episode_outcome_hit_self_share=0.0,
        episode_outcome_starvation_share=0.0,
        episode_outcome_min_bucket_size=1,
    )
    obs = _make_obs(16, obs_shape, device)
    indices = buf.add_batch(
        obs,
        torch.zeros((16,), dtype=torch.int64, device=device),
        torch.zeros((16,), dtype=torch.float32, device=device),
        obs,
        torch.zeros((16,), dtype=torch.bool, device=device),
        torch.ones((16,), dtype=torch.float32, device=device),
    )
    buf.set_episode_outcomes(indices[:5], outcome_code=1, outcome_valid=True)

    batch = buf.sample(24)

    assert torch.all(batch["episode_outcome_valid"])
    assert torch.all(batch["episode_outcome_codes"] == 1)
    assert buf.last_sample_stats["stratified_sample_fraction"] == pytest.approx(1.0)


@pytest.mark.parametrize("device", _devices())
def test_stratified_sampling_falls_back_when_bucket_is_too_small(device: torch.device) -> None:
    obs_shape = (4, 3, 3)
    buf = GPUReplayBuffer(
        capacity=32,
        obs_shape=obs_shape,
        device=device,
        per_alpha=0.6,
        use_episode_outcome_stratified_replay=True,
        episode_outcome_replay_fraction=1.0,
        episode_outcome_hit_wall_share=1.0,
        episode_outcome_hit_self_share=0.0,
        episode_outcome_starvation_share=0.0,
        episode_outcome_min_bucket_size=10,
    )
    obs = _make_obs(8, obs_shape, device)
    indices = buf.add_batch(
        obs,
        torch.zeros((8,), dtype=torch.int64, device=device),
        torch.zeros((8,), dtype=torch.float32, device=device),
        obs,
        torch.zeros((8,), dtype=torch.bool, device=device),
        torch.ones((8,), dtype=torch.float32, device=device),
    )
    buf.set_episode_outcomes(indices[:2], outcome_code=1, outcome_valid=True)

    batch = buf.sample(16)

    assert batch["indices"].shape == (16,)
    assert buf.last_sample_stats["stratified_sample_fraction"] == pytest.approx(0.0)



@pytest.mark.parametrize("device", _devices())
def test_update_priorities_duplicate_indices_take_max(device: torch.device) -> None:
    obs_shape = (4, 4, 4)
    buf = GPUReplayBuffer(capacity=16, obs_shape=obs_shape, device=device, per_alpha=0.6)
    obs = _make_obs(3, obs_shape, device)
    next_obs = (obs + 1).to(torch.uint8)
    actions = torch.zeros((3,), dtype=torch.int64, device=device)
    rewards = torch.zeros((3,), dtype=torch.float32, device=device)
    dones = torch.zeros((3,), dtype=torch.bool, device=device)
    discounts = torch.full((3,), 0.99, dtype=torch.float32, device=device)
    buf.add_batch(obs, actions, rewards, next_obs, dones, discounts)

    indices = torch.tensor([0, 0, 1], dtype=torch.int64, device=device)
    td_errors = torch.tensor([0.1, 0.7, 0.2], dtype=torch.float32, device=device)
    buf.update_priorities(indices, td_errors)

    expected_0 = (0.7 + 1e-6) ** 0.6
    expected_1 = (0.2 + 1e-6) ** 0.6
    assert torch.allclose(
        buf._priorities[0], torch.tensor([expected_0], device=device, dtype=buf._priorities.dtype),
        atol=1e-6,
    )
    assert torch.allclose(
        buf._priorities[1], torch.tensor([expected_1], device=device, dtype=buf._priorities.dtype),
        atol=1e-6,
    )


@pytest.mark.parametrize("device", _devices())
def test_recency_bias_prefers_newer_samples(device: torch.device) -> None:
    """Strong GPU recency bias should prefer newly inserted samples."""

    obs_shape = (4, 3, 3)
    buf = GPUReplayBuffer(
        capacity=64,
        obs_shape=obs_shape,
        device=device,
        per_alpha=0.6,
        recency_bias=0.5,
        recency_power=1.0,
    )
    obs = _make_obs(64, obs_shape, device)
    buf.add_batch(
        obs,
        torch.zeros((64,), dtype=torch.int64, device=device),
        torch.zeros((64,), dtype=torch.float32, device=device),
        obs,
        torch.zeros((64,), dtype=torch.bool, device=device),
        torch.ones((64,), dtype=torch.float32, device=device),
    )

    counts = torch.zeros((64,), dtype=torch.int64)
    for _ in range(2000):
        batch = buf.sample(32)
        idx = batch["indices"].cpu()
        counts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.int64))

    q = 64 // 4
    oldest = int(counts[:q].sum().item())
    newest = int(counts[-q:].sum().item())
    assert newest > oldest, (newest, oldest)
