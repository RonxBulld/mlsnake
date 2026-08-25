"""Tests for vectorized n-step return computation."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from types import SimpleNamespace

from mlsnake.training.runners.gpu_vector import (
    _emit_batched_nstep_replay,
    _init_batched_nstep_state,
    _record_batched_nstep,
)
from mlsnake.training.runners.nstep import (
    _NStepAdder,
    _StepItem,
    batched_nstep_priority_scale,
    batched_nstep_return,
)


def _devices() -> list[torch.device]:
    """Cover CPU everywhere and CUDA when present."""

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))
    return devices


@pytest.mark.parametrize("device", _devices())
def test_nstep_1_trivial(device: torch.device) -> None:
    """n=1 should return the immediate reward and one-step discount."""

    rewards = torch.tensor([[1.5, -2.0, 0.25]], dtype=torch.float32, device=device)
    dones = torch.tensor([[False, True, False]], dtype=torch.bool, device=device)

    returns, effective_n, discounts = batched_nstep_return(rewards, dones, gamma=0.99)

    assert torch.equal(returns, rewards[0])
    assert torch.equal(effective_n, torch.ones((3,), dtype=torch.int64, device=device))
    assert torch.allclose(discounts, torch.full((3,), 0.99, dtype=torch.float32, device=device))


@pytest.mark.parametrize("device", _devices())
def test_nstep_3_no_done(device: torch.device) -> None:
    """Without terminals the helper should produce the full discounted sum."""

    rewards = torch.tensor(
        [
            [1.0, 2.0],
            [0.5, 1.0],
            [2.0, 3.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    dones = torch.zeros_like(rewards, dtype=torch.bool)

    returns, effective_n, discounts = batched_nstep_return(rewards, dones, gamma=0.9)

    expected = torch.tensor(
        [
            1.0 + 0.9 * 0.5 + (0.9**2) * 2.0,
            2.0 + 0.9 * 1.0 + (0.9**2) * 3.0,
        ],
        dtype=torch.float32,
        device=device,
    )
    assert torch.allclose(returns, expected)
    assert torch.equal(effective_n, torch.full((2,), 3, dtype=torch.int64, device=device))
    assert torch.allclose(discounts, torch.full((2,), 0.9**3, dtype=torch.float32, device=device))


@pytest.mark.parametrize("device", _devices())
def test_nstep_3_early_done(device: torch.device) -> None:
    """A terminal step should truncate later rewards and shorten the discount."""

    rewards = torch.tensor(
        [
            [1.0, 1.0],
            [2.0, 2.0],
            [10.0, 10.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    dones = torch.tensor(
        [
            [False, False],
            [True, False],
            [False, True],
        ],
        dtype=torch.bool,
        device=device,
    )

    returns, effective_n, discounts = batched_nstep_return(rewards, dones, gamma=0.5)

    expected = torch.tensor(
        [
            1.0 + 0.5 * 2.0,
            1.0 + 0.5 * 2.0 + (0.5**2) * 10.0,
        ],
        dtype=torch.float32,
        device=device,
    )
    assert torch.allclose(returns, expected)
    assert torch.equal(effective_n, torch.tensor([2, 3], dtype=torch.int64, device=device))
    assert torch.allclose(
        discounts,
        torch.tensor([0.5**2, 0.5**3], dtype=torch.float32, device=device),
    )


@pytest.mark.parametrize("device", _devices())
def test_matches_cpu_adder(device: torch.device) -> None:
    """Randomized batches should match the scalar CPU n-step builder exactly."""

    rng = np.random.default_rng(7)
    n_step = 3
    batch_size = 100
    gamma = 0.97
    rewards_np = rng.normal(size=(n_step, batch_size)).astype(np.float32)
    dones_np = rng.random(size=(n_step, batch_size)) < 0.25
    rewards = torch.as_tensor(rewards_np, device=device)
    dones = torch.as_tensor(dones_np, device=device)

    returns, effective_n, discounts = batched_nstep_return(rewards, dones, gamma=gamma)

    cpu_returns = []
    cpu_effective = []
    cpu_discounts = []
    dummy_obs = np.zeros((4, 2, 2), dtype=np.uint8)
    for column in range(batch_size):
        adder = _NStepAdder(n_step=n_step, gamma=gamma)
        built = []
        for step in range(n_step):
            built.extend(
                adder.push(
                    _StepItem(
                        obs=dummy_obs,
                        action=0,
                        reward=float(rewards_np[step, column]),
                        next_obs=dummy_obs,
                        done=bool(dones_np[step, column]),
                    )
                )
            )
        assert len(built) == 1
        tr = built[0]
        cpu_returns.append(tr.reward)
        cpu_discounts.append(tr.discount)
        cpu_effective.append(int(round(np.log(tr.discount) / np.log(gamma))))

    assert torch.allclose(returns.cpu(), torch.tensor(cpu_returns, dtype=torch.float32))
    assert torch.equal(effective_n.cpu(), torch.tensor(cpu_effective, dtype=torch.int64))
    assert torch.allclose(discounts.cpu(), torch.tensor(cpu_discounts, dtype=torch.float32))


@pytest.mark.parametrize("device", _devices())
def test_all_tensors_on_device(device: torch.device) -> None:
    """Outputs should remain on the same device as the inputs."""

    rewards = torch.ones((2, 5), dtype=torch.float32, device=device)
    dones = torch.zeros((2, 5), dtype=torch.bool, device=device)

    outputs = batched_nstep_return(rewards, dones, gamma=0.99)

    assert all(tensor.device == device for tensor in outputs)


@pytest.mark.parametrize("device", _devices())
def test_nstep_respects_requested_horizon_per_env(device: torch.device) -> None:
    """Requested horizons should let one batch row emit shorter returns."""

    rewards = torch.tensor(
        [
            [1.0, 2.0],
            [10.0, 20.0],
            [100.0, 200.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    dones = torch.zeros_like(rewards, dtype=torch.bool)
    requested_n = torch.tensor([1, 3], dtype=torch.int64, device=device)

    returns, effective_n, discounts = batched_nstep_return(
        rewards,
        dones,
        gamma=0.5,
        requested_n=requested_n,
    )

    assert torch.allclose(
        returns,
        torch.tensor([1.0, 62.0], dtype=torch.float32, device=device),
    )
    assert torch.equal(
        effective_n,
        torch.tensor([1, 3], dtype=torch.int64, device=device),
    )
    assert torch.allclose(
        discounts,
        torch.tensor([0.5, 0.125], dtype=torch.float32, device=device),
    )


def test_nstep_adder_uses_max_priority_scale_across_effective_horizon() -> None:
    adder = _NStepAdder(n_step=3, gamma=0.99)
    dummy_obs = np.zeros((4, 2, 2), dtype=np.uint8)

    built = []
    built.extend(
        adder.push(
            _StepItem(
                obs=dummy_obs,
                action=0,
                reward=1.0,
                next_obs=dummy_obs,
                done=False,
                priority_scale=1.1,
            )
        )
    )
    built.extend(
        adder.push(
            _StepItem(
                obs=dummy_obs,
                action=0,
                reward=2.0,
                next_obs=dummy_obs,
                done=True,
                priority_scale=1.4,
            )
        )
    )
    built.extend(
        adder.push(
            _StepItem(
                obs=dummy_obs,
                action=0,
                reward=3.0,
                next_obs=dummy_obs,
                done=False,
                priority_scale=2.0,
            )
        )
    )

    assert len(built) == 1
    assert built[0].priority_scale == pytest.approx(1.4)


@pytest.mark.parametrize("device", _devices())
def test_batched_nstep_priority_scale_uses_max_over_effective_horizon(device: torch.device) -> None:
    scales = torch.tensor(
        [
            [1.1, 1.0],
            [1.4, 1.2],
            [2.0, 1.8],
        ],
        dtype=torch.float32,
        device=device,
    )
    effective_n = torch.tensor([2, 3], dtype=torch.int64, device=device)

    out = batched_nstep_priority_scale(scales, effective_n)

    assert torch.allclose(out, torch.tensor([1.4, 1.8], dtype=torch.float32, device=device))


# --- Regression tests for _emit_batched_nstep_replay ---------------------
# Guard against the in-place ``clamp_`` that used to rewrite the persistent
# per-slot horizon, emitting every transition early as a 1-step return and
# re-inserting slots again at episode flush.


class _RecordingBuffer:
    """Fake replay buffer that records every emitted payload."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def add_batch(
        self,
        obs,
        actions,
        rewards,
        next_obs,
        dones,
        discounts,
        priority_scales,
        teacher_actions,
        teacher_valid,
        near_miss,
        **kwargs,  # next_safe_masks / next_hunger_ratios / next_state_meta_valid
    ):
        """Record a payload and return dummy insertion indices."""
        self.calls.append(
            {
                "obs": obs.cpu().clone(),
                "rewards": rewards.cpu().clone(),
                "next_obs": next_obs.cpu().clone(),
                "dones": dones.cpu().clone(),
                "discounts": discounts.cpu().clone(),
            }
        )
        return torch.arange(int(rewards.numel()), dtype=torch.int64)


def _make_obs(batch_value: float, n_envs: int) -> torch.Tensor:
    """Build a batch of tiny CHW observations carrying a constant pixel value."""
    return torch.full((n_envs, 4, 2, 2), float(batch_value), dtype=torch.uint8)


def _record_step(
    window,
    *,
    step_value: float,
    reward: float,
    done: bool = False,
    n_envs: int = 2,
) -> None:
    """Insert one batched env step into the rolling window (n_step=2 default)."""
    n_step = int(window["obs"].shape[0])
    _record_batched_nstep(
        window,
        _make_obs(step_value, n_envs),
        torch.zeros((n_envs,), dtype=torch.int64),
        torch.full((n_envs,), float(reward), dtype=torch.float32),
        _make_obs(step_value + 10.0, n_envs),
        torch.full((n_envs,), bool(done), dtype=torch.bool),
        torch.ones((n_envs,), dtype=torch.float32),
        torch.zeros((n_envs,), dtype=torch.int64),
        torch.zeros((n_envs,), dtype=torch.bool),
        torch.zeros((n_envs,), dtype=torch.bool),
        torch.zeros((n_envs,), dtype=torch.bool),
        torch.zeros((n_envs, 3), dtype=torch.bool),
        torch.zeros((n_envs,), dtype=torch.float32),
        torch.ones((n_envs,), dtype=torch.bool),
        torch.full((n_envs,), n_step, dtype=torch.int64),
    )


def _emit(window, *, buffer, episode_ends: bool = False, gamma: float = 0.99) -> None:
    """Emit from ``window`` with a fake agent/buffer and batched end flags."""
    n_envs = int(window["obs"].shape[0])
    agent = SimpleNamespace(gamma=gamma, buffer=buffer)
    ends = torch.full((n_envs,), bool(episode_ends), dtype=torch.bool)
    _emit_batched_nstep_replay(agent, window, ends)


def test_emit_waits_for_maturity() -> None:
    """A freshly recorded 2-step transition must not emit before it matures."""
    window = _init_batched_nstep_state(_make_obs(0.0, 2), 2)
    buffer = _RecordingBuffer()

    _record_step(window, step_value=0.0, reward=1.0)
    _emit(window, buffer=buffer)
    assert buffer.calls == []

    _record_step(window, step_value=1.0, reward=2.0)
    _emit(window, buffer=buffer)
    assert len(buffer.calls) == 1


def test_emit_single_mature_transition_has_n_step_return() -> None:
    """Once matured, the transition carries the full discounted 2-step return."""
    window = _init_batched_nstep_state(_make_obs(0.0, 2), 2)
    buffer = _RecordingBuffer()

    _record_step(window, step_value=0.0, reward=1.0)
    _record_step(window, step_value=1.0, reward=2.0)
    _emit(window, buffer=buffer)

    assert len(buffer.calls) == 1
    call = buffer.calls[0]
    assert torch.allclose(call["rewards"], torch.full((2,), 1.0 + 0.99 * 2.0))
    assert torch.allclose(call["discounts"], torch.full((2,), 0.99**2))
    assert not bool(call["dones"].any())
    assert torch.equal(call["obs"], _make_obs(0.0, 2))
    assert torch.equal(call["next_obs"], _make_obs(11.0, 2))


def test_emit_does_not_mutate_stored_horizon() -> None:
    """Emit calls must leave the persistent per-slot horizon untouched."""
    window = _init_batched_nstep_state(_make_obs(0.0, 2), 2)
    buffer = _RecordingBuffer()

    _record_step(window, step_value=0.0, reward=1.0)
    _emit(window, buffer=buffer)
    _record_step(window, step_value=1.0, reward=2.0)
    _emit(window, buffer=buffer)

    assert torch.equal(window["requested_n"], torch.full((2, 2), 2, dtype=torch.int64))


def test_emit_early_flush_on_episode_end_has_no_duplicate() -> None:
    """On episode end the matured 2-step and terminal 1-step both emit exactly once."""
    window = _init_batched_nstep_state(_make_obs(0.0, 2), 2)
    buffer = _RecordingBuffer()

    _record_step(window, step_value=0.0, reward=1.0)
    _record_step(window, step_value=1.0, reward=2.0, done=True)
    _emit(window, buffer=buffer, episode_ends=True)

    # All signals from one emit call are concatenated into a single add_batch:
    # 2 envs x (terminal 1-step at start_idx=0 + matured 2-step at start_idx=1).
    assert len(buffer.calls) == 1
    payload = buffer.calls[0]
    assert payload["obs"].shape[0] == 4

    # Partition rows by the observation's constant pixel value (0 = matured,
    # 1 = terminal step). Both groups must appear exactly once per env.
    mature_mask = payload["obs"][:, 0, 0, 0] == 0
    terminal_mask = payload["obs"][:, 0, 0, 0] == 1
    assert int(mature_mask.sum()) == 2
    assert int(terminal_mask.sum()) == 2

    mature = {
        key: payload[key][mature_mask]
        for key in ("rewards", "discounts", "dones", "next_obs", "obs")
    }
    assert torch.allclose(mature["rewards"], torch.full((2,), 1.0 + 0.99 * 2.0))
    assert torch.allclose(mature["discounts"], torch.full((2,), 0.99**2))
    assert bool(mature["dones"].all())
    assert torch.equal(mature["next_obs"], _make_obs(11.0, 2))
    assert torch.equal(mature["obs"], _make_obs(0.0, 2))

    terminal = {
        key: payload[key][terminal_mask]
        for key in ("rewards", "discounts", "dones", "next_obs", "obs")
    }
    assert torch.allclose(terminal["rewards"], torch.full((2,), 2.0))
    assert torch.allclose(terminal["discounts"], torch.full((2,), 0.99))
    assert bool(terminal["dones"].all())
    assert torch.equal(terminal["obs"], _make_obs(1.0, 2))
    assert torch.equal(terminal["next_obs"], _make_obs(11.0, 2))
