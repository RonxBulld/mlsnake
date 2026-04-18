"""Tests for vectorized n-step return computation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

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
