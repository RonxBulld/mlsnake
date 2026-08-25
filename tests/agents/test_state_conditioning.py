from __future__ import annotations

import torch

from mlsnake.state_conditioning import (
    qrdqn_cvar_values,
    resolve_effective_cvar_alpha,
    resolve_effective_n_step,
)


def test_resolve_effective_cvar_alpha_switches_on_low_safe_and_hunger() -> None:
    safe_mask = torch.tensor(
        [
            [True, True, True],
            [True, False, False],
            [True, True, True],
        ],
        dtype=torch.bool,
    )
    hunger_ratio = torch.tensor([0.10, 0.20, 0.90], dtype=torch.float32)

    alpha = resolve_effective_cvar_alpha(
        default_alpha=0.7,
        use_state_conditional_cvar=True,
        safe_mask=safe_mask,
        hunger_ratio=hunger_ratio,
        alpha_open=0.85,
        alpha_closed=0.45,
        safe_action_threshold=1,
        hunger_trigger=0.75,
    )

    assert torch.allclose(
        alpha,
        torch.tensor([0.85, 0.45, 0.45], dtype=torch.float32),
    )


def test_qrdqn_cvar_values_accepts_per_state_alpha() -> None:
    dist = torch.tensor(
        [
            [[0.0, 10.0], [4.0, 4.0], [1.0, 1.0]],
            [[0.0, 10.0], [4.0, 4.0], [1.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    alpha = torch.tensor([1.0, 0.4], dtype=torch.float32)

    q = qrdqn_cvar_values(dist, alpha)

    assert torch.allclose(q[0], torch.tensor([5.0, 4.0, 1.0], dtype=torch.float32))
    assert torch.allclose(q[1], torch.tensor([0.0, 4.0, 1.0], dtype=torch.float32))


def test_resolve_effective_n_step_switches_per_state() -> None:
    safe_mask = torch.tensor(
        [
            [True, True, True],
            [True, False, False],
            [True, True, True],
        ],
        dtype=torch.bool,
    )
    hunger_ratio = torch.tensor([0.10, 0.20, 0.95], dtype=torch.float32)

    effective_n = resolve_effective_n_step(
        default_n_step=1,
        use_adaptive_n_step=True,
        safe_mask=safe_mask,
        hunger_ratio=hunger_ratio,
        adaptive_n_step_open=5,
        adaptive_n_step_risk=1,
        safe_action_threshold=1,
        hunger_trigger=0.75,
    )

    assert torch.equal(effective_n, torch.tensor([5, 1, 1], dtype=torch.int64))


def test_qrdqn_cvar_values_floors_alpha_below_min_quantile() -> None:
    dist = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0, 10.0],
                [4.0, 4.0, 4.0, 4.0],
                [1.0, 1.0, 1.0, 9.0],
            ]
        ],
        dtype=torch.float32,
    )
    # N=4 → taus=[0.125,0.375,0.625,0.875], min_tau=0.125. An alpha below the
    # smallest expressible quantile must collapse onto the lowest quantile
    # (conservative tail), NOT silently degrade to the risk-neutral mean.
    q = qrdqn_cvar_values(dist, 0.05)

    assert torch.allclose(q[0], torch.tensor([0.0, 4.0, 1.0], dtype=torch.float32))
