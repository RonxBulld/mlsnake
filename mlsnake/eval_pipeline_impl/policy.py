"""Action-selection and distribution-aggregation helpers for evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def qrdqn_values(dist: torch.Tensor, cvar_alpha: float) -> torch.Tensor:
    """Aggregate quantile distribution (B, A, N) into scalar Q-values."""
    if cvar_alpha >= 1.0:
        return dist.mean(dim=-1)

    num_quantiles = int(dist.shape[-1])
    taus = torch.linspace(
        0.0 + 0.5 / num_quantiles,
        1.0 - 0.5 / num_quantiles,
        num_quantiles,
        device=dist.device,
    )
    mask = (taus <= cvar_alpha).float()
    if float(mask.sum().item()) <= 0.0:
        return dist.mean(dim=-1)
    mask = mask / mask.sum()
    return (dist * mask.view(1, 1, -1)).sum(dim=-1)


def choose_action(
    *,
    model: torch.nn.Module,
    obs: np.ndarray,
    algo: str,
    cvar_alpha: float,
    epsilon: float,
    env: Any,
    device: torch.device,
) -> int:
    """Epsilon-greedy action chooser for DQN/QR-DQN evaluation."""
    if epsilon > 0.0 and np.random.rand() < epsilon:
        return int(env.action_space.sample())

    with torch.no_grad():
        x = torch.as_tensor(obs, device=device).unsqueeze(0)
        if algo == "qrdqn":
            dist = model(x)  # (1, A, N)
            q = qrdqn_values(dist, cvar_alpha)
        else:
            q = model(x)
        return int(q.squeeze(0).argmax(dim=0).item())
