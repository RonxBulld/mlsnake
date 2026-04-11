"""Action-selection and distribution-aggregation helpers for evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from mlsnake.core import snake_game_step


ACTION_MAP = {0: "left", 1: "straight", 2: "right"}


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


def _would_immediately_die(env: Any, action: int) -> bool:
    """Return whether the relative action would cause instant wall/self death."""

    required_attrs = (
        "state",
        "width",
        "height",
        "direction",
        "score",
        "last_food_steps",
        "max_starvation_steps",
    )
    if any(not hasattr(env, attr) for attr in required_attrs):
        return False

    try:
        result = snake_game_step(
            state=env.state,
            width=int(env.width),
            height=int(env.height),
            direction=str(env.direction),
            action=ACTION_MAP[int(action)],
            steps=int(getattr(env, "_current_step", 0)) + 1,
            score=int(getattr(env, "score", 0)),
            last_food_steps=int(getattr(env, "last_food_steps", 0)),
            max_starvation_steps=int(getattr(env, "max_starvation_steps", 200)),
        )
    except Exception:
        return False

    return bool(result.game_over) and str(result.reason) in {"hit_wall", "hit_self"}


def choose_action(
    *,
    model: torch.nn.Module,
    obs: np.ndarray,
    algo: str,
    cvar_alpha: float,
    epsilon: float,
    env: Any,
    device: torch.device,
    safe_greedy: bool = False,
) -> int:
    """Epsilon-greedy action chooser for DQN/QR-DQN evaluation."""
    if epsilon > 0.0 and np.random.rand() < epsilon:
        return int(env.action_space.sample())

    with torch.no_grad():
        x = torch.as_tensor(obs, device=device).unsqueeze(0)
        if algo == "qrdqn":
            dist = model(x)
            q = qrdqn_values(dist, cvar_alpha)
        else:
            q = model(x)
        q_values = q.squeeze(0)
        greedy_action = int(q_values.argmax(dim=0).item())
        if not safe_greedy:
            return greedy_action

        ranked_actions = torch.argsort(q_values, descending=True)
        for action in ranked_actions.tolist():
            if not _would_immediately_die(env, int(action)):
                return int(action)
        return greedy_action
