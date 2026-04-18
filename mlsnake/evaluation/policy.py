"""Action-selection and distribution-aggregation helpers for evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from mlsnake.core import snake_game_step
from mlsnake.state_conditioning import qrdqn_cvar_values, resolve_effective_cvar_alpha


ACTION_MAP = {0: "left", 1: "straight", 2: "right"}


def qrdqn_values(
    dist: torch.Tensor,
    cvar_alpha: float | torch.Tensor,
) -> torch.Tensor:
    """Aggregate quantile distribution (B, A, N) into scalar Q-values."""

    return qrdqn_cvar_values(dist, cvar_alpha)


def _action_safety_info(env: Any) -> dict[str, Any] | None:
    """Return action safety info when the environment exposes it."""

    if not hasattr(env, "action_safety_info"):
        return None
    try:
        return env.action_safety_info()
    except Exception:
        return None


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
    agent_cfg: Any | None = None,
) -> int:
    """Epsilon-greedy action chooser for DQN/QR-DQN evaluation."""
    if epsilon > 0.0 and np.random.rand() < epsilon:
        return int(env.action_space.sample())

    safety_info = _action_safety_info(env)
    with torch.no_grad():
        x = torch.as_tensor(obs, device=device).unsqueeze(0)
        if algo == "qrdqn":
            dist = model(x)
            effective_alpha = resolve_effective_cvar_alpha(
                default_alpha=float(cvar_alpha),
                use_state_conditional_cvar=bool(
                    getattr(agent_cfg, "use_state_conditional_cvar", False)
                ),
                safe_mask=(
                    None
                    if safety_info is None
                    else safety_info.get("safe_mask")
                ),
                hunger_ratio=(
                    None
                    if safety_info is None
                    else safety_info.get("hunger_ratio")
                ),
                alpha_open=float(
                    getattr(agent_cfg, "state_cvar_alpha_open", cvar_alpha)
                ),
                alpha_closed=float(
                    getattr(agent_cfg, "state_cvar_alpha_closed", cvar_alpha)
                ),
                safe_action_threshold=int(
                    getattr(agent_cfg, "state_cvar_safe_action_threshold", 0)
                ),
                hunger_trigger=float(
                    getattr(agent_cfg, "state_cvar_hunger_trigger", 1.0)
                ),
                batch_size=1,
                device=device,
            )
            q = qrdqn_values(dist, effective_alpha)
        else:
            q = model(x)
        q_values = q.squeeze(0)
        greedy_action = int(q_values.argmax(dim=0).item())
        if not safe_greedy:
            return greedy_action

        if safety_info is not None and "safe_mask" in safety_info:
            safe_mask = torch.as_tensor(
                safety_info["safe_mask"],
                dtype=torch.bool,
                device=q_values.device,
            ).reshape(-1)
            ranked_actions = torch.argsort(q_values, descending=True)
            for action in ranked_actions.tolist():
                if int(action) < int(safe_mask.numel()) and bool(safe_mask[int(action)]):
                    return int(action)
            return greedy_action

        ranked_actions = torch.argsort(q_values, descending=True)
        for action in ranked_actions.tolist():
            if not _would_immediately_die(env, int(action)):
                return int(action)
        return greedy_action
