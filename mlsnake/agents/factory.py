"""Factories for algorithm/model construction."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from mlsnake.config.schema import SnakeConfig
from mlsnake.models import DuelingDQN, DuelingQRDQN

from .dqn_agent import SnakePerDuelingDDQNAgent
from .qrdqn_agent import SnakePerQRDQNAgent


def _resolve_specs(
    *,
    env: Any | None,
    obs_shape: tuple[int, int, int] | None,
    n_actions: int | None,
) -> tuple[tuple[int, int, int], int]:
    """Accept either an env instance or explicit observation/action specs."""

    if env is not None:
        if obs_shape is None:
            obs_shape = tuple(int(v) for v in env.observation_space.shape)
        if n_actions is None:
            n_actions = int(env.action_space.n)
    if obs_shape is None or n_actions is None:
        raise TypeError("Must provide env or both obs_shape and n_actions.")
    return tuple(int(v) for v in obs_shape), int(n_actions)


def create_agent(
    config_dict: SnakeConfig,
    *,
    env: Any | None = None,
    obs_shape: tuple[int, int, int] | None = None,
    n_actions: int | None = None,
    logger: Any,
) -> Any:
    """Build DQN-family agent based on ``algo`` config key."""

    config = config_dict
    resolved_shape, resolved_actions = _resolve_specs(
        env=env,
        obs_shape=obs_shape,
        n_actions=n_actions,
    )
    algo = str(config.agent.algo).lower()
    if algo == "qrdqn":
        return SnakePerQRDQNAgent(
            config=config,
            obs_shape=resolved_shape,
            n_actions=resolved_actions,
            logger=logger,
        )
    return SnakePerDuelingDDQNAgent(
        config=config,
        obs_shape=resolved_shape,
        n_actions=resolved_actions,
        logger=logger,
    )


build_agent = create_agent  # backward-compatible alias


def build_eval_model(
    config: SnakeConfig,
    *,
    env: Any | None = None,
    obs_shape: tuple[int, int, int] | None = None,
    n_actions: int | None = None,
    device: torch.device,
) -> torch.nn.Module:
    """Construct evaluation model that mirrors training architecture."""

    agent_cfg = config.agent
    resolved_shape, resolved_actions = _resolve_specs(
        env=env,
        obs_shape=obs_shape,
        n_actions=n_actions,
    )
    algo = str(agent_cfg.algo).lower()
    c, h, w = resolved_shape

    if algo == "qrdqn":
        num_quantiles = int(agent_cfg.num_quantiles)
        if num_quantiles <= 0:
            num_quantiles = 51
        model: torch.nn.Module = DuelingQRDQN(
            in_shape=(c, h, w),
            n_actions=resolved_actions,
            num_quantiles=num_quantiles,
            kernels=agent_cfg.kernels,
            strides=agent_cfg.strides,
            filters=agent_cfg.filters,
            fc_hidden=agent_cfg.fc_hidden_sizes,
            activation=agent_cfg.activation,
            use_noisy=bool(agent_cfg.use_noisy),
            noisy_std_init=float(agent_cfg.noisy_std_init),
            use_coord_channels=bool(agent_cfg.use_coord_channels),
            use_spatial_attention=bool(
                getattr(agent_cfg, "use_spatial_attention", False)
            ),
        ).to(device)
        return model

    model = DuelingDQN(
        in_shape=(c, h, w),
        n_actions=resolved_actions,
        kernels=agent_cfg.kernels,
        strides=agent_cfg.strides,
        filters=agent_cfg.filters,
        fc_hidden=agent_cfg.fc_hidden_sizes,
        activation=agent_cfg.activation,
        use_noisy=bool(agent_cfg.use_noisy),
        noisy_std_init=float(agent_cfg.noisy_std_init),
        use_coord_channels=bool(agent_cfg.use_coord_channels),
        use_spatial_attention=bool(
            getattr(agent_cfg, "use_spatial_attention", False)
        ),
    ).to(device)
    return model


def load_checkpoint(model: torch.nn.Module, path: str, device: torch.device) -> None:
    """Load weights saved by ``SnakePerDuelingDDQNAgent.save_model``."""

    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "online" in ckpt:
        state_dict = ckpt["online"]
    else:
        state_dict = ckpt
    model.load_state_dict(state_dict)
    model.eval()
