"""Factories for env/agent/model construction."""

from __future__ import annotations

from argparse import Namespace
from typing import Any, Dict

import torch

from mlsnake.env import SnakeEnv
from mlsnake.models import DuelingDQN, DuelingQRDQN

from .dqn_agent import SnakePerDuelingDDQNAgent
from .qrdqn_agent import SnakePerQRDQNAgent


def build_env(config: Namespace) -> SnakeEnv:
    """Build Gymnasium-compatible Snake environment."""

    return SnakeEnv(config)


def create_agent(config_dict: Dict[str, Any], env: SnakeEnv, logger: Any) -> Any:
    """Build DQN-family agent based on ``algo`` config key."""

    algo = str(config_dict.get("algo", "dqn")).lower()
    if algo == "qrdqn":
        return SnakePerQRDQNAgent(config=config_dict, env=env, logger=logger)
    return SnakePerDuelingDDQNAgent(config=config_dict, env=env, logger=logger)


build_agent = create_agent  # backward-compatible alias


def build_eval_model(config: Dict[str, Any], env: SnakeEnv, device: torch.device) -> torch.nn.Module:
    """Construct evaluation model that mirrors training architecture."""

    algo = str(config.get("algo", "dqn")).lower()
    c, h, w = env.observation_space.shape
    n_actions = int(env.action_space.n)

    if algo == "qrdqn":
        num_quantiles = int(config.get("num_quantiles", 51))
        if num_quantiles <= 0:
            num_quantiles = 51
        model: torch.nn.Module = DuelingQRDQN(
            in_shape=(c, h, w),
            n_actions=n_actions,
            num_quantiles=num_quantiles,
            kernels=config.get("kernels", (3, 3, 3)),
            strides=config.get("strides", (1, 1, 2)),
            filters=config.get("filters", (8, 16, 32)),
            fc_hidden=config.get("fc_hidden_sizes", (32, 16)),
            activation=config.get("activation", "relu"),
            use_noisy=bool(config.get("use_noisy", False)),
            noisy_std_init=float(config.get("noisy_std_init", 0.5)),
        ).to(device)
        return model

    model = DuelingDQN(
        in_shape=(c, h, w),
        n_actions=n_actions,
        kernels=config.get("kernels", (3, 3, 3)),
        strides=config.get("strides", (1, 1, 2)),
        filters=config.get("filters", (8, 16, 32)),
        fc_hidden=config.get("fc_hidden_sizes", (32, 16)),
        activation=config.get("activation", "relu"),
        use_noisy=bool(config.get("use_noisy", False)),
        noisy_std_init=float(config.get("noisy_std_init", 0.5)),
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
