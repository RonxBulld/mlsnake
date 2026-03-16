"""Snake Gymnasium environment."""

from mlsnake.env.settings import RewardSettings, SnakeEnvSettings
from mlsnake.env.snake_env import SnakeEnv

XuanceSnakeEnv = SnakeEnv  # backward-compatible alias

__all__ = ["RewardSettings", "SnakeEnv", "SnakeEnvSettings", "XuanceSnakeEnv"]
