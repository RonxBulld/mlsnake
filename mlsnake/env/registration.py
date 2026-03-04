"""Backward-compatible import surface for the Snake Gym environment."""

from mlsnake.env.snake_env import SnakeEnv

XuanceSnakeEnv = SnakeEnv  # backward-compatible alias

__all__ = ["SnakeEnv", "XuanceSnakeEnv"]
