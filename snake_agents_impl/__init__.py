"""Implementation package for Snake RL agents.

English: Keep large agent code split across modules to satisfy repo constraints.
中文：将智能体实现拆分到多个文件，避免单文件过长，便于维护与测试。
"""

from .dqn_agent import SnakePerDuelingDDQNAgent
from .qrdqn_agent import SnakePerQRDQNAgent

__all__ = ["SnakePerDuelingDDQNAgent", "SnakePerQRDQNAgent"]
