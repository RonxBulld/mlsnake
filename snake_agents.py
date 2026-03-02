"""Public agent entrypoints (thin wrapper).

English: The original implementation grew large; we keep this module as a
stable import surface and delegate the implementation to `snake_agents_impl/`.
中文：保持对外 import 路径稳定（train/eval 脚本无需改），实现细节移入 `snake_agents_impl/`。
"""

from snake_agents_impl import SnakePerDuelingDDQNAgent, SnakePerQRDQNAgent

__all__ = ["SnakePerDuelingDDQNAgent", "SnakePerQRDQNAgent"]
