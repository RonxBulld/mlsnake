"""MLSnake application-layer modules.

English: Keep training/evaluation orchestration modular and testable.
中文：将训练/评估编排逻辑模块化，避免入口脚本继续膨胀。
"""

__all__ = [
    "config",
    "factory",
    "runtime",
    "train_pipeline",
    "eval_pipeline",
]
