"""Public training pipeline entrypoints (thin wrapper).

English: Keep backward-compatible imports while the implementation lives in
`mlsnake/train_pipeline_impl/`.
中文：保持训练入口 import 路径稳定，具体实现迁移至 `mlsnake/train_pipeline_impl/`。
"""

from .train_pipeline_impl import run_training, train_main

__all__ = ["run_training", "train_main"]
