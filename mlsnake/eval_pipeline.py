"""Public evaluation pipeline entrypoints (thin wrapper).

English: Keep backward-compatible imports while the implementation lives in
`mlsnake/eval_pipeline_impl/`.
中文：保持评估入口 import 路径稳定，具体实现迁移至 `mlsnake/eval_pipeline_impl/`。
"""

from .eval_pipeline_impl import eval_main, evaluate

__all__ = ["evaluate", "eval_main"]
