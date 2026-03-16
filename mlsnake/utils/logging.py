"""Minimal TensorBoard logging utility.

English: Wraps SummaryWriter behind a simple interface.
中文：封装 SummaryWriter 的轻量日志工具，便于切换/关闭。
"""
from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from mlsnake.config.schema import PathsConfig, RuntimeConfig


class NoOpLogger:
    def add_scalar(self, *args, **kwargs):
        return None

    def add_scalars(self, *args, **kwargs):
        return None

    def add_video(self, *args, **kwargs):
        return None

    def flush(self):
        return None

    def close(self):
        return None

    @property
    def log_dir(self) -> Optional[str]:
        return None


class TBLogger(NoOpLogger):
    def __init__(self, base_dir: str, project: str = "Snake_DQN", run_suffix: str = "") -> None:
        from torch.utils.tensorboard import SummaryWriter  # requires `tensorboard` package

        ts = time.strftime("%Y%m%d-%H%M%S")
        name = f"{project}_{ts}{('_' + run_suffix) if run_suffix else ''}"
        self._log_dir = os.path.abspath(os.path.join(base_dir, name))
        os.makedirs(self._log_dir, exist_ok=True)
        self._writer = SummaryWriter(log_dir=self._log_dir, flush_secs=10)

    def add_scalar(self, tag: str, scalar_value: Any, global_step: int | None = None):
        self._writer.add_scalar(tag, scalar_value, global_step)

    def add_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, Any], global_step: int | None = None):
        self._writer.add_scalars(main_tag, tag_scalar_dict, global_step)

    def add_video(self, tag: str, video_tensor, global_step: int | None = None, fps: int = 12):
        self._writer.add_video(tag, video_tensor, global_step, fps=fps)

    def flush(self):
        self._writer.flush()

    def close(self):
        self._writer.close()

    @property
    def log_dir(self) -> str:
        return self._log_dir


def build_logger(
    runtime_cfg: "RuntimeConfig",
    paths_cfg: "PathsConfig",
) -> NoOpLogger | TBLogger:
    logger_kind = str(runtime_cfg.logger).lower()
    if logger_kind not in ("tensorboard", "tb"):
        return NoOpLogger()
    base_dir = paths_cfg.log_dir
    project = runtime_cfg.project_name
    suffix = f"seed{runtime_cfg.seed}"
    try:
        return TBLogger(base_dir=base_dir, project=project, run_suffix=suffix)
    except Exception:
        # Safe fallback when tensorboard is not installed
        return NoOpLogger()
