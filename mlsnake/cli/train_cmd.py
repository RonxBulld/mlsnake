"""Train subcommand."""

from __future__ import annotations

import argparse
import os
import sys

from mlsnake.config.train_config import resolve_train_config_path
from mlsnake.training import run_training


def run(argv: list[str], *, script_file: str | None = None) -> None:
    """Run training pipeline."""

    parser = argparse.ArgumentParser(
        description="训练 Snake DQN/QR-DQN 模型（仅支持 GPU-native TensorSnakeEnv 路径）。"
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help="YAML 配置文件路径；默认使用 configs/snake_env_default.yaml 或 $SNAKE_CONFIG。",
    )
    args = parser.parse_args(argv)

    if args.config is not None and not os.path.isfile(args.config):
        parser.error(f"config file not found: {args.config}")

    resolve_argv = [""]
    if args.config is not None:
        resolve_argv.append(args.config)
    cfg_path = resolve_train_config_path(resolve_argv)
    run_training(cfg_path, script_file=script_file)
