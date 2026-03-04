"""Analyze subcommand."""

from __future__ import annotations

import argparse

from mlsnake.analysis import main as analyze_main
from mlsnake.utils.paths import get_project_root


def run(argv: list[str], *, script_file: str | None = None) -> None:
    """Run training-result analysis."""
    _ = script_file
    parser = argparse.ArgumentParser(
        description="分析训练结果（TensorBoard 日志）"
    )
    parser.add_argument(
        "log_dir",
        nargs="?",
        default=None,
        help="TensorBoard 日志根目录（默认: <project_root>/logs/snake_dqn）",
    )
    parser.add_argument(
        "--log-dir",
        dest="log_dir_opt",
        default=None,
        help="同 log_dir 位置参数",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="输出目录（默认: 项目根目录）",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="YAML 配置文件路径（默认: configs/snake_env_default.yaml）",
    )
    args = parser.parse_args(argv)

    log_dir = args.log_dir_opt or args.log_dir
    if log_dir is None:
        root = get_project_root()
        log_dir = str(root / "logs" / "snake_dqn")

    analyze_main(
        log_dir=log_dir,
        output_dir=args.output_dir,
        config_path=args.config,
    )
