"""Unified CLI entrypoint for train/eval/analyze."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None, *, script_file: str | None = None) -> None:
    """Route to train, eval, or analyze subcommand."""
    if argv is not None and argv and argv[0] in ("train", "eval", "analyze", "sweep"):
        args = argv
    else:
        raw = argv if argv is not None else sys.argv
        args = raw[1:]
        if len(args) >= 2 and args[0] == "-m" and args[1] == "mlsnake":
            args = args[2:]
    if not args or args[0] in ("-h", "--help"):
        _print_usage()
        sys.exit(0 if args and args[0] in ("-h", "--help") else 1)

    sub = args[0].lower()
    rest = args[1:]

    if sub == "train":
        from mlsnake.cli.train_cmd import run

        run(rest, script_file=script_file)
    elif sub == "eval":
        from mlsnake.cli.eval_cmd import run

        run(rest, script_file=script_file)
    elif sub == "analyze":
        from mlsnake.cli.analyze_cmd import run

        run(rest, script_file=script_file)
    elif sub == "sweep":
        from mlsnake.cli.sweep_cmd import run

        run(rest, script_file=script_file)
    else:
        print(f"未知子命令: {sub}")
        _print_usage()
        sys.exit(1)


def _print_usage() -> None:
    print(
        "用法: mlsnake <train|eval|analyze|sweep> [选项...]\n"
        "  train   - 训练 DQN 模型\n"
        "  eval    - 评估已训练模型\n"
        "  analyze - 分析训练结果（TensorBoard 日志）\n"
        "  sweep   - 批量运行多个配置并聚合对比报告"
    )
