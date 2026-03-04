"""Eval subcommand."""

from __future__ import annotations

from mlsnake.evaluation import eval_main


def run(argv: list[str], *, script_file: str | None = None) -> None:
    """Run evaluation pipeline."""
    eval_main(argv=argv, script_file=script_file)
