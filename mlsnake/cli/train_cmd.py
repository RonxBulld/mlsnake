"""Train subcommand."""

from __future__ import annotations

import sys

from mlsnake.config.train_config import resolve_train_config_path
from mlsnake.training import run_training


def run(argv: list[str], *, script_file: str | None = None) -> None:
    """Run training pipeline."""
    cfg_path = resolve_train_config_path([""] + argv)
    run_training(cfg_path, script_file=script_file)
