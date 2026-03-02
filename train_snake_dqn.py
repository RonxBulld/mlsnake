"""Training entrypoint (thin wrapper over modular pipeline)."""

from __future__ import annotations

from mlsnake.train_pipeline import run_training, train_main


def train() -> None:
    """Backward-compatible callable used by older automation scripts."""

    train_main(script_file=__file__)


__all__ = ["run_training", "train", "train_main"]


if __name__ == "__main__":
    train_main(script_file=__file__)
