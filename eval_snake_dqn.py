"""Evaluation entrypoint (thin wrapper over modular pipeline)."""

from __future__ import annotations

from mlsnake.eval_pipeline import eval_main, evaluate as _evaluate


def evaluate(
    cfg_path: str,
    model_path: str | None,
    episodes: int,
    device_str: str | None = None,
    epsilon: float = 0.0,
    render: bool = False,
    seed: int | None = None,
    algo: str | None = None,
    cvar_alpha: float | None = None,
) -> None:
    """Backward-compatible callable used by existing scripts/tools."""

    _evaluate(
        cfg_path=cfg_path,
        model_path=model_path,
        episodes=episodes,
        script_file=__file__,
        device_str=device_str,
        epsilon=epsilon,
        render=render,
        seed=seed,
        algo=algo,
        cvar_alpha=cvar_alpha,
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""

    eval_main(argv=argv, script_file=__file__)


__all__ = ["evaluate", "main", "eval_main"]


if __name__ == "__main__":
    main()
