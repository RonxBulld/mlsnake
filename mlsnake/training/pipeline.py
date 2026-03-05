"""Training application entrypoints."""

from __future__ import annotations

import sys

from mlsnake.agents.factory import build_agent
from mlsnake.config.env_config import read_simple_yaml, to_namespace
from mlsnake.config.train_config import default_food_curve_path, resolve_train_config_path
from mlsnake.env import SnakeEnv
from mlsnake.utils.logging import build_logger
from mlsnake.utils.matplotlib_setup import setup_headless_matplotlib
from mlsnake.utils.runtime import configure_torch_threads, set_global_seeds

from .io_helpers import make_tui_viewer, plot_final_curves, print_training_header, save_model
from .progress import TrainProgressReporter


def run_training(cfg_path: str, *, script_file: str | None = None) -> None:
    """Run training pipeline from a resolved config file path."""
    cfg_dict = read_simple_yaml(cfg_path)
    config = to_namespace(cfg_dict)

    setup_headless_matplotlib()

    plot_path = default_food_curve_path(script_file)
    config.auto_plot_food_curve = True
    config.food_curve_path = plot_path

    set_global_seeds(int(getattr(config, "seed", 1)))
    configure_torch_threads(config)

    env = SnakeEnv(config)
    logger = build_logger(config)
    agent = build_agent(cfg_dict, env=env, logger=logger)

    num_envs = print_training_header(cfg_path, config, agent, logger, plot_path)

    from mlsnake.visualization import SnakeTrainingVisualizer

    visualizer = SnakeTrainingVisualizer(config, logger=logger)
    tui_viewer = make_tui_viewer(config, num_envs)

    total_steps = int(getattr(config, "running_steps", 200000))
    progress_interval = int(
        getattr(config, "progress_interval_steps", max(1000, total_steps // 100))
    )

    if tui_viewer is not None and getattr(tui_viewer, "enabled", False):
        from rich.console import Console
        from rich.live import Live
        from rich.text import Text

        console = Console()
        initial = Text("Waiting for first step...", style="dim")
        with Live(initial, console=console, refresh_per_second=4) as live:
            reporter = TrainProgressReporter(
                env=env,
                agent=agent,
                logger=logger,
                visualizer=visualizer,
                tui_viewer=tui_viewer,
                tui_live=live,
                use_console_progress=bool(getattr(config, "console_progress", True)),
                episode_log_interval=int(getattr(config, "episode_log_interval", 100)),
            )
            agent.train(
                total_steps,
                progress_callback=reporter,
                progress_interval=progress_interval,
            )
            reporter.finalize()
    else:
        reporter = TrainProgressReporter(
            env=env,
            agent=agent,
            logger=logger,
            visualizer=visualizer,
            tui_viewer=tui_viewer,
            tui_live=None,
            use_console_progress=bool(getattr(config, "console_progress", True)),
            episode_log_interval=int(getattr(config, "episode_log_interval", 100)),
        )
        agent.train(
            total_steps,
            progress_callback=reporter,
            progress_interval=progress_interval,
        )
        reporter.finalize()

    save_model(agent, cfg_dict, script_file)
    plot_final_curves(env, script_file=script_file, num_envs=num_envs, plot_path=plot_path)

    visualizer.close()
    print("训练完成！")

    try:
        logger.flush()
        logger.close()
    except Exception:
        pass


def train_main(argv: list[str] | None = None, *, script_file: str | None = None) -> None:
    """CLI wrapper for backward-compatible `python train_snake_dqn.py [config]`."""
    args = list(sys.argv if argv is None else argv)
    cfg_path = resolve_train_config_path(args)
    run_training(cfg_path, script_file=script_file)
