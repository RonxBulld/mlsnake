"""Training application entrypoints."""

from __future__ import annotations

import signal
import sys

from mlsnake.agents.factory import build_agent
from mlsnake.config.env_config import load_config
from mlsnake.config.train_config import default_food_curve_path, resolve_train_config_path
from mlsnake.config.validator import validate_replay_stamping_capacity
from mlsnake.utils.logging import build_logger
from mlsnake.utils.matplotlib_setup import setup_headless_matplotlib
from mlsnake.utils.runtime import configure_torch_threads, set_global_seeds
import torch

from .io_helpers import (
    make_tui_viewer,
    plot_final_curves,
    print_training_header,
    save_model,
    save_run_config_snapshot,
)
from .loop import run_training_loop
from .progress import TrainProgressReporter
from .stop_event import _stop_event


def _training_specs_from_config(config) -> tuple[tuple[int, int, int], int]:
    """Derive stable training specs without constructing a CPU env."""

    frame_stack = int(config.env.frame_stack)
    height = int(config.env.height)
    width = int(config.env.width)
    return (4 * frame_stack, height, width), 3


def _ensure_gpu_native_training_config(config) -> None:
    """Reject deprecated CPU/Gymnasium training configurations."""

    errors: list[str] = []
    requested_device = str(config.runtime.device).lower()
    backend = str(config.vector.vector_backend).lower()
    num_envs = int(config.vector.num_envs)

    if not requested_device.startswith("cuda"):
        errors.append("device must start with 'cuda' for training")
    if not torch.cuda.is_available():
        errors.append("CUDA is required for training but torch.cuda.is_available() is false")
    if backend != "gpu":
        errors.append("vector_backend must be 'gpu' for training")
    if num_envs <= 1:
        errors.append("num_envs must be > 1 for GPU-native vectorized training")
    if bool(config.visualizer.enable_training_visualizer):
        errors.append("enable_training_visualizer must be false for GPU-native training")

    errors.extend(validate_replay_stamping_capacity(config.flatten()))

    if errors:
        raise RuntimeError(
            "GPU-native training is required and deprecated CPU training paths are disabled:\n- "
            + "\n- ".join(errors)
        )


def run_training(cfg_path: str, *, script_file: str | None = None) -> None:
    """Run training pipeline from a resolved config file path."""
    # Register SIGTERM/SIGINT handlers so both `timeout` and Ctrl+C trigger a
    # clean exit.  Runners check _stop_event each step and break normally, so
    # save_model() is still reached.  A second Ctrl+C restores default behavior
    # and raises KeyboardInterrupt for an immediate forced exit.
    _stop_event.clear()
    _sigint_count = 0  # tracks consecutive Ctrl+C presses

    def _sigterm_handler(signum, frame):  # noqa: ANN001
        _stop_event.set()

    def _sigint_handler(signum, frame):  # noqa: ANN001
        nonlocal _sigint_count
        _sigint_count += 1
        if _sigint_count >= 2:
            # Second Ctrl+C: restore default and force-exit immediately.
            signal.signal(signal.SIGINT, original_sigint)
            raise KeyboardInterrupt
        print("\n[训练] 收到 Ctrl+C，正在优雅退出… (再按一次强制退出)")
        _stop_event.set()

    original_sigterm = signal.getsignal(signal.SIGTERM)
    original_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _sigterm_handler)
    signal.signal(signal.SIGINT, _sigint_handler)

    setup_headless_matplotlib()

    plot_path = default_food_curve_path(script_file)
    config = load_config(cfg_path).with_overrides(
        auto_plot_food_curve=True,
        food_curve_path=plot_path,
    )
    _ensure_gpu_native_training_config(config)

    set_global_seeds(int(config.runtime.seed))
    configure_torch_threads(config.runtime)

    env = None
    visualizer = None
    logger = None
    try:
        logger = build_logger(config.runtime, config.paths)
        obs_shape, n_actions = _training_specs_from_config(config)
        agent = build_agent(
            config,
            obs_shape=obs_shape,
            n_actions=n_actions,
            logger=logger,
        )

        num_envs = print_training_header(cfg_path, config, agent, logger, plot_path)
        snapshot_path = save_run_config_snapshot(cfg_path, logger)
        if snapshot_path is not None:
            print(f"运行配置快照已保存至: {snapshot_path}")

        from mlsnake.visualization import SnakeTrainingVisualizer

        visualizer = SnakeTrainingVisualizer(config, logger=logger)
        tui_viewer = make_tui_viewer(config, num_envs)

        total_steps = int(config.agent.running_steps)
        progress_interval_value = config.agent.progress_interval_steps
        progress_interval = int(
            progress_interval_value
            if progress_interval_value is not None
            else max(1000, total_steps // 100)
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
                    use_console_progress=bool(config.runtime.console_progress),
                    episode_log_interval=int(config.agent.episode_log_interval),
                )
                run_training_loop(
                    agent,
                    env,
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
                use_console_progress=bool(config.runtime.console_progress),
                episode_log_interval=int(config.agent.episode_log_interval),
            )
            run_training_loop(
                agent,
                env,
                total_steps,
                progress_callback=reporter,
                progress_interval=progress_interval,
            )
            reporter.finalize()

        save_model(agent, config, script_file)
        plot_final_curves(env, script_file=script_file, num_envs=num_envs, plot_path=plot_path)

        print("训练完成！")
    finally:
        # Restore original signal handlers before cleanup.
        signal.signal(signal.SIGTERM, original_sigterm)
        signal.signal(signal.SIGINT, original_sigint)
        if visualizer is not None:
            try:
                visualizer.close()
            except Exception:
                pass
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            if logger is not None:
                logger.flush()
                logger.close()
        except Exception:
            pass


def train_main(argv: list[str] | None = None, *, script_file: str | None = None) -> None:
    """CLI wrapper for backward-compatible `python train_snake_dqn.py [config]`."""
    args = list(sys.argv if argv is None else argv)
    cfg_path = resolve_train_config_path(args)
    run_training(cfg_path, script_file=script_file)
