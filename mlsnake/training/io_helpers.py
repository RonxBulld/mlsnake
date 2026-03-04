"""Training pipeline I/O and UX helper functions."""

from __future__ import annotations

import os
from argparse import Namespace
from typing import Any

from mlsnake.config.env_config import DEFAULT_CONFIG_PATH, FALLBACK_CONFIG_PATH
from mlsnake.config.train_config import default_food_curve_path, resolve_model_path
from mlsnake.visualization import SnakeTUIViewer


def make_tui_viewer(config: Namespace, num_envs: int) -> SnakeTUIViewer | None:
    """Create optional terminal viewer for single-env runs."""
    if num_envs > 1:
        return None

    viewer = SnakeTUIViewer(config)
    if viewer.enabled:
        print("已启用终端 TUI 观测器：训练过程中将在终端绘制棋盘 + 多通道张量。")
    return viewer


def print_training_header(
    cfg_path: str, config: Namespace, agent: Any, logger: Any, plot_path: str
) -> int:
    """Print startup summary and return num_envs."""
    print("环境创建成功！")
    print(f"已启用自动绘制食物曲线，曲线图将保存至: {plot_path}")
    if getattr(logger, "log_dir", None):
        print(f"TensorBoard 日志目录: {logger.log_dir}")

    algo = str(getattr(config, "algo", "dqn")).lower()
    if algo == "qrdqn":
        print("SnakePerQRDQN (QR-DQN+CVaR) 智能体创建成功！")
    else:
        print("SnakePerDuelingDDQN 智能体创建成功！")

    num_envs = int(getattr(config, "num_envs", 1))
    print(
        f"计算设备: {str(agent.device)} | AMP: {bool(getattr(agent, 'use_amp', False))} "
        f"| 并行环境数: {num_envs}"
    )

    print("开始训练...")
    default_basenames = (os.path.basename(DEFAULT_CONFIG_PATH), FALLBACK_CONFIG_PATH)
    if os.path.basename(cfg_path) not in default_basenames:
        print(f"使用自定义配置文件: {cfg_path}")
    return num_envs


def save_model(agent: Any, cfg_dict: dict[str, Any], script_file: str | None) -> str:
    """Save final checkpoint and return resolved path."""
    model_path = resolve_model_path(cfg_dict, script_file=script_file)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    agent.save_model(model_path)
    return model_path


def plot_final_curves(env: Any, *, script_file: str | None, num_envs: int, plot_path: str) -> None:
    """Render final curve artifacts when single-env mode is used."""
    from mlsnake.config.train_config import resolve_script_path

    if num_envs > 1:
        print(
            "并行环境训练完成：为避免竞争写入，已跳过自动曲线绘制。"
            "可运行 'python analyze_training_results.py logs/snake_dqn' 生成汇总图表。"
        )
        return

    if hasattr(env, "plot_food_curve") and env.plot_food_curve(plot_path):
        print(f"最终食物曲线图已保存至: {plot_path}")

    if hasattr(env, "plot_rewards_curve"):
        rewards_plot = resolve_script_path(script_file, "snake_rewards_final.png")
        env.plot_rewards_curve(rewards_plot)
        print(f"最终食物/奖励(foods per episode)曲线图已保存至: {rewards_plot}")
