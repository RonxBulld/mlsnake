"""Real-time visualization helpers for Snake training.

English: Provides a lightweight dashboard renderer that can be invoked during
training to preview how the current policy behaves.
中文：提供训练过程中可调用的贪吃蛇可视化仪表盘渲染器，用于实时查看策略表现。
"""
from __future__ import annotations

import os
from collections import deque
import sys
from types import SimpleNamespace
from typing import Any, Deque, Dict, Optional

import numpy as np
import torch

import matplotlib

# 强制使用无界面的 Agg 后端，避免服务器/集群环境依赖 GUI。
if matplotlib.get_backend().lower() != "agg":  # pragma: no cover - backend detection
    matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

plt.style.use("dark_background")

try:  # pragma: no cover - optional dependency fallback
    import imageio.v2 as imageio
except Exception:  # pragma: no cover - imageio absence
    imageio = None

from xuancesnakeenv import XuanceSnakeEnv


class SnakeTrainingVisualizer:
    """Render short preview clips of the agent for monitoring.

    English: Spins up a dedicated Snake env (rgb array mode) and, at configured
    episode intervals, runs a greedy rollout to produce dashboard-ready frames.
    中文：创建独立的贪吃蛇环境（rgb_array 模式），按设定的 episode 间隔运行贪心策略，
    输出带统计信息的预览帧，便于训练过程中观测策略动态。
    """

    def __init__(
        self,
        env_config: Any,
        logger: Any = None,
        env_class: type[XuanceSnakeEnv] = XuanceSnakeEnv,
    ) -> None:
        self.logger = logger
        self.enabled = bool(getattr(env_config, "enable_training_visualizer", False))
        self.interval = int(getattr(env_config, "visualizer_interval_episodes", 200))
        self.max_preview_steps = int(getattr(env_config, "visualizer_max_steps", 180))
        self.preview_seed = int(
            getattr(
                env_config,
                "visualizer_eval_seed",
                getattr(env_config, "env_seed", getattr(env_config, "seed", 1)) + 901,
            )
        )
        self.fps = int(getattr(env_config, "visualizer_fps", 12))
        self.save_dir = os.path.abspath(
            getattr(env_config, "visualizer_output_dir", "./logs/snake_dqn/previews/")
        )
        self.keep_last = int(getattr(env_config, "visualizer_keep_last", 5))
        self.history_size = int(getattr(env_config, "visualizer_history_size", 120))
        self.history: Deque[Dict[str, Any]] = deque(maxlen=max(4, self.history_size))
        self.save_gif = bool(getattr(env_config, "visualizer_save_gif", True))
        if self.save_gif and imageio is None:
            print("[Visualizer] imageio 未安装，GIF 保存已禁用。")
            self.save_gif = False
        self.log_to_tensorboard = bool(getattr(env_config, "visualizer_log_to_tensorboard", True))
        self.figsize = (
            float(getattr(env_config, "visualizer_fig_width", 11.0)),
            float(getattr(env_config, "visualizer_fig_height", 6.0)),
        )
        self.dpi = int(getattr(env_config, "visualizer_dpi", 110))

        self.env_class = env_class
        self.preview_env: Optional[XuanceSnakeEnv] = None
        if self.enabled:
            os.makedirs(self.save_dir, exist_ok=True)
            self.preview_env = self._build_preview_env(env_config)

    # ------------------------------------------------------------------
    def maybe_visualize(self, agent: Any, stats: Dict[str, Any]) -> None:
        """Conditionally run the preview pipeline."""
        if not self.enabled or self.preview_env is None:
            return
        if str(stats.get("event", "")) != "episode_end":
            return
        episode = int(stats.get("episode", 0))
        if episode <= 0:
            return
        if self.interval > 0 and (episode % self.interval) != 0:
            return

        self._update_history(stats)

        try:
            frames = self._run_preview(agent, stats)
        except Exception as exc:  # pragma: no cover - defensive logging
            print(f"[Visualizer] 生成预览失败: {exc}")
            return

        if not frames:
            return

        self._export(frames, stats)

    def close(self) -> None:
        if self.preview_env is not None:
            try:
                self.preview_env.close()
            except Exception:
                pass
            self.preview_env = None

    # ------------------------------------------------------------------
    def _build_preview_env(self, env_config: Any) -> XuanceSnakeEnv:
        cfg_dict = self._config_to_dict(env_config)
        cfg_dict.update(
            {
                "render": False,
                "render_mode": "rgb_array",
                "auto_plot_food_curve": False,
                "num_envs": 1,
                "env_seed": self.preview_seed,
            }
        )
        namespace = SimpleNamespace(**cfg_dict)
        env = self.env_class(namespace)
        env.render_mode = "rgb_array"
        return env

    @staticmethod
    def _config_to_dict(config: Any) -> Dict[str, Any]:
        if isinstance(config, dict):
            return dict(config)
        if hasattr(config, "__dict__"):
            return dict(config.__dict__)
        raise TypeError("env_config 必须是 dict 或具有 __dict__ 的对象")

    def _update_history(self, stats: Dict[str, Any]) -> None:
        entry = {
            "episode": int(stats.get("episode", 0)),
            "foods": int(stats.get("foods_this_ep", 0)),
            "return": float(stats.get("ep_return", 0.0)),
            "length": int(stats.get("ep_len", 0)),
        }
        self.history.append(entry)

    def _run_preview(self, agent: Any, stats: Dict[str, Any]) -> list[np.ndarray]:
        env = self.preview_env
        if env is None:
            return []
        obs, _ = env.reset()
        frames: list[np.ndarray] = []
        done = False
        step = 0
        was_training = getattr(getattr(agent, "online", None), "training", True)
        if hasattr(agent, "online") and hasattr(agent.online, "eval"):
            agent.online.eval()
        try:
            while not done and step < self.max_preview_steps:
                action = self._greedy_action(agent, obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                obs = next_obs
                draw = env.render()
                if draw is not None:
                    frame = self._compose_dashboard(
                        draw,
                        stats=stats,
                        preview_step=step + 1,
                        preview_score=int(info.get("score", getattr(env, "score", 0))),
                        reward=float(reward),
                        reason=info.get("reason", None),
                    )
                    frames.append(frame)
                done = bool(terminated or truncated)
                step += 1
        finally:
            if hasattr(agent, "online") and hasattr(agent.online, "train"):
                agent.online.train(was_training)
        return frames

    @staticmethod
    def _greedy_action(agent: Any, obs: np.ndarray) -> int:
        net = getattr(agent, "online", None)
        device = getattr(agent, "device", torch.device("cpu"))
        if net is None:
            raise AttributeError("Agent 缺少 online 网络，无法可视化。")
        with torch.no_grad():
            x = torch.as_tensor(obs, device=device)
            if x.ndim == 3:
                x = x.unsqueeze(0)
            q = net(x)
            return int(q.argmax(dim=1).item())

    def _compose_dashboard(
        self,
        board_frame: np.ndarray,
        stats: Dict[str, Any],
        preview_step: int,
        preview_score: int,
        reward: float,
        reason: Optional[str],
    ) -> np.ndarray:
        fig = plt.figure(figsize=self.figsize, dpi=self.dpi)
        fig.patch.set_facecolor("#0b0f13")
        gs = fig.add_gridspec(
            2,
            2,
            width_ratios=[2.4, 1.0],
            height_ratios=[3.0, 1.2],
            wspace=0.05,
            hspace=0.1,
        )

        ax_board = fig.add_subplot(gs[:, 0])
        ax_board.imshow(board_frame)
        ax_board.set_xticks([])
        ax_board.set_yticks([])
        ep = int(stats.get("episode", 0))
        ax_board.set_title(
            f"Preview Episode {ep} | Step {preview_step}",
            fontsize=13,
            color="#f4f4f4",
            pad=10,
        )

        ax_text = fig.add_subplot(gs[0, 1])
        ax_text.axis("off")
        reason_str = str(reason) if reason not in (None, "") else "running"
        info_lines = [
            f"Global step: {int(stats.get('global_step', 0))}",
            f"ε (explore): {float(stats.get('epsilon', 0.0)):.3f}",
            f"Train foods: {int(stats.get('foods_this_ep', 0))}",
            f"Train return: {float(stats.get('ep_return', 0.0)):.2f}",
            f"Preview score: {preview_score}",
            f"Preview reward: {reward:+.3f}",
            f"Preview status: {reason_str}",
        ]
        for idx, line in enumerate(info_lines):
            ax_text.text(
                0.02,
                0.96 - idx * 0.13,
                line,
                fontsize=11,
                color="#f5f5f5",
                transform=ax_text.transAxes,
            )

        ax_hist = fig.add_subplot(gs[1, 1])
        self._plot_history(ax_hist)

        fig.canvas.draw()
        width, height = fig.canvas.get_width_height()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        image = image.reshape(height, width, 3)
        plt.close(fig)
        return image

    def _plot_history(self, ax):
        if not self.history:
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "History unavailable",
                ha="center",
                va="center",
                color="#bbbbbb",
                fontsize=10,
                transform=ax.transAxes,
            )
            return

        episodes = [entry["episode"] for entry in self.history]
        foods = [entry["foods"] for entry in self.history]
        ax.plot(episodes, foods, color="#00c896", linewidth=1.8, marker="o", markersize=3)
        ax.fill_between(episodes, foods, color="#00c896", alpha=0.18)
        ax.set_title("Foods per Episode (recent)", color="#f5f5f5", fontsize=10)
        ax.set_xlabel("Episode", color="#bbbbbb", fontsize=9)
        ax.set_ylabel("Foods", color="#bbbbbb", fontsize=9)
        ax.tick_params(axis="x", colors="#bbbbbb", labelsize=8)
        ax.tick_params(axis="y", colors="#bbbbbb", labelsize=8)
        ax.grid(True, alpha=0.25, color="#555555")

    def _export(self, frames: list[np.ndarray], stats: Dict[str, Any]) -> None:
        arr = np.stack(frames, axis=0)
        global_step = int(stats.get("global_step", 0))
        ep = int(stats.get("episode", 0))

        if self.log_to_tensorboard and hasattr(self.logger, "add_video"):
            try:
                video_tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).float().div(255.0)
                self.logger.add_video(
                    "preview/snake_episode",
                    video_tensor,
                    global_step,
                    fps=self.fps,
                )
            except Exception:  # pragma: no cover - TB optional
                pass

        if self.save_gif and imageio is not None:
            fname = os.path.join(self.save_dir, f"snake_preview_ep{ep:06d}_step{global_step:09d}.gif")
            try:
                imageio.mimsave(fname, arr, duration=1.0 / max(1, self.fps))
                self._prune_old_files()
            except Exception as exc:  # pragma: no cover - disk errors
                print(f"[Visualizer] GIF 保存失败: {exc}")

    def _prune_old_files(self) -> None:
        if self.keep_last <= 0:
            return
        try:
            entries = [
                (os.path.join(self.save_dir, name), os.path.getmtime(os.path.join(self.save_dir, name)))
                for name in os.listdir(self.save_dir)
                if name.endswith(".gif")
            ]
        except Exception:
            return
        entries.sort(key=lambda item: item[1])
        if len(entries) <= self.keep_last:
            return
        for path, _ in entries[:-self.keep_last]:
            try:
                os.remove(path)
            except Exception:
                pass


class SnakeTUIViewer:
    """Lightweight terminal UI viewer for live training.

    English: Renders the current board (walls, head, body, food) on the left
    and the latest 4-channel tensor (empty/body/head/food) on the right, using
    plain-text output in the terminal.
    中文：在终端中实时绘制棋盘（墙、蛇头、蛇身、食物）以及最新 4 通道
    观测张量（空地/蛇身/蛇头/食物），用于低开销的在线调试。"""

    def __init__(self, env_config: Any) -> None:
        enabled_flag = getattr(env_config, "tui_enable", False)
        self.enabled: bool = bool(enabled_flag)
        self.update_interval: int = int(getattr(env_config, "tui_update_interval_steps", 0))
        self._last_render_step: int = -1
        self._warned_not_tty: bool = False

        # 如果不是交互式终端，自动禁用 TUI 以避免污染日志
        if self.enabled and not sys.stdout.isatty():
            print("[TUIViewer] stdout 不是交互式终端，已自动禁用 TUI 观测器。")
            self.enabled = False

    # ------------------------------------------------------------------
    def maybe_render(self, env: XuanceSnakeEnv, stats: Dict[str, Any]) -> None:
        """Conditionally render a TUI snapshot based on training stats."""

        if not self.enabled:
            return
        if env is None or getattr(env, "state", None) is None:
            return

        step = int(stats.get("global_step", 0))
        event = str(stats.get("event", ""))

        if self.update_interval > 0 and event == "step":
            if self._last_render_step >= 0 and (step - self._last_render_step) < self.update_interval:
                return

        self._last_render_step = step
        try:
            self._render_snapshot(env, stats)
        except Exception:
            # TUI 是调试工具，异常时静默降级并彻底关闭，避免持续报错
            if not self._warned_not_tty:
                # 只在第一次异常时提示一次
                print("[TUIViewer] 渲染失败，已禁用 TUI 观测器（不影响训练）")
                self._warned_not_tty = True
            self.enabled = False

    # ------------------------------------------------------------------
    def _render_snapshot(self, env: XuanceSnakeEnv, stats: Dict[str, Any]) -> None:
        width = int(getattr(env, "width", 0))
        height = int(getattr(env, "height", 0))
        state = env.state
        if state is None or width <= 0 or height <= 0:
            return

        # --- 左侧：字符棋盘（墙/蛇身/蛇头/食物） ---
        # 预先构造蛇身集合，避免在双层循环中重复遍历
        body_points = list(getattr(state, "snake_body", []) or [])
        body_rest = body_points[1:] if len(body_points) > 1 else []
        body_set = {(p.x, p.y) for p in body_rest}
        head = getattr(state, "head", None)
        head_xy = (head.x, head.y) if head is not None else None
        food = getattr(state, "food", None)
        food_xy = (food.x, food.y) if food is not None else None

        walls_extra = getattr(state, "walls", ()) or ()
        walls_set = set()
        for wp in walls_extra:
            try:
                x = int(getattr(wp, "x", wp[0]))
                y = int(getattr(wp, "y", wp[1]))
                walls_set.add((x, y))
            except Exception:
                continue

        board_lines = []
        for y in range(height):
            row_chars = []
            for x in range(width):
                if x == 0 or x == width - 1 or y == 0 or y == height - 1 or (x, y) in walls_set:
                    ch = "#"  # 墙
                elif head_xy is not None and (x, y) == head_xy:
                    ch = "@"  # 蛇头
                elif (x, y) in body_set:
                    ch = "o"  # 蛇身
                elif food_xy is not None and (x, y) == food_xy:
                    ch = "*"  # 食物
                else:
                    ch = "."  # 空地
                row_chars.append(ch)
            board_lines.append("".join(row_chars))

        # --- 右侧：最新 4 通道张量（0/1） ---
        try:
            frame_chw = env.get_single_frame()
        except Exception:
            frame_chw = None

        tensor_lines = ["" for _ in range(height)]
        if frame_chw is not None and frame_chw.ndim == 3 and frame_chw.shape[0] >= 4:
            grid_bits = (frame_chw[:4] > 0).astype(int)
            for y in range(height):
                cells = []
                for x in range(width):
                    bits = "".join(str(int(grid_bits[c, y, x])) for c in range(4))
                    cells.append(bits)
                tensor_lines[y] = " ".join(cells)

        # --- 头部统计信息 ---
        step = int(stats.get("global_step", 0))
        tot = int(stats.get("total_steps", 0) or 0)
        ep = int(stats.get("episode", 0))
        eps = float(stats.get("epsilon", 0.0) or 0.0)
        foods = int(stats.get("foods_this_ep", 0))
        ep_len = int(stats.get("ep_len", 0))
        ep_ret = float(stats.get("ep_return", 0.0) or 0.0)
        last_loss = float(stats.get("last_td_loss", float("nan")))
        sps = float(stats.get("sps", float("nan")))
        eta_sec = float(stats.get("eta_sec", 0.0) or 0.0)

        pct = 0.0
        if tot > 0:
            pct = 100.0 * float(step) / float(tot)

        header_lines = []
        header_lines.append(
            f"Snake TUI Viewer | step {step}/{tot} ({pct:5.1f}%) | episode {ep} | eps={eps:.3f}"
        )
        header_lines.append(
            f"foods_this_ep={foods} | ep_len={ep_len} | ep_return={ep_ret:.2f} | td_loss={last_loss:.4f} | sps={sps:.0f} | eta={int(eta_sec)}s"
        )

        # --- 输出到终端（清屏 + 重绘） ---
        out = sys.stdout
        # 将光标移至左上角并清除屏幕内容
        out.write("\x1b[H\x1b[2J")
        for line in header_lines:
            out.write(line + "\n")

        # 下划线分隔
        max_right = max((len(t) for t in tensor_lines), default=0)
        sep_width = max(width + 4 + max_right, len(header_lines[0]))
        out.write("-" * sep_width + "\n")

        for y in range(height):
            left = board_lines[y]
            right = tensor_lines[y]
            if right:
                out.write(f"{left}  |  {right}\n")
            else:
                out.write(left + "\n")

        out.flush()
__all__ = ["SnakeTrainingVisualizer", "SnakeTUIViewer"]
