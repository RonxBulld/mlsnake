"""Preview dashboard renderer for Snake training."""

from __future__ import annotations

import os
from collections import deque
from types import SimpleNamespace
from typing import Any, Deque, Dict, Optional

import matplotlib
import numpy as np
import torch

# Use Agg backend for server/headless environments.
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
    """Render short preview clips of the agent for monitoring."""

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
                video_tensor = (
                    torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).float().div(255.0)
                )
                self.logger.add_video(
                    "preview/snake_episode",
                    video_tensor,
                    global_step,
                    fps=self.fps,
                )
            except Exception:  # pragma: no cover - TB optional
                pass

        if self.save_gif and imageio is not None:
            fname = os.path.join(
                self.save_dir, f"snake_preview_ep{ep:06d}_step{global_step:09d}.gif"
            )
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
