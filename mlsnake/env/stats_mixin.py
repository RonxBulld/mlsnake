"""Statistics, plotting, and seeding mixin for Snake environment."""

from __future__ import annotations

import os
import random
import tempfile

import numpy as np


class SnakeStatsMixin:
    """Stats/plotting helpers extracted from ``XuanceSnakeEnv``."""

    def _get_obs(self):
        """Get stacked observation in CHW format (uint8)."""

        return self.frame_stacker.get_stacked_frames()

    def get_reward_stats(self):
        if not self.episode_scores_history:
            return {
                "total_episodes": 0,
                "average_reward": 0.0,
                "best_reward": 0.0,
                "worst_reward": 0.0,
            }
        return {
            "total_episodes": len(self.episode_scores_history),
            "average_reward": float(np.mean(self.episode_scores_history)),
            "best_reward": float(np.max(self.episode_scores_history)),
            "worst_reward": float(np.min(self.episode_scores_history)),
        }

    def plot_rewards_curve(self, filepath: str = "snake_rewards.png"):
        try:
            import matplotlib.pyplot as plt

            if not self.episode_scores_history:
                return None

            rewards = np.asarray(self.episode_scores_history, dtype=float)
            x = np.arange(len(rewards))
            plt.figure()
            plt.plot(x, rewards, label="Foods per Episode", color="#1f77b4", linewidth=1)
            if len(rewards) >= 5:
                window = 5
                kernel = np.ones(window, dtype=float) / window
                ma = np.convolve(rewards, kernel, mode="valid")
                x_ma = np.arange(window - 1, len(rewards))
                plt.plot(x_ma, ma, label="MA(5)", color="#d62728", linewidth=2)
            cumulative_avg = np.cumsum(rewards) / (np.arange(len(rewards)) + 1)
            plt.plot(
                x,
                cumulative_avg,
                color="#2ca02c",
                linestyle="--",
                linewidth=1.5,
                label="Cumulative Avg",
            )
            plt.title("Foods per Episode")
            plt.xlabel("Episode")
            plt.ylabel("Foods")
            plt.legend()
            plt.tight_layout()
            plt.savefig(filepath)
            plt.close()
            return filepath
        except Exception:
            return None

    def plot_food_curve(self, save_path: str = "food_curve.png"):
        """Plot foods-per-episode curve and save atomically."""

        try:
            import matplotlib.pyplot as plt

            font_list = plt.rcParams.get("font.sans-serif", [])
            if not font_list or (isinstance(font_list, list) and len(font_list) == 0):
                chinese_fonts = [
                    "Noto Sans CJK SC",
                    "WenQuanYi Micro Hei",
                    "WenQuanYi Zen Hei",
                    "SimHei",
                    "Microsoft YaHei",
                    "DejaVu Sans",
                ]
                plt.rcParams["font.sans-serif"] = chinese_fonts
                plt.rcParams["axes.unicode_minus"] = False

            if not self.episode_scores_history:
                return False

            scores = np.array(self.episode_scores_history)
            episodes = np.arange(len(scores))

            plt.figure(figsize=(10, 6))
            plt.plot(episodes, scores, "b-", linewidth=1, alpha=0.7, label="Foods per episode")

            if len(scores) >= 1:
                cumulative_avg = np.cumsum(scores) / np.arange(1, len(scores) + 1)
                plt.plot(
                    episodes,
                    cumulative_avg,
                    "r-",
                    linewidth=2,
                    label="Cumulative average",
                )

            plt.xlabel("Episode")
            plt.ylabel("Number of foods eaten")
            plt.title(f"Training progress: Foods per episode (Total {len(scores)} episodes)")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            target_dir = os.path.dirname(os.path.abspath(save_path)) or "."
            os.makedirs(target_dir, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target_dir, suffix=".png", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                plt.savefig(tmp_path, dpi=100)
                os.replace(tmp_path, save_path)
            finally:
                try:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except Exception:
                    pass
            plt.close()
            return True
        except Exception as exc:
            print(f"保存食物曲线图时发生错误: {exc}")
            import traceback

            traceback.print_exc()
            return False

    def seed(self, seed: int):
        try:
            seed_int = int(seed)
        except Exception:
            seed_int = 1
        random.seed(seed_int)
        np.random.seed(seed_int)
        self._seed = seed_int
        return [seed_int]
