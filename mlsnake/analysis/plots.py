"""Visualization generation for training analysis."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from .stats import (
    analyze_early_late_split,
    analyze_max_score_trend,
    analyze_volatility,
    select_key_series,
)

# Keep headless-safe backend regardless execution context.
matplotlib.use("Agg")


def generate_visualizations(
    metrics: Dict[str, List[Tuple[float, float]]],
    output_dir: str,
    config_path: Optional[str] = None,
):
    """Generate visualization PNG with multi-panel diagnostics."""

    _ = config_path  # reserved for future per-config plotting variants
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial Unicode MS", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    selected = select_key_series(metrics)
    episode_rewards = selected["episode_rewards"]
    episode_steps = selected["episode_steps"]
    episode_foods = selected["episode_foods"]
    end_reason_series = selected["end_reason_series"]  # type: ignore[assignment]

    fig = plt.figure(figsize=(20, 14))

    if episode_rewards:
        ax1 = plt.subplot(3, 3, 1)
        steps, rewards = zip(*episode_rewards)
        steps = np.array(steps)
        rewards = np.array(rewards)

        split_idx = int(len(rewards) * 0.2)
        split_step = steps[split_idx] if len(steps) > split_idx else steps[-1]
        ax1.axvline(
            split_step,
            color="orange",
            linestyle="--",
            linewidth=2,
            alpha=0.7,
            label="20% Split",
        )
        ax1.plot(steps, rewards, "b-", alpha=0.3, linewidth=0.5, label="Raw Rewards")

        if len(rewards) >= 10:
            window = min(100, len(rewards) // 10)
            kernel = np.ones(window) / window
            ma = np.convolve(rewards, kernel, mode="valid")
            ma_steps = steps[window - 1 :]
            ax1.plot(ma_steps, ma, "r-", linewidth=2, label=f"MA({window})")

        cumulative_avg = np.cumsum(rewards) / np.arange(1, len(rewards) + 1)
        ax1.plot(steps, cumulative_avg, "g--", linewidth=1.5, label="Cumulative Avg")

        early_mean = np.mean(rewards[:split_idx])
        late_mean = np.mean(rewards[split_idx:])
        ax1.axhline(
            early_mean,
            color="orange",
            linestyle=":",
            alpha=0.5,
            label=f"Early 20% Mean: {early_mean:.2f}",
        )
        ax1.axhline(
            late_mean,
            color="purple",
            linestyle=":",
            alpha=0.5,
            label=f"Late 80% Mean: {late_mean:.2f}",
        )

        ax1.set_xlabel("Step")
        ax1.set_ylabel("Reward")
        ax1.set_title("Episode Rewards (with 20%/80% Split)")
        ax1.legend(fontsize=7)
        ax1.grid(True, alpha=0.3)

    if episode_steps:
        ax2 = plt.subplot(3, 3, 2)
        steps_data, step_values = zip(*episode_steps)
        steps_data = np.array(steps_data)
        step_values = np.array(step_values)

        ax2.plot(steps_data, step_values, "b-", alpha=0.3, linewidth=0.5, label="Raw Steps")
        if len(step_values) >= 10:
            window = min(100, len(step_values) // 10)
            kernel = np.ones(window) / window
            ma = np.convolve(step_values, kernel, mode="valid")
            ma_steps = steps_data[window - 1 :]
            ax2.plot(ma_steps, ma, "r-", linewidth=2, label=f"MA({window})")

        ax2.set_xlabel("Step")
        ax2.set_ylabel("Episode Steps")
        ax2.set_title("Episode Steps")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    if episode_foods:
        ax2b = plt.subplot(3, 3, 5)
        f_steps, foods_vals = zip(*episode_foods)
        f_steps = np.array(f_steps)
        foods_vals = np.array(foods_vals)
        ax2b.plot(
            f_steps,
            foods_vals,
            color="#1f77b4",
            alpha=0.4,
            linewidth=0.8,
            label="Foods per Episode",
        )
        if len(foods_vals) >= 10:
            window = min(100, max(10, len(foods_vals) // 20))
            kernel = np.ones(window) / window
            ma = np.convolve(foods_vals, kernel, mode="valid")
            ax2b.plot(f_steps[window - 1 :], ma, color="#d62728", linewidth=2, label=f"MA({window})")
        cum_avg = np.cumsum(foods_vals) / np.arange(1, len(foods_vals) + 1)
        ax2b.plot(
            f_steps,
            cum_avg,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.2,
            label="Cumulative Avg",
        )
        ax2b.set_xlabel("Global Step")
        ax2b.set_ylabel("Foods")
        ax2b.set_title("Foods per Episode (by global step)")
        ax2b.legend(fontsize=8)
        ax2b.grid(True, alpha=0.3)

    if episode_rewards:
        ax3 = plt.subplot(3, 3, 3)
        _, rewards = zip(*episode_rewards)
        rewards = np.array(rewards)
        max_trend = analyze_max_score_trend(list(rewards))
        if max_trend:
            ax3.plot(
                max_trend["episodes"],
                max_trend["max_scores"],
                "g-",
                linewidth=2,
                marker="o",
                markersize=4,
                label="Rolling Max Score",
            )
            if len(max_trend["max_scores"]) >= 2:
                pivot = len(max_trend["max_scores"]) // 2
                early_max = max_trend["max_scores"][:pivot]
                late_max = max_trend["max_scores"][pivot:]
                if len(early_max) > 0 and len(late_max) > 0:
                    early_slope = (
                        (early_max[-1] - early_max[0]) / (len(early_max) - 1)
                        if len(early_max) > 1
                        else 0
                    )
                    late_slope = (
                        (late_max[-1] - late_max[0]) / (len(late_max) - 1)
                        if len(late_max) > 1
                        else 0
                    )
                    ax3.text(
                        0.05,
                        0.95,
                        f"Early slope: {early_slope:.4f}\nLate slope: {late_slope:.4f}",
                        transform=ax3.transAxes,
                        verticalalignment="top",
                        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
                    )

        ax3.set_xlabel("Episode")
        ax3.set_ylabel("Max Score")
        ax3.set_title("Maximum Score Trend")
        ax3.legend()
        ax3.grid(True, alpha=0.3)

    if episode_rewards:
        ax4 = plt.subplot(3, 3, 4)
        _, rewards = zip(*episode_rewards)
        rewards = np.array(rewards)
        ax4.hist(rewards, bins=50, alpha=0.7, edgecolor="black")
        ax4.axvline(
            np.mean(rewards),
            color="r",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {np.mean(rewards):.2f}",
        )
        ax4.axvline(
            np.median(rewards),
            color="g",
            linestyle="--",
            linewidth=2,
            label=f"Median: {np.median(rewards):.2f}",
        )
        ax4.set_xlabel("Reward")
        ax4.set_ylabel("Frequency")
        ax4.set_title("Reward Distribution")
        ax4.legend()
        ax4.grid(True, alpha=0.3)

    if episode_rewards:
        target_slot = 8 if episode_foods else 5
        ax5 = plt.subplot(3, 3, target_slot)
        _, rewards = zip(*episode_rewards)
        rewards = np.array(rewards)
        volatility = analyze_volatility(list(rewards))
        if volatility:
            ax5_twin = ax5.twinx()
            ax5.plot(volatility["episodes"], volatility["rolling_std"], "r-", linewidth=2, label="Rolling Std")
            ax5_twin.plot(
                volatility["episodes"],
                volatility["rolling_cv"],
                "b--",
                linewidth=2,
                label="Coefficient of Variation",
            )
            ax5.set_xlabel("Episode")
            ax5.set_ylabel("Rolling Std", color="r")
            ax5_twin.set_ylabel("Coefficient of Variation", color="b")
            ax5.set_title("Reward Volatility Analysis")
            ax5.tick_params(axis="y", labelcolor="r")
            ax5_twin.tick_params(axis="y", labelcolor="b")
            ax5.legend(loc="upper left")
            ax5_twin.legend(loc="upper right")
            ax5.grid(True, alpha=0.3)

    if episode_steps:
        ax6 = plt.subplot(3, 3, 6)
        _, step_values = zip(*episode_steps)
        step_values = np.array(step_values)
        ax6.hist(step_values, bins=50, alpha=0.7, edgecolor="black", color="orange")
        ax6.axvline(
            np.mean(step_values),
            color="r",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {np.mean(step_values):.2f}",
        )
        ax6.axvline(
            np.median(step_values),
            color="g",
            linestyle="--",
            linewidth=2,
            label=f"Median: {np.median(step_values):.2f}",
        )
        ax6.set_xlabel("Steps")
        ax6.set_ylabel("Frequency")
        ax6.set_title("Steps Distribution")
        ax6.legend()
        ax6.grid(True, alpha=0.3)

    if end_reason_series:
        ax7 = plt.subplot(3, 3, 7)
        all_steps = sorted(
            {int(s) for series in end_reason_series.values() for (s, _) in series}
        )
        reasons = sorted(end_reason_series.keys())
        values_matrix = []
        for reason in reasons:
            series = dict((int(s), float(v)) for (s, v) in end_reason_series[reason])
            values_matrix.append([series.get(step, 0.0) for step in all_steps])
        values_matrix = np.array(values_matrix)

        color_map = {
            "hit_wall": "#ff7f0e",
            "hit_self": "#1f77b4",
            "starvation": "#2ca02c",
            "time_limit": "#9467bd",
            "unknown": "#7f7f7f",
        }
        colors = [color_map.get(r, None) for r in reasons]
        ax7.stackplot(all_steps, *values_matrix, labels=reasons, colors=colors)
        ax7.set_xlabel("Episode (window end)")
        ax7.set_ylabel("Count per window")
        ax7.set_title("End Reasons per Window (stacked)")
        ax7.legend(fontsize=8, loc="upper left")
        ax7.grid(True, alpha=0.3)

    if (not episode_foods) and episode_rewards and len(episode_rewards) > 50:
        ax8 = plt.subplot(3, 3, 8)
        _, rewards = zip(*episode_rewards)
        rewards = np.array(rewards)
        split_analysis = analyze_early_late_split(list(rewards), 0.2)
        if split_analysis:
            categories = ["Mean", "Max", "Std"]
            early_values = [
                split_analysis["early_mean"],
                split_analysis["early_max"],
                split_analysis["early_std"],
            ]
            late_values = [
                split_analysis["late_mean"],
                split_analysis["late_max"],
                split_analysis["late_std"],
            ]
            x = np.arange(len(categories))
            width = 0.35
            ax8.bar(
                x - width / 2,
                early_values,
                width,
                label="Early 20%",
                alpha=0.7,
                color="orange",
            )
            ax8.bar(
                x + width / 2,
                late_values,
                width,
                label="Late 80%",
                alpha=0.7,
                color="purple",
            )
            ax8.set_xlabel("Metric")
            ax8.set_ylabel("Value")
            ax8.set_title("Early 20% vs Late 80% Comparison")
            ax8.set_xticks(x)
            ax8.set_xticklabels(categories)
            ax8.legend()
            ax8.grid(True, alpha=0.3, axis="y")

    ax9 = plt.subplot(3, 3, 9)
    ax9.axis("off")
    metric_info = []
    for tag, values in sorted(metrics.items()):
        if values:
            _, vals = zip(*values)
            mean_val = np.mean(vals)
            metric_info.append(f"{tag}: {mean_val:.4f} (n={len(values)})")

    if metric_info:
        ax9.text(
            0.1,
            0.9,
            "\n".join(metric_info[:15]),
            transform=ax9.transAxes,
            fontsize=9,
            verticalalignment="top",
            family="monospace",
        )
        ax9.set_title("Available Metrics Summary")

    plt.tight_layout()
    output_path = os.path.join(output_dir, "training_metrics_plots.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"可视化图表已保存至: {output_path}")
    return output_path
