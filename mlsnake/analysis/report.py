"""Markdown report generator for training analysis."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from mlsnake.config.env_config import load_config

from .stats import (
    analyze_early_late_split,
    analyze_max_score_trend,
    analyze_trend,
    analyze_volatility,
    calculate_statistics,
    select_key_series,
)


def _append_config_summary(lines: list[str], config_path: Optional[str]) -> None:
    lines.append("## 1. 训练配置摘要\n")
    if config_path is None:
        lines.append("*未提供本次运行对应的 YAML 配置文件；为避免误报，配置摘要已省略。可通过 `--config <path>` 显式提供。*\n")
        return
    if config_path and os.path.exists(config_path):
        try:
            config = load_config(config_path)
            lines.append("| 配置项 | 值 |\n")
            lines.append("|--------|-----|\n")
            key_configs = [
                ("算法", config.agent.algo),
                ("学习率", config.agent.learning_rate),
                ("折扣因子", config.agent.gamma),
                ("批次大小", config.agent.batch_size),
                ("缓冲区大小", config.agent.buffer_size),
                ("总训练步数", config.agent.running_steps),
                ("ε-贪心起始值", config.agent.start_greedy),
                ("ε-贪心结束值", config.agent.end_greedy),
                ("ε衰减步数", config.agent.decay_step_greedy),
            ]
            for label, value in key_configs:
                lines.append(f"| {label} | {value} |\n")
        except Exception as exc:
            lines.append(f"*读取配置文件时出错: {exc}*\n")
    else:
        lines.append(f"*配置文件未找到: {config_path}*\n")


def _append_end_reason_summary(
    lines: list[str], end_reason_series: Dict[str, List[Tuple[float, float]]]
) -> None:
    if not end_reason_series:
        return
    lines.append("\n### 2.4 停止原因统计（窗口聚合，TensorBoard: window/end_reasons/*）\n")
    totals = {}
    for reason, series in end_reason_series.items():
        totals[reason] = float(np.sum([v for (_, v) in series]))
    grand_total = max(1.0, float(np.sum(list(totals.values()))))
    lines.append("| 原因 | 总次数 | 占比(%) |\n")
    lines.append("|------|-------:|-------:|\n")
    for reason, total in sorted(totals.items(), key=lambda x: -x[1]):
        pct = 100.0 * total / grand_total
        zh = {
            "hit_wall": "撞墙",
            "hit_self": "撞身体",
            "starvation": "长时间未进食",
            "time_limit": "时间上限",
            "unknown": "其他",
        }.get(reason, reason)
        lines.append(f"| {zh} | {int(total)} | {pct:.2f}% |\n")
    top_reason = max(totals.items(), key=lambda x: x[1])[0] if totals else "N/A"
    lines.append(f"\n- 主要停止原因: **{top_reason}**\n")


def _append_performance_and_diagnostics(lines: list[str], rewards: np.ndarray) -> None:
    mean_reward = np.mean(rewards)
    max_reward = np.max(rewards)
    final_reward = np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards)

    lines.append("### 4.1 整体表现\n")
    lines.append(f"- **平均奖励**: {mean_reward:.4f}\n")
    lines.append(f"- **最高奖励**: {max_reward:.4f}\n")
    lines.append(f"- **最近100个episode平均奖励**: {final_reward:.4f}\n")
    if mean_reward > 0:
        lines.append("- **评估**: 模型能够获得正奖励，表现良好\n")
    else:
        lines.append("- **评估**: 模型平均奖励为负，可能需要调整奖励函数或训练参数\n")

    if final_reward > mean_reward * 1.1:
        lines.append("- **趋势**: 模型在训练后期表现明显提升，训练有效\n")
    elif final_reward < mean_reward * 0.9:
        lines.append("- **趋势**: 模型在训练后期表现下降，可能存在过拟合或训练不稳定\n")
    else:
        lines.append("- **趋势**: 模型表现相对稳定\n")

    lines.append("\n### 4.2 前20% vs 后80% 详细分析\n")
    split_analysis = analyze_early_late_split(list(rewards), 0.2)
    if split_analysis:
        lines.append("| 指标 | 前20% | 后80% | 差异 |\n")
        lines.append("|------|-------|-------|------|\n")
        lines.append(
            f"| Episode数 | {split_analysis['early_count']} | {split_analysis['late_count']} | - |\n"
        )
        lines.append(
            f"| 平均奖励 | {split_analysis['early_mean']:.4f} | {split_analysis['late_mean']:.4f} | {split_analysis['improvement_mean']:.4f} |\n"
        )
        lines.append(
            f"| 最高奖励 | {split_analysis['early_max']:.4f} | {split_analysis['late_max']:.4f} | {split_analysis['improvement_max']:.4f} |\n"
        )
        lines.append(
            f"| 标准差 | {split_analysis['early_std']:.4f} | {split_analysis['late_std']:.4f} | {split_analysis['late_std'] - split_analysis['early_std']:.4f} |\n"
        )
        lines.append(
            f"| 变异系数 | {split_analysis['early_cv']:.4f} | {split_analysis['late_cv']:.4f} | {split_analysis['late_cv'] - split_analysis['early_cv']:.4f} |\n"
        )

        early_mean = split_analysis["early_mean"]
        early_to_late_ratio = (split_analysis["late_mean"] - early_mean) / (abs(early_mean) + 1e-8)
        lines.append("\n#### 问题诊断\n")
        if early_mean < 0 and early_to_late_ratio < 5.0:
            lines.append(
                "⚠️ **前20%得分上升过慢**: 早期平均奖励为负且提升幅度有限，说明模型学习速度较慢\n"
            )
        elif early_mean >= 0 and early_to_late_ratio < 2.0:
            lines.append("⚠️ **前20%得分上升过慢**: 虽然早期奖励为正，但提升幅度较小\n")
        else:
            lines.append("✅ **前20%得分上升**: 表现正常\n")

    lines.append("\n### 4.3 最高得分趋势分析\n")
    max_trend = analyze_max_score_trend(list(rewards))
    if max_trend and len(max_trend["max_scores"]) >= 4:
        early_max_scores = max_trend["max_scores"][: len(max_trend["max_scores"]) // 2]
        late_max_scores = max_trend["max_scores"][len(max_trend["max_scores"]) // 2 :]
        if len(early_max_scores) > 1 and len(late_max_scores) > 1:
            early_slope = (early_max_scores[-1] - early_max_scores[0]) / (len(early_max_scores) - 1)
            late_slope = (late_max_scores[-1] - late_max_scores[0]) / (len(late_max_scores) - 1)
            lines.append(f"- **早期最高得分提升速度**: {early_slope:.4f} per window\n")
            lines.append(f"- **后期最高得分提升速度**: {late_slope:.4f} per window\n")
            lines.append(f"- **速度比**: {late_slope / (abs(early_slope) + 1e-8):.2f}x\n")
            if late_slope < early_slope * 0.5:
                lines.append(
                    "⚠️ **后80%最高得分提升放缓**: 后期最高得分提升速度明显低于早期，可能存在性能瓶颈\n"
                )
            elif late_slope < 0.01:
                lines.append(
                    "⚠️ **后80%最高得分提升停滞**: 后期最高得分几乎不再提升，模型可能已达到当前配置下的性能上限\n"
                )
            else:
                lines.append("✅ **最高得分持续提升**: 表现正常\n")

    lines.append("\n### 4.4 波动性分析\n")
    volatility = analyze_volatility(list(rewards))
    if volatility:
        overall_cv = np.std(rewards) / (abs(np.mean(rewards)) + 1e-8)
        avg_cv = np.mean(volatility["rolling_cv"])
        max_cv = np.max(volatility["rolling_cv"])
        lines.append(f"- **整体变异系数**: {overall_cv:.4f}\n")
        lines.append(f"- **平均滚动变异系数**: {avg_cv:.4f}\n")
        lines.append(f"- **最大滚动变异系数**: {max_cv:.4f}\n")
        if overall_cv > 1.0:
            lines.append(
                "⚠️ **得分波动巨大**: 变异系数 > 1.0，说明奖励的标准差大于均值，训练非常不稳定\n"
            )
        elif overall_cv > 0.5:
            lines.append("⚠️ **得分波动较大**: 变异系数 > 0.5，训练稳定性有待提升\n")
        else:
            lines.append("✅ **得分波动**: 在可接受范围内\n")


def _append_suggestions(lines: list[str], rewards: np.ndarray, config: Optional[dict] = None) -> None:
    lines.append("\n## 5. 改进建议\n")
    std_reward = np.std(rewards)
    mean_reward = np.mean(rewards)
    cv = std_reward / (abs(mean_reward) + 1e-8)
    cfg = config or {}
    target_update_type = str(cfg.get("target_update_type", "soft")).lower()
    start_greedy = float(cfg.get("start_greedy", 1.0))
    decay_step_greedy = int(cfg.get("decay_step_greedy", 50_000))
    gamma = float(cfg.get("gamma", 0.99))
    target_tau = float(cfg.get("target_tau", 0.0015))
    sync_frequency = int(cfg.get("sync_frequency", 500))
    batch_size = int(cfg.get("batch_size", 256))
    grad_clip_norm = float(cfg.get("grad_clip_norm", 0.3))
    buffer_size = int(cfg.get("buffer_size", 50_000))

    split_analysis = analyze_early_late_split(list(rewards), 0.2)
    max_trend = analyze_max_score_trend(list(rewards))
    suggestions: list[str] = []

    if split_analysis:
        early_mean = split_analysis["early_mean"]
        early_to_late_ratio = (split_analysis["late_mean"] - early_mean) / (abs(early_mean) + 1e-8)
        if early_mean < 0 and early_to_late_ratio < 5.0:
            suggestions.append("### 5.1 针对前20%得分上升过慢的建议\n")
            suggestions.append(
                f"- **增加初始探索**: 可考虑提高 `start_greedy` 值（当前{start_greedy:.3f}），"
                f"或延长 `decay_step_greedy`（当前{decay_step_greedy}），让模型在早期有更多探索机会"
            )
            suggestions.append("- **调整学习率**: 考虑在训练初期使用更高的学习率，或使用学习率调度器（如warmup）")
            suggestions.append("- **改进奖励函数**: 在早期给予更多正向反馈，例如增加基础奖励或减少步进惩罚")
            suggestions.append("- **使用课程学习**: 从简单场景开始训练，逐步增加难度")
            suggestions.append("")

    if max_trend and len(max_trend["max_scores"]) >= 4:
        early_max_scores = max_trend["max_scores"][: len(max_trend["max_scores"]) // 2]
        late_max_scores = max_trend["max_scores"][len(max_trend["max_scores"]) // 2 :]
        if len(early_max_scores) > 1 and len(late_max_scores) > 1:
            early_slope = (early_max_scores[-1] - early_max_scores[0]) / (len(early_max_scores) - 1)
            late_slope = (late_max_scores[-1] - late_max_scores[0]) / (len(late_max_scores) - 1)
            if late_slope < early_slope * 0.5 or late_slope < 0.01:
                suggestions.append("### 5.2 针对后80%最高得分提升放缓的建议\n")
                suggestions.append("- **增加网络容量**: 考虑增加CNN滤波器数量或全连接层大小，提高模型表达能力")
                if target_update_type == "soft":
                    suggestions.append(
                        f"- **调整软更新系数**: 当前 `target_tau={target_tau}` 会影响目标网络跟随速度，"
                        "可尝试更小的值以增强稳定性"
                    )
                else:
                    suggestions.append(
                        f"- **调整目标网络同步频率**: 当前 `sync_frequency={sync_frequency}`，"
                        "可尝试更频繁的同步（如减半）"
                    )
                suggestions.append("- **使用优先级经验回放**: 优先学习高奖励的样本，提高学习效率")
                suggestions.append("- **尝试更高级的算法**: 考虑使用Double DQN、Dueling DQN或Rainbow DQN等改进算法")
                suggestions.append(
                    f"- **调整折扣因子**: 当前 `gamma={gamma}`，可以尝试稍微降低以更关注短期奖励"
                )
                suggestions.append("")

    if cv > 1.0:
        suggestions.append("### 5.3 针对得分波动巨大的建议\n")
        suggestions.append("- **调整奖励尺度**: 适当缩放/裁剪奖励，减小方差（例如增大食物奖励，减小死亡惩罚）")
        suggestions.append(
            f"- **减小批次大小**: 当前 `batch_size={batch_size}`，如显存与吞吐允许，可尝试更小的批次以提高训练稳定性"
        )
        suggestions.append(
            f"- **增加梯度裁剪**: 当前 `grad_clip_norm={grad_clip_norm}`，可以尝试更严格的阈值来压低波动"
        )
        suggestions.append("- **使用更稳定的优化器**: 考虑使用AdamW替代Adam，或降低学习率")
        suggestions.append(
            f"- **增加经验回放缓冲区**: 当前 `buffer_size={buffer_size}`，可评估是否继续增大以提供更稳定的样本分布"
        )
        suggestions.append("- **调整奖励函数**: 减少奖励的极端值，使用更平滑的奖励设计")
        suggestions.append("")

    if not suggestions:
        suggestions.append("### 5.1 通用优化建议\n")
    if std_reward / (abs(mean_reward) + 1e-8) > 2.0 and cv <= 1.0:
        suggestions.append("- **奖励方差较大**: 考虑使用奖励归一化或调整奖励函数使其更稳定\n")
    if mean_reward < 0:
        suggestions.append("- **平均奖励为负**: 考虑调整奖励函数，增加正奖励的权重\n")
    if len(rewards) > 1000:
        early_mean = np.mean(rewards[:100])
        late_mean = np.mean(rewards[-100:])
        if late_mean < early_mean * 1.2:
            suggestions.append("- **收敛速度较慢**: 考虑增加学习率或调整探索策略\n")
    if suggestions:
        lines.append("\n".join(suggestions))
    else:
        lines.append("### 5.1 通用优化建议\n")
        lines.append("- 训练表现良好，建议继续训练或尝试更复杂的网络结构\n")


def generate_report(
    metrics: Dict[str, List[Tuple[float, float]]],
    output_dir: str,
    config_path: Optional[str] = None,
) -> str:
    """Generate markdown report for training metrics."""

    report_lines: list[str] = []
    report_lines.append("# Snake DQN 训练结果分析报告\n")
    report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    _append_config_summary(report_lines, config_path)

    report_lines.append("\n## 2. 关键指标统计\n")
    selected = select_key_series(metrics)
    episode_rewards = selected["episode_rewards"]
    episode_steps = selected["episode_steps"]
    episode_foods = selected["episode_foods"]
    end_reason_series = selected["end_reason_series"]  # type: ignore[assignment]

    if episode_rewards:
        report_lines.append("### 2.1 Episode Rewards 统计\n")
        _, rewards = zip(*episode_rewards)
        rewards = list(rewards)
        stats = calculate_statistics(rewards)
        trend = analyze_trend(rewards)
        report_lines.append("| 统计量 | 值 |\n")
        report_lines.append("|--------|-----|\n")
        report_lines.append(f"| 总 Episode 数 | {len(rewards)} |\n")
        report_lines.append(f"| 平均奖励 | {stats.get('mean', 0):.4f} |\n")
        report_lines.append(f"| 标准差 | {stats.get('std', 0):.4f} |\n")
        report_lines.append(f"| 最小奖励 | {stats.get('min', 0):.4f} |\n")
        report_lines.append(f"| 最大奖励 | {stats.get('max', 0):.4f} |\n")
        report_lines.append(f"| 中位数 | {stats.get('median', 0):.4f} |\n")
        report_lines.append(f"| 25% 分位数 | {stats.get('q25', 0):.4f} |\n")
        report_lines.append(f"| 75% 分位数 | {stats.get('q75', 0):.4f} |\n")
        if trend:
            report_lines.append("\n#### 趋势分析\n")
            report_lines.append("| 指标 | 值 |\n")
            report_lines.append("|------|-----|\n")
            report_lines.append(f"| 早期平均奖励 | {trend.get('early_mean', 0):.4f} |\n")
            report_lines.append(f"| 后期平均奖励 | {trend.get('late_mean', 0):.4f} |\n")
            report_lines.append(f"| 改进幅度 | {trend.get('improvement', 0):.4f} |\n")
            report_lines.append(f"| 改进百分比 | {trend.get('improvement_pct', 0):.2f}% |\n")

    if episode_steps:
        report_lines.append("\n### 2.2 Episode Steps 统计\n")
        _, steps = zip(*episode_steps)
        steps = list(steps)
        stats = calculate_statistics(steps)
        report_lines.append("| 统计量 | 值 |\n")
        report_lines.append("|--------|-----|\n")
        report_lines.append(f"| 平均步数 | {stats.get('mean', 0):.2f} |\n")
        report_lines.append(f"| 标准差 | {stats.get('std', 0):.2f} |\n")
        report_lines.append(f"| 最小步数 | {stats.get('min', 0):.0f} |\n")
        report_lines.append(f"| 最大步数 | {stats.get('max', 0):.0f} |\n")
        report_lines.append(f"| 中位数 | {stats.get('median', 0):.2f} |\n")

    if episode_foods:
        report_lines.append("\n### 2.3 每局食物数统计 (TensorBoard: episode/foods)\n")
        _, foods_vals = zip(*episode_foods)
        foods_vals = list(foods_vals)
        stats = calculate_statistics(foods_vals)
        report_lines.append("| 统计量 | 值 |\n")
        report_lines.append("|--------|-----|\n")
        report_lines.append(f"| 平均食物数 | {stats.get('mean', 0):.4f} |\n")
        report_lines.append(f"| 标准差 | {stats.get('std', 0):.4f} |\n")
        report_lines.append(f"| 最小值 | {stats.get('min', 0):.4f} |\n")
        report_lines.append(f"| 最大值 | {stats.get('max', 0):.4f} |\n")
        report_lines.append(f"| 中位数 | {stats.get('median', 0):.4f} |\n")

    _append_end_reason_summary(report_lines, end_reason_series)

    report_lines.append("\n## 3. 所有可用指标\n")
    report_lines.append("| 指标名称 | 数据点数 | 平均值 |\n")
    report_lines.append("|----------|----------|--------|\n")
    for tag, values in sorted(metrics.items()):
        if values:
            _, vals = zip(*values)
            mean_val = np.mean(vals)
            report_lines.append(f"| {tag} | {len(values)} | {mean_val:.4f} |\n")

    report_lines.append("\n## 4. 训练表现评估\n")
    if episode_rewards:
        _, rewards = zip(*episode_rewards)
        rewards_array = np.array(rewards)
        _append_performance_and_diagnostics(report_lines, rewards_array)
        config_for_suggestions = None
        if config_path and os.path.exists(config_path):
            try:
                config_for_suggestions = load_config(config_path).flatten()
            except Exception:
                config_for_suggestions = None
        _append_suggestions(report_lines, rewards_array, config_for_suggestions)

    report_path = os.path.join(output_dir, "training_analysis_report.md")
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.writelines(report_lines)
    print(f"分析报告已保存至: {report_path}")
    return report_path
