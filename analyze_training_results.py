#!/usr/bin/env python3
"""
训练结果分析脚本
从 TensorBoard 日志中提取指标，生成可视化图表和统计报告
"""

import os
import sys
import json
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    try:
        from tensorflow.python.summary.summary_iterator import summary_iterator
        import tensorflow as tf
        TF_AVAILABLE = True
    except ImportError:
        print("警告: 未找到 tensorboard 或 tensorflow，尝试使用其他方法读取事件文件")
        TF_AVAILABLE = False
        EventAccumulator = None

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except (ImportError, ValueError):
    PANDAS_AVAILABLE = False
    # pandas 不可用或存在兼容性问题，将使用基础功能


def read_tensorboard_events(log_dir: str) -> Dict[str, List[Tuple[float, float]]]:
    """
    从 TensorBoard 日志目录读取事件文件
    
    Args:
        log_dir: TensorBoard 日志目录路径
        
    Returns:
        字典，键为指标名称，值为 [(step, value), ...] 列表
    """
    metrics = {}
    
    if EventAccumulator is None and not TF_AVAILABLE:
        print("错误: 无法读取 TensorBoard 事件文件，需要安装 tensorboard 或 tensorflow")
        return metrics
    
    try:
        if EventAccumulator is not None:
            # 使用 tensorboard 库
            ea = EventAccumulator(log_dir)
            ea.Reload()
            
            scalar_tags = ea.Tags()['scalars']
            for tag in scalar_tags:
                scalar_events = ea.Scalars(tag)
                metrics[tag] = [(s.step, s.value) for s in scalar_events]
        elif TF_AVAILABLE:
            # 使用 tensorflow 库
            event_files = glob.glob(os.path.join(log_dir, "**/events.out.tfevents.*"), recursive=True)
            for event_file in event_files:
                try:
                    for event in summary_iterator(event_file):
                        if event.summary:
                            for value in event.summary.value:
                                tag = value.tag
                                if tag not in metrics:
                                    metrics[tag] = []
                                if value.simple_value is not None:
                                    step = event.step if hasattr(event, 'step') else len(metrics[tag])
                                    metrics[tag].append((step, value.simple_value))
                except Exception as e:
                    print(f"读取事件文件 {event_file} 时出错: {e}")
                    continue
    except Exception as e:
        print(f"读取 TensorBoard 日志时出错: {e}")
        import traceback
        traceback.print_exc()
    
    return metrics


def extract_metrics_from_subdirs(log_base_dir: str) -> Dict[str, List[Tuple[float, float]]]:
    """
    从日志目录的所有子目录中提取指标
    
    Args:
        log_base_dir: 日志基础目录
        
    Returns:
        合并后的指标字典
    """
    all_metrics = {}
    
    # 查找所有包含 events.out.tfevents 的目录（仅限含事件文件的目录，避免无关遍历）
    event_dirs = set()
    for root, dirs, files in os.walk(log_base_dir):
        if any(f.startswith('events.out.tfevents') for f in files):
            event_dirs.add(root)
    # 若根目录本身含事件文件也会被包含；否则保持精简集合
    
    print(f"找到 {len(event_dirs)} 个可能包含事件文件的目录")
    
    for event_dir in event_dirs:
        print(f"正在读取: {event_dir}")
        metrics = read_tensorboard_events(event_dir)
        for tag, values in metrics.items():
            if tag not in all_metrics:
                all_metrics[tag] = []
            all_metrics[tag].extend(values)
    
    # 对每个指标按 step 排序
    for tag in all_metrics:
        all_metrics[tag].sort(key=lambda x: x[0])
    
    return all_metrics


def calculate_statistics(values: List[float]) -> Dict[str, float]:
    """计算基本统计量"""
    if not values:
        return {}
    
    arr = np.array(values)
    return {
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
        'median': float(np.median(arr)),
        'q25': float(np.percentile(arr, 25)),
        'q75': float(np.percentile(arr, 75)),
    }


def analyze_trend(values: List[float], window_size: int = 100) -> Dict[str, float]:
    """分析趋势：早期 vs 后期"""
    if len(values) < window_size * 2:
        return {}
    
    early_values = values[:window_size]
    late_values = values[-window_size:]
    
    return {
        'early_mean': float(np.mean(early_values)),
        'late_mean': float(np.mean(late_values)),
        'improvement': float(np.mean(late_values) - np.mean(early_values)),
        'improvement_pct': float((np.mean(late_values) - np.mean(early_values)) / (np.abs(np.mean(early_values)) + 1e-8) * 100),
    }


def analyze_early_late_split(values: List[float], early_ratio: float = 0.2) -> Dict[str, float]:
    """分析前N% vs 后(100-N)%的表现"""
    if len(values) < 10:
        return {}
    
    split_idx = int(len(values) * early_ratio)
    early_values = values[:split_idx]
    late_values = values[split_idx:]
    
    return {
        'early_count': len(early_values),
        'late_count': len(late_values),
        'early_mean': float(np.mean(early_values)),
        'late_mean': float(np.mean(late_values)),
        'early_std': float(np.std(early_values)),
        'late_std': float(np.std(late_values)),
        'early_max': float(np.max(early_values)),
        'late_max': float(np.max(late_values)),
        'improvement_mean': float(np.mean(late_values) - np.mean(early_values)),
        'improvement_max': float(np.max(late_values) - np.max(early_values)),
        'early_cv': float(np.std(early_values) / (np.abs(np.mean(early_values)) + 1e-8)),  # 变异系数
        'late_cv': float(np.std(late_values) / (np.abs(np.mean(late_values)) + 1e-8)),
    }


def analyze_max_score_trend(values: List[float], window_size: int = 200) -> Dict[str, List[float]]:
    """分析最高得分的趋势（滚动最大值）"""
    if len(values) < window_size:
        return {}
    
    rolling_max = []
    rolling_max_episodes = []
    
    for i in range(window_size, len(values) + 1, window_size // 4):
        window_values = values[:i]
        rolling_max.append(float(np.max(window_values)))
        rolling_max_episodes.append(i)
    
    return {
        'episodes': rolling_max_episodes,
        'max_scores': rolling_max,
    }


def analyze_volatility(values: List[float], window_size: int = 100) -> Dict[str, List[float]]:
    """分析波动性（滚动标准差）"""
    if len(values) < window_size:
        return {}
    
    rolling_std = []
    rolling_mean = []
    rolling_cv = []  # 变异系数
    episodes = []
    
    for i in range(window_size, len(values) + 1, window_size // 4):
        window_values = values[i-window_size:i]
        std = float(np.std(window_values))
        mean = float(np.mean(window_values))
        cv = std / (abs(mean) + 1e-8)
        
        rolling_std.append(std)
        rolling_mean.append(mean)
        rolling_cv.append(cv)
        episodes.append(i)
    
    return {
        'episodes': episodes,
        'rolling_std': rolling_std,
        'rolling_mean': rolling_mean,
        'rolling_cv': rolling_cv,
    }


def generate_visualizations(metrics: Dict[str, List[Tuple[float, float]]], 
                           output_dir: str,
                           config_path: Optional[str] = None):
    """生成可视化图表"""
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 提取关键指标
    episode_rewards = None
    episode_steps = None
    episode_foods = None  # 新增：每局吃到的食物数（随全局步记录）
    # 新增：窗口级停止原因计数（window/end_reasons/*）
    end_reason_series: Dict[str, List[Tuple[float, float]]] = {}
    
    # 查找奖励、步数、食物与停止原因指标
    for tag, values in metrics.items():
        tag_lower = tag.lower()
        if 'reward' in tag_lower or 'return' in tag_lower:
            episode_rewards = values
        elif 'step' in tag_lower and 'episode' in tag_lower:
            episode_steps = values
        elif tag_lower.endswith('/foods') or tag_lower.endswith('episode/foods') or tag_lower == 'episode/foods':
            episode_foods = values
        elif tag_lower.startswith('window/end_reasons/'):
            reason = tag.split('/', 2)[-1]
            end_reason_series[reason] = values
    
    # 创建综合图表 - 增加到更大的尺寸以容纳更多子图
    fig = plt.figure(figsize=(20, 14))
    
    # 1. Episode Rewards 曲线（增强版，显示前20%和后80%分界线）
    if episode_rewards:
        ax1 = plt.subplot(3, 3, 1)
        steps, rewards = zip(*episode_rewards) if episode_rewards else ([], [])
        steps = np.array(steps)
        rewards = np.array(rewards)
        
        # 标记前20%和后80%的分界线
        split_idx = int(len(rewards) * 0.2)
        split_step = steps[split_idx] if len(steps) > split_idx else steps[-1]
        ax1.axvline(split_step, color='orange', linestyle='--', linewidth=2, alpha=0.7, label='20% Split')
        
        ax1.plot(steps, rewards, 'b-', alpha=0.3, linewidth=0.5, label='Raw Rewards')
        
        # 移动平均
        if len(rewards) >= 10:
            window = min(100, len(rewards) // 10)
            kernel = np.ones(window) / window
            ma = np.convolve(rewards, kernel, mode='valid')
            ma_steps = steps[window-1:]
            ax1.plot(ma_steps, ma, 'r-', linewidth=2, label=f'MA({window})')
        
        # 累计平均
        cumulative_avg = np.cumsum(rewards) / np.arange(1, len(rewards) + 1)
        ax1.plot(steps, cumulative_avg, 'g--', linewidth=1.5, label='Cumulative Avg')
        
        # 标注前20%和后80%的平均值
        early_mean = np.mean(rewards[:split_idx])
        late_mean = np.mean(rewards[split_idx:])
        ax1.axhline(early_mean, color='orange', linestyle=':', alpha=0.5, label=f'Early 20% Mean: {early_mean:.2f}')
        ax1.axhline(late_mean, color='purple', linestyle=':', alpha=0.5, label=f'Late 80% Mean: {late_mean:.2f}')
        
        ax1.set_xlabel('Step')
        ax1.set_ylabel('Reward')
        ax1.set_title('Episode Rewards (with 20%/80% Split)')
        ax1.legend(fontsize=7)
        ax1.grid(True, alpha=0.3)
    
    # 2. Episode Steps 曲线
    if episode_steps:
        ax2 = plt.subplot(3, 3, 2)
        steps_data, step_values = zip(*episode_steps) if episode_steps else ([], [])
        steps_data = np.array(steps_data)
        step_values = np.array(step_values)
        
        ax2.plot(steps_data, step_values, 'b-', alpha=0.3, linewidth=0.5, label='Raw Steps')
        
        # 移动平均
        if len(step_values) >= 10:
            window = min(100, len(step_values) // 10)
            kernel = np.ones(window) / window
            ma = np.convolve(step_values, kernel, mode='valid')
            ma_steps = steps_data[window-1:]
            ax2.plot(ma_steps, ma, 'r-', linewidth=2, label=f'MA({window})')
        
        ax2.set_xlabel('Step')
        ax2.set_ylabel('Episode Steps')
        ax2.set_title('Episode Steps')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    # 2b. Foods per Episode（随训练步的记录）
    if episode_foods:
        ax2b = plt.subplot(3, 3, 5)  # 占用原“波动性分析”位置，后移波动性到 6
        f_steps, foods_vals = zip(*episode_foods)
        f_steps = np.array(f_steps)
        foods_vals = np.array(foods_vals)
        ax2b.plot(f_steps, foods_vals, color='#1f77b4', alpha=0.4, linewidth=0.8, label='Foods per Episode')
        if len(foods_vals) >= 10:
            w = min(100, max(10, len(foods_vals)//20))
            kernel = np.ones(w) / w
            ma = np.convolve(foods_vals, kernel, mode='valid')
            ax2b.plot(f_steps[w-1:], ma, color='#d62728', linewidth=2, label=f'MA({w})')
        cum_avg = np.cumsum(foods_vals) / np.arange(1, len(foods_vals)+1)
        ax2b.plot(f_steps, cum_avg, color='#2ca02c', linestyle='--', linewidth=1.2, label='Cumulative Avg')
        ax2b.set_xlabel('Global Step')
        ax2b.set_ylabel('Foods')
        ax2b.set_title('Foods per Episode (by global step)')
        ax2b.legend(fontsize=8)
        ax2b.grid(True, alpha=0.3)

    # 3. 最高得分趋势（滚动最大值）
    if episode_rewards:
        ax3 = plt.subplot(3, 3, 3)
        _, rewards = zip(*episode_rewards)
        rewards = np.array(rewards)
        max_trend = analyze_max_score_trend(list(rewards))
        
        if max_trend:
            ax3.plot(max_trend['episodes'], max_trend['max_scores'], 'g-', linewidth=2, marker='o', markersize=4, label='Rolling Max Score')
            # 计算最高得分提升速度
            if len(max_trend['max_scores']) >= 2:
                early_max = max_trend['max_scores'][:len(max_trend['max_scores'])//2]
                late_max = max_trend['max_scores'][len(max_trend['max_scores'])//2:]
                if len(early_max) > 0 and len(late_max) > 0:
                    early_slope = (early_max[-1] - early_max[0]) / (len(early_max) - 1) if len(early_max) > 1 else 0
                    late_slope = (late_max[-1] - late_max[0]) / (len(late_max) - 1) if len(late_max) > 1 else 0
                    ax3.text(0.05, 0.95, f'Early slope: {early_slope:.4f}\nLate slope: {late_slope:.4f}', 
                            transform=ax3.transAxes, verticalalignment='top',
                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Max Score')
        ax3.set_title('Maximum Score Trend')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # 4. Rewards 分布直方图
    if episode_rewards:
        ax4 = plt.subplot(3, 3, 4)
        _, rewards = zip(*episode_rewards)
        rewards = np.array(rewards)
        ax4.hist(rewards, bins=50, alpha=0.7, edgecolor='black')
        ax4.axvline(np.mean(rewards), color='r', linestyle='--', linewidth=2, label=f'Mean: {np.mean(rewards):.2f}')
        ax4.axvline(np.median(rewards), color='g', linestyle='--', linewidth=2, label=f'Median: {np.median(rewards):.2f}')
        ax4.set_xlabel('Reward')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Reward Distribution')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    # 5. 波动性分析（滚动标准差和变异系数）
    if episode_rewards:
        # 若 5 已被 Foods 占用，则挪到 8；否则仍用 5
        target_slot = 8 if episode_foods else 5
        ax5 = plt.subplot(3, 3, target_slot)
        _, rewards = zip(*episode_rewards)
        rewards = np.array(rewards)
        volatility = analyze_volatility(list(rewards))
        
        if volatility:
            ax5_twin = ax5.twinx()
            ax5.plot(volatility['episodes'], volatility['rolling_std'], 'r-', linewidth=2, label='Rolling Std')
            ax5_twin.plot(volatility['episodes'], volatility['rolling_cv'], 'b--', linewidth=2, label='Coefficient of Variation')
            
            ax5.set_xlabel('Episode')
            ax5.set_ylabel('Rolling Std', color='r')
            ax5_twin.set_ylabel('Coefficient of Variation', color='b')
            ax5.set_title('Reward Volatility Analysis')
            ax5.tick_params(axis='y', labelcolor='r')
            ax5_twin.tick_params(axis='y', labelcolor='b')
            ax5.legend(loc='upper left')
            ax5_twin.legend(loc='upper right')
            ax5.grid(True, alpha=0.3)
    
    # 6. Steps 分布直方图（若 6 被占用则挪到 4/5 已占用，优先 6 保持不变）
    if episode_steps:
        # 若上一步把波动性挪到了 6，则用 4/6 冲突，保留原 6 即可
        ax6 = plt.subplot(3, 3, 6)
        _, step_values = zip(*episode_steps)
        step_values = np.array(step_values)
        ax6.hist(step_values, bins=50, alpha=0.7, edgecolor='black', color='orange')
        ax6.axvline(np.mean(step_values), color='r', linestyle='--', linewidth=2, label=f'Mean: {np.mean(step_values):.2f}')
        ax6.axvline(np.median(step_values), color='g', linestyle='--', linewidth=2, label=f'Median: {np.median(step_values):.2f}')
        ax6.set_xlabel('Steps')
        ax6.set_ylabel('Frequency')
        ax6.set_title('Steps Distribution')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
    
    # 7. 窗口级停止原因计数（堆叠面积图）
    if end_reason_series:
        ax7 = plt.subplot(3, 3, 7)
        # 对齐窗口步（episode_end 序号）
        # 收集所有窗口步
        all_steps = sorted({int(s) for series in end_reason_series.values() for (s, _) in series})
        reasons = sorted(end_reason_series.keys())
        # 构造各原因与步对应的值矩阵
        values_matrix = []
        for reason in reasons:
            series = dict((int(s), float(v)) for (s, v) in end_reason_series[reason])
            values_matrix.append([series.get(step, 0.0) for step in all_steps])
        values_matrix = np.array(values_matrix)
        # 颜色映射
        color_map = {
            'hit_wall': '#ff7f0e',
            'hit_self': '#1f77b4',
            'starvation': '#2ca02c',
            'time_limit': '#9467bd',
            'unknown': '#7f7f7f',
        }
        colors = [color_map.get(r, None) for r in reasons]
        ax7.stackplot(all_steps, *values_matrix, labels=reasons, colors=colors)
        ax7.set_xlabel('Episode (window end)')
        ax7.set_ylabel('Count per window')
        ax7.set_title('End Reasons per Window (stacked)')
        ax7.legend(fontsize=8, loc='upper left')
        ax7.grid(True, alpha=0.3)
    
    # 8. 早晚阶段比较（保留但后移至 8，若 rewards 足够）
    if (not episode_foods) and episode_rewards and len(episode_rewards) > 50:
        ax8 = plt.subplot(3, 3, 8)
        _, rewards = zip(*episode_rewards)
        rewards = np.array(rewards)
        split_analysis = analyze_early_late_split(list(rewards), 0.2)
        if split_analysis:
            categories = ['Mean', 'Max', 'Std']
            early_values = [split_analysis['early_mean'], split_analysis['early_max'], split_analysis['early_std']]
            late_values = [split_analysis['late_mean'], split_analysis['late_max'], split_analysis['late_std']]
            x = np.arange(len(categories))
            width = 0.35
            ax8.bar(x - width/2, early_values, width, label='Early 20%', alpha=0.7, color='orange')
            ax8.bar(x + width/2, late_values, width, label='Late 80%', alpha=0.7, color='purple')
            ax8.set_xlabel('Metric')
            ax8.set_ylabel('Value')
            ax8.set_title('Early 20% vs Late 80% Comparison')
            ax8.set_xticks(x)
            ax8.set_xticklabels(categories)
            ax8.legend()
            ax8.grid(True, alpha=0.3, axis='y')
    
    # 9. 所有可用指标的概览
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('off')
    metric_info = []
    for tag, values in sorted(metrics.items()):
        if values:
            _, vals = zip(*values)
            mean_val = np.mean(vals)
            metric_info.append(f"{tag}: {mean_val:.4f} (n={len(values)})")
    
    if metric_info:
        ax9.text(0.1, 0.9, '\n'.join(metric_info[:15]), 
                transform=ax9.transAxes, fontsize=9,
                verticalalignment='top', family='monospace')
        ax9.set_title('Available Metrics Summary')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'training_metrics_plots.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"可视化图表已保存至: {output_path}")
    
    return output_path


def generate_report(metrics: Dict[str, List[Tuple[float, float]]],
                   output_dir: str,
                   config_path: Optional[str] = None) -> str:
    """生成 Markdown 格式的分析报告"""
    
    report_lines = []
    report_lines.append("# Snake DQN 训练结果分析报告\n")
    from datetime import datetime
    report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 1. 训练配置摘要
    report_lines.append("## 1. 训练配置摘要\n")
    if config_path and os.path.exists(config_path):
        try:
            import yaml
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            report_lines.append("| 配置项 | 值 |\n")
            report_lines.append("|--------|-----|\n")
            key_configs = [
                ('算法', 'agent'),
                ('学习率', 'learning_rate'),
                ('折扣因子', 'gamma'),
                ('批次大小', 'batch_size'),
                ('缓冲区大小', 'buffer_size'),
                ('总训练步数', 'running_steps'),
                ('ε-贪心起始值', 'start_greedy'),
                ('ε-贪心结束值', 'end_greedy'),
                ('ε衰减步数', 'decay_step_greedy'),
            ]
            for label, key in key_configs:
                if key in config:
                    report_lines.append(f"| {label} | {config[key]} |\n")
        except Exception as e:
            report_lines.append(f"*读取配置文件时出错: {e}*\n")
    else:
        report_lines.append("*配置文件未找到*\n")
    
    # 2. 关键指标统计
    report_lines.append("\n## 2. 关键指标统计\n")
    
    episode_rewards = None
    episode_steps = None
    episode_foods = None
    end_reason_series: Dict[str, List[Tuple[float, float]]] = {}
    
    for tag, values in metrics.items():
        tag_lower = tag.lower()
        if 'reward' in tag_lower or 'return' in tag_lower:
            episode_rewards = values
        elif 'step' in tag_lower and 'episode' in tag_lower:
            episode_steps = values
        elif tag_lower.endswith('/foods') or tag_lower.endswith('episode/foods') or tag_lower == 'episode/foods':
            episode_foods = values
        elif tag_lower.startswith('window/end_reasons/'):
            reason = tag.split('/', 2)[-1]
            end_reason_series[reason] = values
    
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
    
    if end_reason_series:
        report_lines.append("\n### 2.4 停止原因统计（窗口聚合，TensorBoard: window/end_reasons/*）\n")
        # 汇总各原因总次数（跨所有窗口求和）
        totals = {}
        for reason, series in end_reason_series.items():
            totals[reason] = float(np.sum([v for (_, v) in series]))
        grand_total = max(1.0, float(np.sum(list(totals.values()))))
        report_lines.append("| 原因 | 总次数 | 占比(%) |\n")
        report_lines.append("|------|-------:|-------:|\n")
        for reason, tot in sorted(totals.items(), key=lambda x: -x[1]):
            pct = 100.0 * tot / grand_total
            zh = {
                'hit_wall': '撞墙',
                'hit_self': '撞身体',
                'starvation': '长时间未进食',
                'time_limit': '时间上限',
                'unknown': '其他',
            }.get(reason, reason)
            report_lines.append(f"| {zh} | {int(tot)} | {pct:.2f}% |\n")
        top_reason = max(totals.items(), key=lambda x: x[1])[0] if totals else 'N/A'
        report_lines.append(f"\n- 主要停止原因: **{top_reason}**\n")
    
    # 3. 所有可用指标
    report_lines.append("\n## 3. 所有可用指标\n")
    report_lines.append("| 指标名称 | 数据点数 | 平均值 |\n")
    report_lines.append("|----------|----------|--------|\n")
    for tag, values in sorted(metrics.items()):
        if values:
            _, vals = zip(*values)
            mean_val = np.mean(vals)
            report_lines.append(f"| {tag} | {len(values)} | {mean_val:.4f} |\n")
    
    # 4. 训练表现评估
    report_lines.append("\n## 4. 训练表现评估\n")
    
    if episode_rewards:
        _, rewards = zip(*episode_rewards)
        rewards = np.array(rewards)
        mean_reward = np.mean(rewards)
        max_reward = np.max(rewards)
        final_reward = np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards)
        
        report_lines.append("### 4.1 整体表现\n")
        report_lines.append(f"- **平均奖励**: {mean_reward:.4f}\n")
        report_lines.append(f"- **最高奖励**: {max_reward:.4f}\n")
        report_lines.append(f"- **最近100个episode平均奖励**: {final_reward:.4f}\n")
        
        if mean_reward > 0:
            report_lines.append("- **评估**: 模型能够获得正奖励，表现良好\n")
        else:
            report_lines.append("- **评估**: 模型平均奖励为负，可能需要调整奖励函数或训练参数\n")
        
        if final_reward > mean_reward * 1.1:
            report_lines.append("- **趋势**: 模型在训练后期表现明显提升，训练有效\n")
        elif final_reward < mean_reward * 0.9:
            report_lines.append("- **趋势**: 模型在训练后期表现下降，可能存在过拟合或训练不稳定\n")
        else:
            report_lines.append("- **趋势**: 模型表现相对稳定\n")
        
        # 4.2 前20% vs 后80%详细分析
        report_lines.append("\n### 4.2 前20% vs 后80% 详细分析\n")
        split_analysis = analyze_early_late_split(list(rewards), 0.2)
        if split_analysis:
            report_lines.append("| 指标 | 前20% | 后80% | 差异 |\n")
            report_lines.append("|------|-------|-------|------|\n")
            report_lines.append(f"| Episode数 | {split_analysis['early_count']} | {split_analysis['late_count']} | - |\n")
            report_lines.append(f"| 平均奖励 | {split_analysis['early_mean']:.4f} | {split_analysis['late_mean']:.4f} | {split_analysis['improvement_mean']:.4f} |\n")
            report_lines.append(f"| 最高奖励 | {split_analysis['early_max']:.4f} | {split_analysis['late_max']:.4f} | {split_analysis['improvement_max']:.4f} |\n")
            report_lines.append(f"| 标准差 | {split_analysis['early_std']:.4f} | {split_analysis['late_std']:.4f} | {split_analysis['late_std'] - split_analysis['early_std']:.4f} |\n")
            report_lines.append(f"| 变异系数 | {split_analysis['early_cv']:.4f} | {split_analysis['late_cv']:.4f} | {split_analysis['late_cv'] - split_analysis['early_cv']:.4f} |\n")
            
            # 评估前20%上升速度
            early_mean = split_analysis['early_mean']
            late_mean = split_analysis['late_mean']
            early_to_late_ratio = (late_mean - early_mean) / (abs(early_mean) + 1e-8)
            
            report_lines.append("\n#### 问题诊断\n")
            if early_mean < 0 and early_to_late_ratio < 5.0:
                report_lines.append("⚠️ **前20%得分上升过慢**: 早期平均奖励为负且提升幅度有限，说明模型学习速度较慢\n")
            elif early_mean >= 0 and early_to_late_ratio < 2.0:
                report_lines.append("⚠️ **前20%得分上升过慢**: 虽然早期奖励为正，但提升幅度较小\n")
            else:
                report_lines.append("✅ **前20%得分上升**: 表现正常\n")
        
        # 4.3 最高得分趋势分析
        report_lines.append("\n### 4.3 最高得分趋势分析\n")
        max_trend = analyze_max_score_trend(list(rewards))
        if max_trend and len(max_trend['max_scores']) >= 4:
            early_max_scores = max_trend['max_scores'][:len(max_trend['max_scores'])//2]
            late_max_scores = max_trend['max_scores'][len(max_trend['max_scores'])//2:]
            
            if len(early_max_scores) > 1 and len(late_max_scores) > 1:
                early_slope = (early_max_scores[-1] - early_max_scores[0]) / (len(early_max_scores) - 1)
                late_slope = (late_max_scores[-1] - late_max_scores[0]) / (len(late_max_scores) - 1)
                
                report_lines.append(f"- **早期最高得分提升速度**: {early_slope:.4f} per window\n")
                report_lines.append(f"- **后期最高得分提升速度**: {late_slope:.4f} per window\n")
                report_lines.append(f"- **速度比**: {late_slope / (abs(early_slope) + 1e-8):.2f}x\n")
                
                if late_slope < early_slope * 0.5:
                    report_lines.append("⚠️ **后80%最高得分提升放缓**: 后期最高得分提升速度明显低于早期，可能存在性能瓶颈\n")
                elif late_slope < 0.01:
                    report_lines.append("⚠️ **后80%最高得分提升停滞**: 后期最高得分几乎不再提升，模型可能已达到当前配置下的性能上限\n")
                else:
                    report_lines.append("✅ **最高得分持续提升**: 表现正常\n")
        
        # 4.4 波动性分析
        report_lines.append("\n### 4.4 波动性分析\n")
        volatility = analyze_volatility(list(rewards))
        if volatility:
            overall_cv = np.std(rewards) / (abs(np.mean(rewards)) + 1e-8)
            avg_cv = np.mean(volatility['rolling_cv'])
            max_cv = np.max(volatility['rolling_cv'])
            
            report_lines.append(f"- **整体变异系数**: {overall_cv:.4f}\n")
            report_lines.append(f"- **平均滚动变异系数**: {avg_cv:.4f}\n")
            report_lines.append(f"- **最大滚动变异系数**: {max_cv:.4f}\n")
            
            if overall_cv > 1.0:
                report_lines.append("⚠️ **得分波动巨大**: 变异系数 > 1.0，说明奖励的标准差大于均值，训练非常不稳定\n")
            elif overall_cv > 0.5:
                report_lines.append("⚠️ **得分波动较大**: 变异系数 > 0.5，训练稳定性有待提升\n")
            else:
                report_lines.append("✅ **得分波动**: 在可接受范围内\n")
    
    # 5. 改进建议
    report_lines.append("\n## 5. 改进建议\n")
    
    if episode_rewards:
        _, rewards = zip(*episode_rewards)
        rewards = np.array(rewards)
        std_reward = np.std(rewards)
        mean_reward = np.mean(rewards)
        cv = std_reward / (abs(mean_reward) + 1e-8)
        
        split_analysis = analyze_early_late_split(list(rewards), 0.2)
        max_trend = analyze_max_score_trend(list(rewards))
        
        suggestions = []
        
        # 针对前20%上升过慢的建议
        if split_analysis:
            early_mean = split_analysis['early_mean']
            early_to_late_ratio = (split_analysis['late_mean'] - early_mean) / (abs(early_mean) + 1e-8)
            if early_mean < 0 and early_to_late_ratio < 5.0:
                suggestions.append("### 5.1 针对前20%得分上升过慢的建议\n")
                suggestions.append("- **增加初始探索**: 考虑提高 `start_greedy` 值（当前1.0），或延长 `decay_step_greedy`（当前50000），让模型在早期有更多探索机会")
                suggestions.append("- **调整学习率**: 考虑在训练初期使用更高的学习率，或使用学习率调度器（如warmup）")
                suggestions.append("- **改进奖励函数**: 在早期给予更多正向反馈，例如增加基础奖励或减少步进惩罚")
                suggestions.append("- **使用课程学习**: 从简单场景开始训练，逐步增加难度")
                suggestions.append("")
        
        # 针对后80%最高得分提升放缓的建议
        if max_trend and len(max_trend['max_scores']) >= 4:
            early_max_scores = max_trend['max_scores'][:len(max_trend['max_scores'])//2]
            late_max_scores = max_trend['max_scores'][len(max_trend['max_scores'])//2:]
            if len(early_max_scores) > 1 and len(late_max_scores) > 1:
                early_slope = (early_max_scores[-1] - early_max_scores[0]) / (len(early_max_scores) - 1)
                late_slope = (late_max_scores[-1] - late_max_scores[0]) / (len(late_max_scores) - 1)
                if late_slope < early_slope * 0.5 or late_slope < 0.01:
                    suggestions.append("### 5.2 针对后80%最高得分提升放缓的建议\n")
                    suggestions.append("- **增加网络容量**: 考虑增加CNN滤波器数量或全连接层大小，提高模型表达能力")
                    suggestions.append("- **调整目标网络同步频率**: 当前 `sync_frequency=500`，可以尝试更频繁的同步（如250）或使用软更新")
                    suggestions.append("- **使用优先级经验回放**: 优先学习高奖励的样本，提高学习效率")
                    suggestions.append("- **尝试更高级的算法**: 考虑使用Double DQN、Dueling DQN或Rainbow DQN等改进算法")
                    suggestions.append("- **调整折扣因子**: 当前 `gamma=0.99`，可以尝试稍微降低（如0.95）以更关注短期奖励")
                    suggestions.append("")
        
        # 针对得分波动巨大的建议
        if cv > 1.0:
            suggestions.append("### 5.3 针对得分波动巨大的建议\n")
            suggestions.append("- **调整奖励尺度**: 适当缩放/裁剪奖励，减小方差（例如增大食物奖励，减小死亡惩罚）")
            suggestions.append("- **减小批次大小**: 当前 `batch_size=512` 较大，可以尝试减小（如256）以提高训练稳定性")
            suggestions.append("- **增加梯度裁剪**: 当前 `grad_clip_norm=0.5`，可以尝试更严格的值（如0.3）")
            suggestions.append("- **使用更稳定的优化器**: 考虑使用AdamW替代Adam，或降低学习率")
            suggestions.append("- **增加经验回放缓冲区**: 当前 `buffer_size=5000`，可以增大（如10000）以提供更稳定的样本分布")
            suggestions.append("- **调整奖励函数**: 减少奖励的极端值，使用更平滑的奖励设计")
            suggestions.append("")
        
        # 通用建议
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
            report_lines.append("\n".join(suggestions))
        else:
            report_lines.append("### 5.1 通用优化建议\n")
            report_lines.append("- 训练表现良好，建议继续训练或尝试更复杂的网络结构\n")
    
    # 保存报告
    report_path = os.path.join(output_dir, 'training_analysis_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.writelines(report_lines)
    
    print(f"分析报告已保存至: {report_path}")
    return report_path


def save_statistics_json(metrics: Dict[str, List[Tuple[float, float]]], 
                        output_dir: str):
    """保存统计数据为 JSON 格式"""
    stats = {}
    
    for tag, values in metrics.items():
        if values:
            _, vals = zip(*values)
            stats[tag] = {
                'count': len(values),
                'statistics': calculate_statistics(list(vals)),
                'trend': analyze_trend(list(vals)) if len(values) > 200 else {},
            }
    
    output_path = os.path.join(output_dir, 'training_stats.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print(f"统计数据已保存至: {output_path}")
    return output_path


def main():
    """主函数"""
    # 确定日志目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(script_dir, 'logs', 'snake_dqn')
    
    # 查找最新的训练运行目录（按事件文件修改时间而非名称）
    if os.path.exists(log_dir):
        candidates = []
        for d in os.listdir(log_dir):
            p = os.path.join(log_dir, d)
            if not os.path.isdir(p):
                continue
            # 搜索该目录下的 tfevents 文件并记录最近修改时间
            event_files = glob.glob(os.path.join(p, "**/events.out.tfevents.*"), recursive=True)
            if not event_files:
                continue
            latest_mtime = max(os.path.getmtime(f) for f in event_files)
            candidates.append((latest_mtime, p))
        if candidates:
            candidates.sort(key=lambda x: x[0])
            log_dir = candidates[-1][1]
            print(f"使用日志目录: {log_dir}")
        else:
            log_dir = os.path.join(script_dir, 'logs', 'snake_dqn')
    else:
        print(f"警告: 日志目录不存在: {log_dir}")
        return
    
    # 输出目录
    output_dir = script_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # 配置文件路径
    config_path = os.path.join(script_dir, 'snake_env_config.yaml')
    
    print("=" * 60)
    print("开始分析训练结果...")
    print("=" * 60)
    
    # 1. 读取 TensorBoard 日志
    print("\n1. 读取 TensorBoard 日志...")
    metrics = extract_metrics_from_subdirs(log_dir)
    
    if not metrics:
        print("错误: 未能从日志中提取到任何指标")
        print("请确保:")
        print("  1. TensorBoard 日志文件存在")
        print("  2. 已安装 tensorboard 或 tensorflow")
        return
    
    print(f"成功提取 {len(metrics)} 个指标:")
    for tag in sorted(metrics.keys()):
        print(f"  - {tag}: {len(metrics[tag])} 个数据点")
    
    # 2. 生成可视化
    print("\n2. 生成可视化图表...")
    generate_visualizations(metrics, output_dir, config_path)
    
    # 3. 生成报告
    print("\n3. 生成分析报告...")
    generate_report(metrics, output_dir, config_path)
    
    # 4. 保存统计数据
    print("\n4. 保存统计数据...")
    save_statistics_json(metrics, output_dir)
    
    print("\n" + "=" * 60)
    print("分析完成！")
    print("=" * 60)
    print(f"\n输出文件:")
    print(f"  - {os.path.join(output_dir, 'training_metrics_plots.png')}")
    print(f"  - {os.path.join(output_dir, 'training_analysis_report.md')}")
    print(f"  - {os.path.join(output_dir, 'training_stats.json')}")


if __name__ == '__main__':
    main()
