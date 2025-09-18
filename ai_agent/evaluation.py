"""
评估和测试功能 - AI代理性能测试和可视化

该模块提供全面的模型评估功能，包括：
- 性能测试和基准测试
- 游戏过程可视化
- 训练报告生成
- 模型对比分析
"""

import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional, Tuple, Union

# 简化的matplotlib配置
plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'axes.unicode_minus': False
})
import pandas as pd
import time
import os
from collections import defaultdict
from pathlib import Path

# 可选依赖
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

from .snake_env import SnakeEnv, SnakeEnvPixel
from .dqn_agent import DQNAgent
from .cnn_network import create_snake_cnn
from .state_preprocessing import create_preprocessor


class ModelEvaluator:
    """
    模型评估器

    提供多种评估方法来测试AI代理的性能
    """

    def __init__(
        self,
        width: int = 20,
        height: int = 20,
        max_steps: int = 1000,
        preprocessor_type: str = 'basic',
        device: str = 'auto'
    ):
        """
        初始化评估器

        Args:
            width: 游戏区域宽度
            height: 游戏区域高度
            max_steps: 每局最大步数
            preprocessor_type: 状态预处理器类型
            device: 计算设备
        """
        self.width = width
        self.height = height
        self.max_steps = max_steps
        self.preprocessor_type = preprocessor_type

        # 设备设置
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # 创建预处理器
        self.preprocessor = create_preprocessor(preprocessor_type, width, height)

        # 评估结果存储
        self.results = {}

    def evaluate_agent(
        self,
        agent: DQNAgent,
        num_episodes: int = 100,
        render: bool = False,
        render_mode: str = 'rgb_array'
    ) -> Dict[str, Any]:
        """
        评估AI代理的性能

        Args:
            agent: 要评估的DQN代理
            num_episodes: 评估的episode数量
            render: 是否渲染游戏过程
            render_mode: 渲染模式

        Returns:
            评估结果字典
        """
        # 设置代理为评估模式
        original_epsilon = agent.epsilon
        agent.epsilon = 0.0  # 纯利用模式

        # 创建环境
        env = SnakeEnv(
            width=self.width,
            height=self.height,
            max_steps=self.max_steps,
            preprocessor_type=self.preprocessor_type,
            render_mode=render_mode if render else None
        )

        # 存储每个episode的结果
        episode_rewards = []
        episode_scores = []
        episode_lengths = []
        game_over_reasons = []
        frame_buffer = [] if render else None

        print(f"开始评估代理 (共{num_episodes}个episodes)...")

        for episode in range(num_episodes):
            obs, info = env.reset()
            episode_reward = 0
            episode_score = 0
            episode_length = 0
            game_over_reason = None

            while True:
                # 选择动作
                action = agent.select_action(obs, training=False)

                # 执行动作
                next_obs, reward, terminated, truncated, info = env.step(action)

                episode_reward += reward
                episode_length += 1

                if info.get('ate_food', False):
                    episode_score += 1

                # 存储帧（用于视频生成）
                if render and frame_buffer is not None:
                    frame = env.render()
                    if frame is not None:
                        frame_buffer.append(frame.copy())

                if terminated or truncated:
                    game_over_reason = info.get('game_over_reason', 'max_steps')
                    break

                obs = next_obs

            # 记录结果
            episode_rewards.append(episode_reward)
            episode_scores.append(episode_score)
            episode_lengths.append(episode_length)
            game_over_reasons.append(game_over_reason)

            if (episode + 1) % 20 == 0:
                print(f"评估进度: {episode + 1}/{num_episodes}")

        # 关闭环境
        env.close()

        # 恢复原始epsilon
        agent.epsilon = original_epsilon

        # 计算统计信息
        results = {
            'num_episodes': num_episodes,
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_score': np.mean(episode_scores),
            'std_score': np.std(episode_scores),
            'max_score': np.max(episode_scores),
            'min_score': np.min(episode_scores),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths),
            'max_length': np.max(episode_lengths),
            'game_over_stats': self._analyze_game_over_reasons(game_over_reasons),
            'episode_rewards': episode_rewards,
            'episode_scores': episode_scores,
            'episode_lengths': episode_lengths,
            'game_over_reasons': game_over_reasons,
            'frames': frame_buffer if render else None
        }

        self.results = results
        return results

    def _analyze_game_over_reasons(self, reasons: List[str]) -> Dict[str, Any]:
        """分析游戏结束原因"""
        reason_counts = defaultdict(int)
        for reason in reasons:
            reason_counts[reason] += 1

        total = len(reasons)
        reason_stats = {}
        for reason, count in reason_counts.items():
            reason_stats[reason] = {
                'count': count,
                'percentage': count / total * 100
            }

        return dict(reason_stats)

    def benchmark_agents(
        self,
        agents: Dict[str, DQNAgent],
        num_episodes: int = 50
    ) -> Dict[str, Dict[str, Any]]:
        """
        对多个代理进行基准测试

        Args:
            agents: 代理名称到代理实例的映射
            num_episodes: 每个代理的测试episodes数

        Returns:
            基准测试结果
        """
        benchmark_results = {}

        for name, agent in agents.items():
            print(f"\n评估代理: {name}")
            results = self.evaluate_agent(agent, num_episodes)
            benchmark_results[name] = results

            print(f"结果: 平均分数={results['mean_score']:.2f}, "
                  f"最高分数={results['max_score']}")

        return benchmark_results

    def create_performance_report(
        self,
        results: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> str:
        """
        生成性能报告

        Args:
            results: 评估结果
            save_path: 保存路径

        Returns:
            报告文本
        """
        report = []
        report.append("=" * 60)
        report.append("贪吃蛇AI代理性能评估报告")
        report.append("=" * 60)

        report.append(f"评估轮数: {results['num_episodes']}")
        report.append("")

        report.append("核心指标:")
        report.append("-" * 20)
        report.append(f"平均奖励: {results['mean_reward']:+.3f} ± {results['std_reward']:.3f}")
        report.append(f"平均分数: {results['mean_score']:.3f} ± {results['std_score']:.3f}")
        report.append(f"最高分数: {results['max_score']}")
        report.append(f"最低分数: {results['min_score']}")
        report.append(f"平均长度: {results['mean_length']:.1f} ± {results['std_length']:.1f}")
        report.append("")

        report.append("游戏结束原因统计:")
        report.append("-" * 20)
        for reason, stats in results['game_over_stats'].items():
            report.append(f"{reason}: {stats['count']}次 "
                         f"({stats['percentage']:.1f}%)")
        report.append("")

        # 分数分布分析
        scores = results['episode_scores']
        report.append("分数分布分析:")
        report.append("-" * 20)
        report.append(f"0分: {np.sum(np.array(scores) == 0)}次")
        report.append(f"1-5分: {np.sum((np.array(scores) >= 1) & (np.array(scores) <= 5))}次")
        report.append(f"6-10分: {np.sum((np.array(scores) >= 6) & (np.array(scores) <= 10))}次")
        report.append(f"11分以上: {np.sum(np.array(scores) >= 11)}次")

        report_text = "\n".join(report)

        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"性能报告已保存到: {save_path}")

        return report_text

    def plot_evaluation_results(
        self,
        results: Dict[str, Any],
        save_path: Optional[str] = None
    ):
        """
        绘制评估结果图表

        Args:
            results: 评估结果
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 分数分布直方图
        axes[0, 0].hist(results['episode_scores'], bins=20, alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('分数分布')
        axes[0, 0].set_xlabel('分数')
        axes[0, 0].set_ylabel('频次')
        axes[0, 0].grid(True, alpha=0.3)

        # 奖励曲线
        axes[0, 1].plot(results['episode_rewards'], alpha=0.7)
        axes[0, 1].set_title('各轮奖励')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('奖励')
        axes[0, 1].grid(True, alpha=0.3)

        # 游戏长度分布
        axes[1, 0].hist(results['episode_lengths'], bins=20, alpha=0.7,
                        color='orange', edgecolor='black')
        axes[1, 0].set_title('游戏长度分布')
        axes[1, 0].set_xlabel('步数')
        axes[1, 0].set_ylabel('频次')
        axes[1, 0].grid(True, alpha=0.3)

        # 游戏结束原因饼图
        reasons = list(results['game_over_stats'].keys())
        percentages = [stats['percentage'] for stats in results['game_over_stats'].values()]

        axes[1, 1].pie(percentages, labels=reasons, autopct='%1.1f%%')
        axes[1, 1].set_title('游戏结束原因分布')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"评估图表已保存到: {save_path}")
            plt.close()
        else:
            plt.show()

    def create_gameplay_video(
        self,
        frames: List[np.ndarray],
        save_path: str,
        fps: int = 10
    ):
        """
        从帧序列创建游戏视频

        Args:
            frames: 帧列表
            save_path: 保存路径
            fps: 帧率
        """
        if not frames:
            print("没有帧数据，无法创建视频")
            return

        # 确保保存目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # 获取帧尺寸
        height, width = frames[0].shape[:2]

        # 创建视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))

        for frame in frames:
            # 确保帧格式正确
            if frame.dtype != np.uint8:
                frame = (frame * 255).astype(np.uint8)
            video_writer.write(frame)

        video_writer.release()
        print(f"游戏视频已保存到: {save_path}")


class TrainingVisualizer:
    """
    训练过程可视化器

    提供训练历史的多种可视化功能
    """

    def __init__(self, log_dir: str = './logs'):
        """
        初始化可视化器

        Args:
            log_dir: 日志目录
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)

    def plot_training_history(
        self,
        rewards: List[float],
        scores: List[float],
        lengths: List[float],
        losses: Optional[List[float]] = None,
        eval_scores: Optional[List[float]] = None,
        save_path: Optional[str] = None
    ):
        """
        绘制训练历史曲线

        Args:
            rewards: 奖励历史
            scores: 分数历史
            lengths: 长度历史
            losses: 损失历史
            eval_scores: 评估分数历史
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 奖励曲线
        axes[0, 0].plot(rewards, alpha=0.7, label='Episode Reward')
        if len(rewards) > 100:
            # 添加移动平均线
            ma_window = min(100, len(rewards) // 10)
            ma_rewards = pd.Series(rewards).rolling(window=ma_window).mean()
            axes[0, 0].plot(ma_rewards, color='red', linewidth=2, label=f'MA({ma_window})')
        axes[0, 0].set_title('Training Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 分数曲线
        axes[0, 1].plot(scores, alpha=0.7, color='orange', label='Episode Score')
        if len(scores) > 100:
            ma_scores = pd.Series(scores).rolling(window=ma_window).mean()
            axes[0, 1].plot(ma_scores, color='red', linewidth=2, label=f'MA({ma_window})')
        axes[0, 1].set_title('Training Scores')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 长度曲线
        axes[1, 0].plot(lengths, alpha=0.7, color='green', label='Episode Length')
        axes[1, 0].set_title('Episode Lengths')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Steps')
        axes[1, 0].grid(True, alpha=0.3)

        # 损失曲线或评估分数
        if losses and len(losses) > 0:
            axes[1, 1].plot(losses, alpha=0.7, color='red', label='Training Loss')
            axes[1, 1].set_title('Training Loss')
            axes[1, 1].set_xlabel('Training Step')
            axes[1, 1].set_ylabel('Loss')
        elif eval_scores:
            eval_episodes = range(len(eval_scores))
            axes[1, 1].plot(eval_episodes, eval_scores, 'o-', color='purple',
                           label='Evaluation Score')
            axes[1, 1].set_title('Evaluation Scores')
            axes[1, 1].set_xlabel('Evaluation Episode')
            axes[1, 1].set_ylabel('Mean Score')

        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def create_training_report(
        self,
        training_stats: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> str:
        """
        生成训练报告

        Args:
            training_stats: 训练统计信息
            save_path: 保存路径

        Returns:
            报告文本
        """
        report = []
        report.append("=" * 80)
        report.append("贪吃蛇AI训练报告")
        report.append("=" * 80)

        report.append(f"总训练轮数: {training_stats.get('total_episodes', 0)}")
        report.append(f"训练时长: {training_stats.get('training_time_hours', 0):.2f} 小时")
        report.append(f"最佳分数: {training_stats.get('best_score', 0)}")
        report.append("")

        report.append("最终性能指标:")
        report.append("-" * 30)
        report.append(f"平均分数: {training_stats.get('final_mean_score', 0):.3f}")
        report.append(f"平均奖励: {training_stats.get('final_mean_reward', 0):.3f}")
        report.append(f"最大单轮奖励: {training_stats.get('max_episode_reward', 0):.3f}")
        report.append("")

        if 'convergence_episode' in training_stats:
            conv_ep = training_stats['convergence_episode']
            if conv_ep:
                report.append(f"收敛轮数: {conv_ep}")
            else:
                report.append("未检测到收敛")

        report.append("")
        report.append("训练配置:")
        report.append("-" * 30)
        # 这里可以添加更多配置信息

        report_text = "\n".join(report)

        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)

        return report_text


# 便捷函数
def evaluate_model(
    model_path: str,
    width: int = 20,
    height: int = 20,
    num_episodes: int = 100,
    preprocessor_type: str = 'basic',
    device: str = 'auto'
) -> Dict[str, Any]:
    """
    便捷的模型评估函数

    Args:
        model_path: 模型文件路径
        width: 游戏宽度
        height: 游戏高度
        num_episodes: 评估轮数
        preprocessor_type: 预处理器类型
        device: 计算设备

    Returns:
        评估结果
    """
    # 创建评估器
    evaluator = ModelEvaluator(width, height, preprocessor_type=preprocessor_type, device=device)

    # 创建网络和代理
    network = create_snake_cnn(width, height, num_actions=3)
    agent = DQNAgent(network, state_shape=(height, width), num_actions=3, device=device)

    # 加载模型
    agent.load_model(model_path)

    # 评估
    results = evaluator.evaluate_agent(agent, num_episodes)

    return results


# 测试代码
if __name__ == "__main__":
    # 创建评估器
    evaluator = ModelEvaluator(width=10, height=10)

    # 创建一个简单的随机代理进行测试
    network = create_snake_cnn(10, 10, num_actions=3)
    agent = DQNAgent(network, state_shape=(10, 10), num_actions=3)

    print("开始测试评估功能...")

    # 评估随机代理
    results = evaluator.evaluate_agent(agent, num_episodes=10)

    print("评估完成!")
    print(f"平均分数: {results['mean_score']:.2f}")
    print(f"最高分数: {results['max_score']}")

    # 生成报告
    report = evaluator.create_performance_report(results, save_path='./test_report.txt')
    print("性能报告已生成")

    print("✅ 评估功能测试通过!")
