"""
高级训练管理器 - 支持多种深度强化学习算法

该模块整合了所有实现的算法：
- DQN (基础)
- Rainbow DQN (带PER和Noisy Nets)
- PPO (策略梯度方法)
- 基于游戏理论的奖励函数
- 多通道状态表示
- 自动超参数调优

提供统一的训练接口和算法对比功能。
"""

import torch
import numpy as np
import time
import os
import json
from typing import Dict, List, Optional, Any, Tuple, Callable
from collections import deque
import matplotlib.pyplot as plt
import pandas as pd

from snake_core import create_initial_state, snake_game_step, grid_to_state
from .dqn_agent import DQNAgent
from .rainbow_dqn_agent import RainbowDQNAgent
from .ppo_agent import PPOAgent
from .game_theory_reward import GameTheoryRewardFunction
from .multi_channel_state import MultiChannelStatePreprocessor
from .reward_function import create_reward_function
from .hyperparameter_tuning import HyperparameterOptimization, SEARCH_SPACES


class AdvancedTrainingManager:
    """
    高级训练管理器

    支持多种深度强化学习算法的统一训练框架
    """

    def __init__(
        self,
        algorithm: str = 'dqn',
        width: int = 20,
        height: int = 20,
        max_episodes: int = 10000,
        max_steps_per_episode: int = 1000,
        save_freq: int = 500,
        eval_freq: int = 100,
        eval_episodes: int = 10,
        reward_type: str = 'advanced',
        reward_config: Optional[Dict[str, Any]] = None,
        device: str = 'auto',
        save_dir: str = './checkpoints',
        log_dir: str = './logs',
        **algorithm_kwargs
    ):
        """
        初始化高级训练管理器

        Args:
            algorithm: 算法类型 ('dqn', 'rainbow_dqn', 'ppo')
            width: 游戏区域宽度
            height: 游戏区域高度
            max_episodes: 最大训练轮数
            max_steps_per_episode: 每轮最大步数
            save_freq: 模型保存频率
            eval_freq: 评估频率
            eval_episodes: 评估时测试的轮数
            reward_type: 奖励函数类型 ('basic', 'advanced', 'game_theory')
            reward_config: 奖励函数配置参数
            device: 计算设备
            save_dir: 模型保存目录
            log_dir: 日志目录
            **algorithm_kwargs: 算法特定参数
        """
        self.algorithm = algorithm
        self.width = width
        self.height = height
        self.max_episodes = max_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.save_freq = save_freq
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.device = device

        # 创建目录
        self.save_dir = save_dir
        self.log_dir = log_dir
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # 初始化奖励函数
        if reward_type == 'game_theory':
            self.reward_function = GameTheoryRewardFunction(reward_config)
        else:
            self.reward_function = create_reward_function(reward_type, reward_config)

        # 初始化状态预处理器
        if algorithm in ['ppo', 'rainbow_dqn']:
            self.state_preprocessor = MultiChannelStatePreprocessor(
                width=width,
                height=height,
                use_distance_channel=algorithm_kwargs.get('use_distance_channel', True),
                use_danger_channel=algorithm_kwargs.get('use_danger_channel', True),
                use_attraction_channel=algorithm_kwargs.get('use_attraction_channel', True),
                use_direction_channel=algorithm_kwargs.get('use_direction_channel', True),
                use_history_channel=algorithm_kwargs.get('use_history_channel', True),
                history_length=algorithm_kwargs.get('history_length', 3)
            )
        else:
            from .state_preprocessing import create_preprocessor
            self.state_preprocessor = create_preprocessor('basic', width, height)

        # 创建算法代理
        self.agent = self._create_agent(algorithm, algorithm_kwargs)

        # 训练统计
        self.training_stats = {
            'episodes': [],
            'scores': [],
            'rewards': [],
            'losses': [],
            'epsilons': [],
            'evaluation_scores': [],
            'evaluation_rewards': []
        }

        # 训练状态
        self.current_episode = 0
        self.total_steps = 0
        self.start_time = None

    def _create_agent(self, algorithm: str, kwargs: Dict[str, Any]):
        """创建指定算法的代理"""
        if algorithm == 'dqn':
            return self._create_dqn_agent(kwargs)
        elif algorithm == 'rainbow_dqn':
            return self._create_rainbow_dqn_agent(kwargs)
        elif algorithm == 'ppo':
            return self._create_ppo_agent(kwargs)
        else:
            raise ValueError(f"不支持的算法: {algorithm}")

    def _create_dqn_agent(self, kwargs: Dict[str, Any]) -> DQNAgent:
        """创建DQN代理"""
        from .cnn_network import create_snake_cnn

        network = create_snake_cnn(
            self.width, self.height,
            num_actions=3,
            use_dueling=kwargs.get('use_dueling', False)
        )

        return DQNAgent(
            network=network,
            state_shape=(self.height, self.width),
            num_actions=3,
            memory_size=kwargs.get('memory_size', 10000),
            batch_size=kwargs.get('batch_size', 64),
            gamma=kwargs.get('gamma', 0.99),
            learning_rate=kwargs.get('learning_rate', 1e-4),
            epsilon_start=kwargs.get('epsilon_start', 1.0),
            epsilon_end=kwargs.get('epsilon_end', 0.01),
            epsilon_decay=kwargs.get('epsilon_decay', 0.995),
            target_update_freq=kwargs.get('target_update_freq', 1000),
            use_double_dqn=kwargs.get('use_double_dqn', True),
            device=self.device
        )

    def _create_rainbow_dqn_agent(self, kwargs: Dict[str, Any]) -> RainbowDQNAgent:
        """创建Rainbow DQN代理"""
        return RainbowDQNAgent(
            input_channels=self.state_preprocessor.num_channels,
            height=self.height,
            width=self.width,
            num_actions=3,
            memory_size=kwargs.get('memory_size', 10000),
            batch_size=kwargs.get('batch_size', 64),
            gamma=kwargs.get('gamma', 0.99),
            learning_rate=kwargs.get('learning_rate', 1e-4),
            target_update_freq=kwargs.get('target_update_freq', 1000),
            use_double_dqn=True,  # Rainbow DQN默认启用
            use_prioritized_er=kwargs.get('use_prioritized_er', True),
            use_noisy_nets=kwargs.get('use_noisy_nets', True),
            multi_step_n=kwargs.get('multi_step_n', 3),
            device=self.device,
            per_alpha=kwargs.get('per_alpha', 0.6),
            per_beta=kwargs.get('per_beta', 0.4),
            noisy_sigma_init=kwargs.get('noisy_sigma_init', 0.5)
        )

    def _create_ppo_agent(self, kwargs: Dict[str, Any]) -> PPOAgent:
        """创建PPO代理"""
        return PPOAgent(
            input_channels=self.state_preprocessor.num_channels,
            height=self.height,
            width=self.width,
            num_actions=3,
            hidden_size=kwargs.get('hidden_size', 256),
            use_shared_extractor=kwargs.get('use_shared_extractor', True),
            gamma=kwargs.get('gamma', 0.99),
            gae_lambda=kwargs.get('gae_lambda', 0.95),
            clip_epsilon=kwargs.get('clip_epsilon', 0.2),
            value_loss_coef=kwargs.get('value_loss_coef', 0.5),
            entropy_coef=kwargs.get('entropy_coef', 0.01),
            max_grad_norm=kwargs.get('max_grad_norm', 0.5),
            ppo_epochs=kwargs.get('ppo_epochs', 4),
            batch_size=kwargs.get('batch_size', 64),
            learning_rate=kwargs.get('learning_rate', 3e-4),
            device=self.device,
            use_distance_channel=kwargs.get('use_distance_channel', True),
            use_danger_channel=kwargs.get('use_danger_channel', True),
            use_attraction_channel=kwargs.get('use_attraction_channel', True),
            use_direction_channel=kwargs.get('use_direction_channel', True),
            use_history_channel=kwargs.get('use_history_channel', True),
            history_length=kwargs.get('history_length', 3)
        )

    def train(self, render: bool = False) -> Dict[str, Any]:
        """
        执行训练过程

        Args:
            render: 是否渲染游戏界面

        Returns:
            训练结果统计
        """
        self.start_time = time.time()
        print(f"🚀 开始 {self.algorithm.upper()} 训练")
        print(f"   网格尺寸: {self.width}x{self.height}")
        print(f"   最大轮数: {self.max_episodes}")
        print(f"   奖励函数: {type(self.reward_function).__name__}")
        print(f"   状态通道数: {self.state_preprocessor.num_channels}")
        print(f"   计算设备: {self.device}")
        print("=" * 60)

        for episode in range(self.max_episodes):
            self.current_episode = episode

            # 执行一轮训练
            episode_stats = self._train_episode(render)

            # 更新统计信息
            self._update_training_stats(episode_stats)

            # 定期评估
            if episode % self.eval_freq == 0:
                eval_stats = self._evaluate_agent()
                self.training_stats['evaluation_scores'].append(eval_stats['mean_score'])
                self.training_stats['evaluation_rewards'].append(eval_stats['mean_reward'])

                print(f"📊 Episode {episode:4d} | 分数: {episode_stats['score']:3.0f} | "
                      f"奖励: {episode_stats['total_reward']:6.1f} | "
                      f"评估分数: {eval_stats['mean_score']:4.1f} | "
                      f"ε: {getattr(self.agent, 'epsilon', 0):.3f}")

            # 定期保存模型
            if episode % self.save_freq == 0 and episode > 0:
                self.save_checkpoint(f"{self.algorithm}_episode_{episode}")

        # 保存最终模型和统计
        self.save_checkpoint(f"{self.algorithm}_final")
        self.save_training_stats()

        training_time = time.time() - self.start_time
        print(f"\n✅ 训练完成！总时间: {training_time:.2f}秒")
        print(f"   平均分数: {np.mean(self.training_stats['scores']):.2f}")
        print(f"   最高分数: {max(self.training_stats['scores'])}")

        return self.get_training_summary()

    def _train_episode(self, render: bool = False) -> Dict[str, Any]:
        """训练单个episode"""
        # 初始化游戏状态
        state = create_initial_state(self.width, self.height)
        state_tensor = self.state_preprocessor.preprocess_state({'grid': state})

        episode_stats = {
            'score': 0,
            'total_reward': 0.0,
            'steps': 0,
            'loss': None
        }

        # PPO需要重置episode状态
        if hasattr(self.agent, 'reset_episode'):
            self.agent.reset_episode()

        for step in range(self.max_steps_per_episode):
            # 选择动作
            if hasattr(self.agent, 'select_action'):
                action = self.agent.select_action(state_tensor)
            else:
                # PPO接口
                action, log_prob, value = self.agent.select_action(state)

            # 执行动作
            next_state = snake_game_step(state, action)

            # 计算奖励
            state_info = self._create_state_info(state, action, next_state)
            reward = self.reward_function.calculate_reward(state_info)

            # 预处理下一状态
            next_state_tensor = self.state_preprocessor.preprocess_state({'grid': next_state})

            # 存储经验
            if hasattr(self.agent, 'store_experience'):
                self.agent.store_experience(state, action, reward, next_state, next_state['game_over'])
            elif hasattr(self.agent, 'store_experience') and len(self.agent.select_action(state)) == 3:
                # PPO接口
                self.agent.store_experience(state, action, log_prob, reward, value, next_state['game_over'])

            # 更新状态
            state = next_state
            state_tensor = next_state_tensor

            # 更新统计
            episode_stats['total_reward'] += reward
            episode_stats['steps'] += 1
            if next_state['ate_food']:
                episode_stats['score'] += 1

            # PPO需要每步训练
            if hasattr(self.agent, 'train_step'):
                loss = self.agent.train_step()
                if loss:
                    episode_stats['loss'] = loss

            # 检查游戏结束
            if next_state['game_over']:
                break

        # DQN算法在episode结束时训练
        if hasattr(self.agent, 'train_step') and not hasattr(self.agent, 'reset_episode'):
            loss = self.agent.train_step()
            if loss:
                episode_stats['loss'] = loss

        self.total_steps += episode_stats['steps']
        return episode_stats

    def _create_state_info(self, state: Dict, action: int, next_state: Dict) -> Dict[str, Any]:
        """创建状态信息字典供奖励函数使用"""
        return {
            'game_over': next_state['game_over'],
            'reason': next_state.get('reason'),
            'ate_food': next_state['ate_food'],
            'snake_head': state['snake'][0] if state['snake'] else None,
            'snake_body': state['snake'][1:] if state['snake'] else [],
            'food': state['food'],
            'width': self.width,
            'height': self.height,
            'steps': self.total_steps,
            'action': action
        }

    def _evaluate_agent(self) -> Dict[str, Any]:
        """评估代理性能"""
        scores = []
        rewards = []

        for _ in range(self.eval_episodes):
            state = create_initial_state(self.width, self.height)
            episode_score = 0
            episode_reward = 0.0
            steps = 0

            while not state['game_over'] and steps < self.max_steps_per_episode:
                # 评估模式：不探索
                state_tensor = self.state_preprocessor.preprocess_state({'grid': state})

                if hasattr(self.agent, 'select_action'):
                    action = self.agent.select_action(state_tensor, training=False)
                else:
                    # PPO接口
                    action, _, _ = self.agent.select_action(state, training=False)

                next_state = snake_game_step(state, action)
                state_info = self._create_state_info(state, action, next_state)
                reward = self.reward_function.calculate_reward(state_info)

                episode_reward += reward
                if next_state['ate_food']:
                    episode_score += 1

                state = next_state
                steps += 1

            scores.append(episode_score)
            rewards.append(episode_reward)

        return {
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'max_score': max(scores)
        }

    def _update_training_stats(self, episode_stats: Dict[str, Any]):
        """更新训练统计信息"""
        self.training_stats['episodes'].append(self.current_episode)
        self.training_stats['scores'].append(episode_stats['score'])
        self.training_stats['rewards'].append(episode_stats['total_reward'])

        if episode_stats['loss'] is not None:
            self.training_stats['losses'].append(episode_stats['loss'])

        # 记录epsilon（如果有的话）
        if hasattr(self.agent, 'epsilon'):
            self.training_stats['epsilons'].append(self.agent.epsilon)

    def save_checkpoint(self, filename: str):
        """保存检查点"""
        checkpoint_path = os.path.join(self.save_dir, f"{filename}.pth")
        checkpoint = {
            'algorithm': self.algorithm,
            'episode': self.current_episode,
            'agent_state': self.agent.__dict__ if hasattr(self.agent, '__dict__') else {},
            'training_stats': self.training_stats,
            'timestamp': time.time()
        }

        if hasattr(self.agent, 'save_model'):
            self.agent.save_model(checkpoint_path)
        else:
            torch.save(checkpoint, checkpoint_path)

    def load_checkpoint(self, filename: str):
        """加载检查点"""
        checkpoint_path = os.path.join(self.save_dir, f"{filename}.pth")

        if hasattr(self.agent, 'load_model'):
            self.agent.load_model(checkpoint_path)
        else:
            checkpoint = torch.load(checkpoint_path)
            self.current_episode = checkpoint['episode']
            self.training_stats = checkpoint['training_stats']

    def save_training_stats(self):
        """保存训练统计"""
        stats_path = os.path.join(self.log_dir, f"{self.algorithm}_training_stats.json")
        with open(stats_path, 'w') as f:
            json.dump(self.training_stats, f, indent=2)

    def get_training_summary(self) -> Dict[str, Any]:
        """获取训练总结"""
        scores = np.array(self.training_stats['scores'])
        rewards = np.array(self.training_stats['rewards'])

        summary = {
            'algorithm': self.algorithm,
            'total_episodes': len(scores),
            'total_steps': self.total_steps,
            'training_time': time.time() - (self.start_time or time.time()),
            'final_score': {
                'mean': float(np.mean(scores[-100:])),
                'std': float(np.std(scores[-100:])),
                'max': float(max(scores))
            },
            'final_reward': {
                'mean': float(np.mean(rewards[-100:])),
                'std': float(np.std(rewards[-100:])),
                'max': float(max(rewards))
            },
            'evaluation_scores': self.training_stats.get('evaluation_scores', []),
            'agent_stats': self.agent.get_stats() if hasattr(self.agent, 'get_stats') else {}
        }

        return summary

    def plot_training_curves(self, save_path: Optional[str] = None):
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        episodes = self.training_stats['episodes']

        # 分数曲线
        axes[0, 0].plot(episodes, self.training_stats['scores'])
        axes[0, 0].set_title('Training Scores')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].grid(True)

        # 奖励曲线
        axes[0, 1].plot(episodes, self.training_stats['rewards'])
        axes[0, 1].set_title('Training Rewards')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Total Reward')
        axes[0, 1].grid(True)

        # 损失曲线
        if self.training_stats['losses']:
            axes[1, 0].plot(episodes[:len(self.training_stats['losses'])], self.training_stats['losses'])
            axes[1, 0].set_title('Training Loss')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].grid(True)

        # ε衰减曲线
        if self.training_stats['epsilons']:
            axes[1, 1].plot(episodes[:len(self.training_stats['epsilons'])], self.training_stats['epsilons'])
            axes[1, 1].set_title('Epsilon Decay')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Epsilon')
            axes[1, 1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()


class AlgorithmComparison:
    """
    算法对比框架

    用于对比不同算法的性能
    """

    def __init__(self, algorithms: List[str], configs: Dict[str, Dict[str, Any]],
                 width: int = 20, height: int = 20):
        """
        初始化算法对比框架

        Args:
            algorithms: 要对比的算法列表
            configs: 每种算法的配置
            width: 游戏宽度
            height: 游戏高度
        """
        self.algorithms = algorithms
        self.configs = configs
        self.width = width
        self.height = height
        self.results = {}

    def run_comparison(self, max_episodes: int = 1000, trials: int = 3) -> Dict[str, Any]:
        """
        运行算法对比

        Args:
            max_episodes: 每种算法的训练轮数
            trials: 重复试验次数

        Returns:
            对比结果
        """
        print("🚀 开始算法对比")
        print(f"对比算法: {', '.join(self.algorithms)}")
        print(f"每种算法训练 {max_episodes} 轮，重复 {trials} 次")
        print("=" * 80)

        for algorithm in self.algorithms:
            print(f"\n🎯 训练算法: {algorithm.upper()}")

            algorithm_results = []
            for trial in range(trials):
                print(f"   Trial {trial + 1}/{trials}")

                # 创建训练管理器
                config = self.configs.get(algorithm, {})
                config.update({
                    'max_episodes': max_episodes,
                    'save_freq': max_episodes // 2,  # 中间保存一次
                    'eval_freq': max_episodes // 10  # 评估10次
                })

                manager = AdvancedTrainingManager(
                    algorithm=algorithm,
                    width=self.width,
                    height=self.height,
                    **config
                )

                # 训练
                result = manager.train(render=False)
                algorithm_results.append(result)

            self.results[algorithm] = algorithm_results

        # 生成对比报告
        comparison_report = self._generate_comparison_report()
        self._save_comparison_report(comparison_report)

        return comparison_report

    def _generate_comparison_report(self) -> Dict[str, Any]:
        """生成对比报告"""
        report = {
            'algorithms': self.algorithms,
            'summary': {},
            'detailed_results': self.results,
            'rankings': {}
        }

        for algorithm in self.algorithms:
            results = self.results[algorithm]
            scores = [r['final_score']['mean'] for r in results]

            report['summary'][algorithm] = {
                'mean_score': np.mean(scores),
                'std_score': np.std(scores),
                'max_score': max(scores),
                'trials': len(results)
            }

        # 排名
        sorted_algorithms = sorted(
            report['summary'].items(),
            key=lambda x: x[1]['mean_score'],
            reverse=True
        )

        report['rankings'] = {
            'by_mean_score': [alg for alg, _ in sorted_algorithms],
            'scores': [stats['mean_score'] for _, stats in sorted_algorithms]
        }

        return report

    def _save_comparison_report(self, report: Dict[str, Any]):
        """保存对比报告"""
        report_path = './comparison_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        print("\n📊 对比报告已保存到: comparison_report.json")

    def plot_comparison(self, save_path: Optional[str] = None):
        """绘制对比图表"""
        algorithms = list(self.results.keys())
        mean_scores = [self.results[alg][0]['final_score']['mean'] for alg in algorithms]
        std_scores = [self.results[alg][0]['final_score']['std'] for alg in algorithms]

        plt.figure(figsize=(10, 6))
        bars = plt.bar(algorithms, mean_scores, yerr=std_scores, capsize=5)
        plt.title('Algorithm Comparison - Final Scores')
        plt.xlabel('Algorithm')
        plt.ylabel('Mean Score')
        plt.grid(True, alpha=0.3)

        # 添加数值标签
        for bar, score in zip(bars, mean_scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{score:.2f}', ha='center', va='bottom')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()


def create_hyperparameter_optimization_function(algorithm: str, base_config: Dict[str, Any]):
    """
    创建超参数优化评估函数

    Args:
        algorithm: 算法名称
        base_config: 基础配置

    Returns:
        评估函数
    """
    def evaluate_hyperparameters(params: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """评估超参数组合"""
        config = base_config.copy()
        config.update(params)

        # 创建训练管理器
        manager = AdvancedTrainingManager(
            algorithm=algorithm,
            max_episodes=500,  # 短训练用于优化
            eval_freq=50,
            **config
        )

        # 训练
        result = manager.train(render=False)

        # 返回评估指标
        score = result['final_score']['mean']
        metrics = {
            'training_time': result['training_time'],
            'max_score': result['final_score']['max'],
            'evaluation_scores': result.get('evaluation_scores', [])
        }

        return score, metrics

    return evaluate_hyperparameters
