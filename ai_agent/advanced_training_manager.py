"""
高级训练管理器 - 专注于DQN算法

该模块专注于DQN算法的训练：
- DQN (基础深度Q学习)
- 基础奖励函数
- 标准状态预处理
- 训练管理和评估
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

# 不再直接使用snake_core，通过SnakeEnv接口调用
from .dqn_agent import DQNAgent
from .reward_function import create_reward_function
from .snake_env import SnakeEnv


class AdvancedTrainingManager:
    """
    高级训练管理器

    专注于DQN算法的训练框架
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
        reward_type: str = 'simplified',
        reward_config: Optional[Dict[str, Any]] = None,
        preprocessor_type: str = 'basic',
        device: str = 'auto',
        save_dir: str = './checkpoints',
        log_dir: str = './logs',
        resume_from: Optional[str] = None,
        **algorithm_kwargs
    ):
        """
        初始化高级训练管理器

        Args:
            algorithm: 算法类型 (必须为'dqn')
            width: 游戏区域宽度
            height: 游戏区域高度
            max_episodes: 最大训练轮数
            max_steps_per_episode: 每轮最大步数
            save_freq: 模型保存频率
            eval_freq: 评估频率
            eval_episodes: 评估时测试的轮数
            reward_type: 奖励函数类型 ('simplified')
            reward_config: 奖励函数配置参数
            preprocessor_type: 状态预处理器类型 ('basic', 'distance', 'vision')
            device: 计算设备
            save_dir: 模型保存目录
            log_dir: 日志目录
            resume_from: 检查点文件路径，用于恢复训练 (可选)
            **algorithm_kwargs: DQN算法参数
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

        # 创建Snake环境（使用标准Gymnasium接口）
        self.env = SnakeEnv(
            width=width,
            height=height,
            max_steps=max_steps_per_episode,
            reward_type=reward_type,
            preprocessor_type=preprocessor_type,
            render_mode=None,  # 训练时不渲染
            **(reward_config or {})
        )

        # 初始化奖励函数（用于兼容性，但主要使用环境中的）
        self.reward_function = create_reward_function(reward_type, reward_config)

        # 初始化状态预处理器（从环境获取）
        self.state_preprocessor = self.env.preprocessor

        # 创建算法代理（使用优化参数）
        self.agent = self._create_agent(algorithm, algorithm_kwargs)

        # 训练统计
        self.training_stats = {
            'episodes': [],
            'scores': [],
            'rewards': [],
            'lengths': [],  # 添加episode lengths
            'losses': [],
            'epsilons': [],
            'eval_scores': [],  # 统一字段名称
            'eval_rewards': []   # 统一字段名称
        }

        # Action记录相关
        self.action_log_path = os.path.join(log_dir, 'action_log.txt')
        self.action_mapping = {0: '←', 1: '→', 2: '↑'}  # 0:左转, 1:右转, 2:直行

        # 初始化Action日志文件
        try:
            with open(self.action_log_path, 'w', encoding='utf-8') as f:
                f.write("# 贪吃蛇AI Action记录日志\n")
                f.write("# Action符号说明: ←=左转, →=右转, ↑=直行\n")
                f.write("# 格式: Episode X: 分数=Y, 步数=Z, Actions=序列\n\n")
        except Exception as e:
            print(f"⚠️ 警告: 初始化Action日志文件失败: {e}")

        # 训练状态
        self.current_episode = 0
        self.total_steps = 0
        self.start_time = None

        # 检查点恢复
        if resume_from:
            self._load_checkpoint_for_resume(resume_from)

    def _create_agent(self, algorithm: str, kwargs: Dict[str, Any]):
        """创建DQN代理"""
        if algorithm != 'dqn':
            raise ValueError(f"只支持DQN算法，当前算法: {algorithm}")
        return self._create_dqn_agent(kwargs)

    def _create_dqn_agent(self, kwargs: Dict[str, Any]) -> DQNAgent:
        """创建DQN代理"""
        from .cnn_network import create_snake_cnn

        network = create_snake_cnn(
            self.width, self.height,
            num_actions=3,
            use_dueling=kwargs.get('use_dueling', False)
        )

        # 优化后的训练参数
        optimized_params = {
            'memory_size': kwargs.get('memory_size', 50000),      # 更大的经验回放缓冲区
            'batch_size': kwargs.get('batch_size', 128),          # 更大的批次大小
            'gamma': kwargs.get('gamma', 0.99),
            'learning_rate': kwargs.get('learning_rate', 5e-5),   # 更小的学习率
            'epsilon_start': kwargs.get('epsilon_start', 1.0),
            'epsilon_end': kwargs.get('epsilon_end', 0.02),        # 更高的最终探索率
            'epsilon_decay': kwargs.get('epsilon_decay', 0.999),   # 更慢的探索衰减
            'target_update_freq': kwargs.get('target_update_freq', 2000),  # 更频繁的目标网络更新
            'use_double_dqn': kwargs.get('use_double_dqn', True),
        }

        return DQNAgent(
            network=network,
            state_shape=(self.height, self.width),
            num_actions=3,
            device=self.device,
            **optimized_params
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
        print(f"   状态预处理器: {type(self.state_preprocessor).__name__}")
        print(f"   计算设备: {self.device}")
        print("=" * 60)

        for episode in range(self.max_episodes):
            self.current_episode = episode

            # 执行一轮训练
            episode_stats = self._train_episode(render)

            # 更新统计信息
            self._update_training_stats(episode_stats)

            # 每一局都打印进度提示
            if True:
                elapsed_time = time.time() - self.start_time

                # 计算统计数据 - 使用更合适的窗口大小
                # 对于每一局都打印的情况，使用较小的窗口以便更敏感地反映变化
                recent_window = min(20, len(self.training_stats['scores']))
                if len(self.training_stats['scores']) >= recent_window:
                    recent_scores = self.training_stats['scores'][-recent_window:]
                    recent_rewards = self.training_stats['rewards'][-recent_window:]
                    avg_recent_score = np.mean(recent_scores)
                    avg_recent_reward = np.mean(recent_rewards)
                else:
                    # 训练初期使用全局平均值
                    avg_recent_score = np.mean(self.training_stats['scores']) if self.training_stats['scores'] else 0
                    avg_recent_reward = np.mean(self.training_stats['rewards']) if self.training_stats['rewards'] else 0

                # 构建原因信息部分
                reason_info = ""
                if episode_stats.get('reason_desc'):
                    reason_info = f" | 结束原因: {episode_stats['reason_desc']}"

                print(f"📊 Episode {episode:4d} | 分数: {episode_stats['score']:3.0f} | "
                      f"步数: {episode_stats['steps']:4d} | "
                      f"奖励: {episode_stats['total_reward']:6.1f} | "
                      f"近期平均: {avg_recent_score:4.1f} | "
                      f"ε: {getattr(self.agent, 'epsilon', 0):.3f} | "
                      f"用时: {elapsed_time/60:.1f}min{reason_info}")

            # 定期评估
            if episode % self.eval_freq == 0:
                eval_stats = self._evaluate_agent()
                self.training_stats['eval_scores'].append(eval_stats['mean_score'])
                self.training_stats['eval_rewards'].append(eval_stats['mean_reward'])

                print(f"🔍 评估结果 | 平均分数: {eval_stats['mean_score']:4.1f} | "
                      f"最高分数: {eval_stats['max_score']} | "
                      f"评估轮数: {self.eval_episodes}")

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
        """训练单个episode - 使用SnakeEnv"""
        # 重置环境
        obs, info = self.env.reset()

        episode_stats = {
            'score': 0,
            'total_reward': 0.0,
            'steps': 0,
            'loss': None
        }

        # 初始化Action记录
        action_sequence = []

        for step in range(self.max_steps_per_episode):
            # 选择动作
            action = self.agent.select_action(obs)

            # 记录Action
            action_symbol = self.action_mapping.get(action, '?')
            action_sequence.append(action_symbol)

            # 执行动作（使用SnakeEnv的标准step接口）
            next_obs, reward, terminated, truncated, info = self.env.step(action)

            # 存储经验
            done = terminated or truncated
            self.agent.store_experience(obs, action, reward, next_obs, done)

            # 更新状态
            obs = next_obs

            # 更新统计
            episode_stats['total_reward'] += reward
            episode_stats['steps'] += 1
            if info.get('ate_food', False):
                episode_stats['score'] += 1

            # 检查游戏结束
            if terminated:
                # 将游戏结束原因添加到统计信息中
                game_over_reason = info.get('game_over_reason')
                if game_over_reason:
                    reason_desc = {
                        'hit_wall': '撞墙',
                        'hit_self': '撞到自己',
                        'starvation': '长时间未进食'
                    }.get(game_over_reason, game_over_reason)
                    episode_stats['reason_desc'] = reason_desc
                else:
                    episode_stats['reason_desc'] = None
                break

            # 检查截断（达到最大步数）
            if truncated:
                episode_stats['reason_desc'] = '达到最大步数'
                break

        # DQN算法在episode结束时训练
        if hasattr(self.agent, 'train_step') and not hasattr(self.agent, 'reset_episode'):
            loss = self.agent.train_step()
            if loss:
                episode_stats['loss'] = loss

        self.total_steps += episode_stats['steps']

        # 保存Action序列到日志文件
        self._save_action_sequence_to_log(episode_stats['score'], episode_stats['steps'], action_sequence)

        return episode_stats

    def _save_action_sequence_to_log(self, score: int, steps: int, action_sequence: List[str]):
        """将Action序列保存到日志文件"""
        try:
            with open(self.action_log_path, 'a', encoding='utf-8') as f:
                # 写入局数信息和Action序列
                action_string = ''.join(action_sequence)
                f.write(f"Episode {self.current_episode}: 分数={score}, 步数={steps}, Actions={action_string}\n")
        except Exception as e:
            print(f"⚠️ 警告: 保存Action日志失败: {e}")

    def _evaluate_agent(self) -> Dict[str, Any]:
        """评估代理性能 - 使用SnakeEnv"""
        scores = []
        rewards = []

        for _ in range(self.eval_episodes):
            # 使用SnakeEnv进行评估
            obs, info = self.env.reset()
            episode_score = 0
            episode_reward = 0.0
            steps = 0

            terminated = False
            truncated = False

            while not (terminated or truncated) and steps < self.max_steps_per_episode:
                # 评估模式：不探索
                action = self.agent.select_action(obs, training=False)

                # 执行动作
                next_obs, reward, terminated, truncated, info = self.env.step(action)

                # 累积奖励和分数
                episode_reward += reward
                if info.get('ate_food', False):
                    episode_score += 1

                # 更新状态
                obs = next_obs
                steps += 1

            scores.append(episode_score)
            rewards.append(episode_reward)

        return {
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'max_score': max(scores),
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards)
        }

    def _update_training_stats(self, episode_stats: Dict[str, Any]):
        """更新训练统计信息"""
        self.training_stats['episodes'].append(self.current_episode)
        self.training_stats['scores'].append(episode_stats['score'])
        self.training_stats['rewards'].append(episode_stats['total_reward'])
        self.training_stats['lengths'].append(episode_stats['steps'])  # 保存episode长度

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
            'total_steps': self.total_steps,
            'model_state_dict': self.agent.policy_net.state_dict(),
            'training_stats': self.training_stats,
            'timestamp': time.time()
        }

        if hasattr(self.agent, 'save_model'):
            self.agent.save_model(checkpoint_path)
        else:
            torch.save(checkpoint, checkpoint_path)

    def _load_checkpoint_for_resume(self, checkpoint_path: str):
        """从检查点恢复训练状态"""
        print(f"正在从检查点恢复训练: {checkpoint_path}")

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"检查点文件不存在: {checkpoint_path}")

        # 加载检查点
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # 恢复训练状态
        if 'episode' in checkpoint:
            self.current_episode = checkpoint['episode']
            print(f"恢复到第 {self.current_episode} 轮")

        if 'training_stats' in checkpoint:
            self.training_stats = checkpoint['training_stats']
            print(f"恢复训练统计信息: {len(self.training_stats['scores'])} 轮数据")

        if 'total_steps' in checkpoint:
            self.total_steps = checkpoint['total_steps']

        # 恢复模型状态
        if 'model_state_dict' in checkpoint:
            self.agent.policy_net.load_state_dict(checkpoint['model_state_dict'])
            self.agent.target_net.load_state_dict(checkpoint['model_state_dict'])
            print("✅ 模型状态已恢复")
        elif hasattr(self.agent, 'load_model'):
            # 如果代理有自己的加载方法，使用它
            self.agent.load_model(checkpoint_path)
            print("✅ 使用代理自定义方法加载模型")
        else:
            print("⚠️ 警告: 无法恢复模型状态")

        print("✅ 检查点恢复完成")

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
            'evaluation_scores': self.training_stats.get('eval_scores', []),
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

