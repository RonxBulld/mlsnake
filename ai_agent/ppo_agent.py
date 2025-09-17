"""
PPO (Proximal Policy Optimization) 代理实现

该模块实现了PPO算法的核心组件：
- PPO代理类
- 策略更新算法
- 优势函数计算
- 截断重要性采样
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import namedtuple
from typing import Tuple, List, Optional, Dict, Any
import copy
import os

from .ppo_network import PPOActorCritic, PPOBuffer
from .multi_channel_state import MultiChannelStatePreprocessor


class PPOAgent:
    """
    PPO (Proximal Policy Optimization) 代理

    实现近端策略优化算法，具有更好的稳定性和样本效率
    """

    def __init__(
        self,
        input_channels: int,
        height: int,
        width: int,
        num_actions: int = 3,
        hidden_size: int = 256,
        use_shared_extractor: bool = True,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_loss_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 4,
        batch_size: int = 64,
        learning_rate: float = 3e-4,
        device: str = 'auto',
        # 状态预处理参数
        use_distance_channel: bool = True,
        use_danger_channel: bool = True,
        use_attraction_channel: bool = True,
        use_direction_channel: bool = True,
        use_history_channel: bool = True,
        history_length: int = 3
    ):
        """
        初始化PPO代理

        Args:
            input_channels: 输入通道数
            height: 网格高度
            width: 网格宽度
            num_actions: 动作数量
            hidden_size: 隐藏层大小
            use_shared_extractor: 是否使用共享特征提取器
            gamma: 折扣因子
            gae_lambda: GAE参数
            clip_epsilon: PPO裁剪参数
            value_loss_coef: 价值损失系数
            entropy_coef: 熵正则化系数
            max_grad_norm: 最大梯度范数
            ppo_epochs: PPO更新轮数
            batch_size: 批次大小
            learning_rate: 学习率
            device: 计算设备
            use_distance_channel: 是否使用距离通道
            use_danger_channel: 是否使用危险通道
            use_attraction_channel: 是否使用食物吸引力通道
            use_direction_channel: 是否使用方向通道
            use_history_channel: 是否使用历史通道
            history_length: 历史长度
        """
        self.height = height
        self.width = width
        self.num_actions = num_actions
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size

        # 设备设置
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # 状态预处理器
        self.state_preprocessor = MultiChannelStatePreprocessor(
            width=width,
            height=height,
            use_distance_channel=use_distance_channel,
            use_danger_channel=use_danger_channel,
            use_attraction_channel=use_attraction_channel,
            use_direction_channel=use_direction_channel,
            use_history_channel=use_history_channel,
            history_length=history_length
        )

        # 获取实际输入通道数
        actual_input_channels = self.state_preprocessor.num_channels

        # 创建Actor-Critic网络
        self.policy_net = PPOActorCritic(
            actual_input_channels, height, width, num_actions,
            hidden_size, use_shared_extractor
        ).to(self.device)

        # 优化器
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10000, gamma=0.9)

        # 经验缓冲区
        self.buffer = PPOBuffer()

        # 训练统计
        self.steps = 0
        self.episodes = 0
        self.total_reward = 0

        # 动作映射
        self.action_mapping = {
            0: 'left',    # 左转
            1: 'right',   # 右转
            2: 'straight' # 直行
        }

    def select_action(self, state: np.ndarray, training: bool = True) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """
        根据当前状态选择动作

        Args:
            state: 当前状态
            training: 是否为训练模式

        Returns:
            (action, log_prob, value)
        """
        # 预处理状态
        state_tensor = self.state_preprocessor.preprocess_state({'grid': state}).to(self.device)
        state_tensor = state_tensor.unsqueeze(0)  # 添加批次维度

        with torch.no_grad():
            # 获取动作概率和状态价值
            action_logits, state_value = self.policy_net(state_tensor)
            action_probs = F.softmax(action_logits, dim=-1)

            # 采样动作
            action_dist = torch.distributions.Categorical(action_probs)
            action = action_dist.sample()
            log_prob = action_dist.log_prob(action)

        return action.item(), log_prob, state_value.squeeze()

    def store_experience(self, state: np.ndarray, action: int, log_prob: torch.Tensor,
                        reward: float, value: torch.Tensor, done: bool):
        """
        存储经验到缓冲区

        Args:
            state: 状态
            action: 动作
            log_prob: 动作对数概率
            reward: 奖励
            value: 状态价值
            done: 是否结束
        """
        # 预处理状态
        state_tensor = self.state_preprocessor.preprocess_state({'grid': state})

        self.buffer.store(state_tensor, action, log_prob, reward, value, done)

    def train_step(self) -> Optional[Dict[str, float]]:
        """
        执行一次训练步骤

        Returns:
            训练指标字典
        """
        if len(self.buffer) == 0:
            return None

        # 获取训练数据
        states, actions, old_log_probs, rewards, values, dones = self.buffer.get_data()

        # 移动到设备
        states = states.to(self.device)
        actions = actions.to(self.device)
        old_log_probs = old_log_probs.to(self.device)
        rewards = rewards.to(self.device)
        values = values.to(self.device)
        dones = dones.to(self.device)

        # 计算GAE优势函数
        advantages, returns = self._compute_gae_advantages(rewards, values, dones)

        # 多轮PPO更新
        policy_losses = []
        value_losses = []
        entropy_losses = []
        total_losses = []

        for _ in range(self.ppo_epochs):
            # 批量训练
            indices = torch.randperm(len(states))

            for start_idx in range(0, len(states), self.batch_size):
                end_idx = min(start_idx + self.batch_size, len(states))
                batch_indices = indices[start_idx:end_idx]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # 计算新策略的动作概率
                new_action_logits, new_values = self.policy_net(batch_states)
                new_log_probs = self.policy_net.get_action_log_probs(batch_states, batch_actions)
                new_values = new_values.squeeze(-1)

                # 计算熵
                action_probs = F.softmax(new_action_logits, dim=-1)
                entropy = -(action_probs * torch.log(action_probs + 1e-8)).sum(dim=-1).mean()

                # 计算重要性采样比率
                ratios = torch.exp(new_log_probs - batch_old_log_probs)

                # 计算裁剪后的策略损失
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # 计算价值损失
                value_loss = F.mse_loss(new_values, batch_returns)

                # 总损失
                total_loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy

                # 反向传播
                self.optimizer.zero_grad()
                total_loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)

                self.optimizer.step()

                # 记录损失
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy.item())
                total_losses.append(total_loss.item())

        # 更新学习率
        self.scheduler.step()

        # 清空缓冲区
        self.buffer.clear()

        # 计算平均指标
        metrics = {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy_loss': np.mean(entropy_losses),
            'total_loss': np.mean(total_losses),
            'mean_advantage': advantages.mean().item(),
            'mean_return': returns.mean().item()
        }

        self.steps += 1

        return metrics

    def _compute_gae_advantages(self, rewards: torch.Tensor, values: torch.Tensor,
                               dones: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算GAE (Generalized Advantage Estimation) 优势函数

        Args:
            rewards: 奖励序列
            values: 价值序列
            dones: 结束标志序列

        Returns:
            (advantages, returns)
        """
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)

        # 最后一个状态的价值设为0
        next_value = 0
        next_advantage = 0

        for t in reversed(range(len(rewards))):
            if dones[t]:
                next_value = 0
                next_advantage = 0

            # 计算TD误差
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]

            # 计算GAE优势
            advantages[t] = delta + self.gamma * self.gae_lambda * next_advantage * (1 - dones[t])

            # 计算回报
            returns[t] = advantages[t] + values[t]

            # 更新下一个状态的值
            next_value = values[t]
            next_advantage = advantages[t]

        # 标准化优势函数
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages, returns

    def save_model(self, filepath: str):
        """保存模型"""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'steps': self.steps,
            'episodes': self.episodes,
            'state_preprocessor': self.state_preprocessor
        }, filepath)

    def load_model(self, filepath: str):
        """加载模型"""
        checkpoint = torch.load(filepath)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.steps = checkpoint['steps']
        self.episodes = checkpoint['episodes']
        self.state_preprocessor = checkpoint['state_preprocessor']

    def get_stats(self) -> Dict[str, Any]:
        """获取代理统计信息"""
        return {
            'steps': self.steps,
            'episodes': self.episodes,
            'device': str(self.device),
            'input_channels': self.state_preprocessor.num_channels,
            'gamma': self.gamma,
            'gae_lambda': self.gae_lambda,
            'clip_epsilon': self.clip_epsilon,
            'ppo_epochs': self.ppo_epochs,
            'batch_size': self.batch_size,
            'channel_info': self.state_preprocessor.get_channel_info()
        }

    def reset_episode(self):
        """重置episode相关状态"""
        self.state_preprocessor.reset_history()
        self.buffer.clear()
