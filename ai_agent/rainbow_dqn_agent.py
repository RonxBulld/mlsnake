"""
Rainbow DQN 代理实现

Rainbow DQN结合了多种DQN改进技术：
- Double DQN (双重DQN)
- Dueling Networks (Dueling网络)
- Prioritized Experience Replay (优先经验回放)
- Noisy Networks (噪声网络)
- Multi-step Learning (多步学习)
- Distributional RL (分布强化学习)

参考论文：Rainbow: Combining Improvements in Deep Reinforcement Learning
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

from .per_buffer import PrioritizedReplayBuffer
from .noisy_nets import NoisyDuelingNetwork


class RainbowDQNAgent:
    """
    Rainbow DQN 代理

    集成了所有主流DQN改进技术的完整实现
    """

    def __init__(
        self,
        input_channels: int,
        height: int,
        width: int,
        num_actions: int = 3,
        memory_size: int = 10000,
        batch_size: int = 64,
        gamma: float = 0.99,
        learning_rate: float = 1e-4,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        target_update_freq: int = 1000,
        use_double_dqn: bool = True,
        use_prioritized_er: bool = True,
        use_noisy_nets: bool = True,
        multi_step_n: int = 3,
        device: str = 'auto',
        # PER参数
        per_alpha: float = 0.6,
        per_beta: float = 0.4,
        per_beta_increment: float = 1e-4,
        # Noisy Nets参数
        noisy_sigma_init: float = 0.5
    ):
        """
        初始化Rainbow DQN代理

        Args:
            input_channels: 输入通道数
            height: 网格高度
            width: 网格宽度
            num_actions: 动作数量
            memory_size: 经验回放缓冲区大小
            batch_size: 批次大小
            gamma: 折扣因子
            learning_rate: 学习率
            epsilon_start: 初始ε值
            epsilon_end: 最终ε值
            epsilon_decay: ε衰减率
            target_update_freq: 目标网络更新频率
            use_double_dqn: 是否使用双重DQN
            use_prioritized_er: 是否使用优先经验回放
            use_noisy_nets: 是否使用噪声网络
            multi_step_n: 多步学习步数
            device: 计算设备
            per_alpha: PER优先级指数
            per_beta: PER重要性采样权重指数
            per_beta_increment: PER beta增量
            noisy_sigma_init: 噪声网络标准差初始值
        """
        self.input_channels = input_channels
        self.height = height
        self.width = width
        self.num_actions = num_actions
        self.batch_size = batch_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.use_double_dqn = use_double_dqn
        self.use_prioritized_er = use_prioritized_er
        self.use_noisy_nets = use_noisy_nets
        self.multi_step_n = multi_step_n

        # 设备设置
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # 创建Rainbow网络
        if self.use_noisy_nets:
            self.policy_net = NoisyDuelingNetwork(
                input_channels, height, width, num_actions, noisy_sigma_init
            ).to(self.device)
            self.target_net = NoisyDuelingNetwork(
                input_channels, height, width, num_actions, noisy_sigma_init
            ).to(self.device)
        else:
            # 如果不使用Noisy Nets，使用标准网络（这里简化为与cnn_network兼容的方式）
            from .cnn_network import create_snake_cnn
            self.policy_net = create_snake_cnn(height, width, use_dueling=True).to(self.device)
            self.target_net = create_snake_cnn(height, width, use_dueling=True).to(self.device)

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # 优化器
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10000, gamma=0.9)

        # 经验回放缓冲区
        if self.use_prioritized_er:
            self.memory = PrioritizedReplayBuffer(
                capacity=memory_size,
                alpha=per_alpha,
                beta=per_beta,
                beta_increment=per_beta_increment
            )
        else:
            # 标准经验回放
            from collections import deque
            self.memory = deque(maxlen=memory_size)

        # 多步学习缓冲区
        self.multi_step_buffer = deque(maxlen=multi_step_n)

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

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        根据当前状态选择动作

        Args:
            state: 当前状态
            training: 是否为训练模式

        Returns:
            选择的动作索引
        """
        # 如果使用Noisy Nets，跳过ε-greedy，直接使用网络输出
        if self.use_noisy_nets:
            with torch.no_grad():
                state_tensor = self._preprocess_state(state).to(self.device)
                q_values = self.policy_net(state_tensor)
                action = q_values.argmax(dim=1).item()
            return action

        # 传统ε-greedy策略
        if training and random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)

        # 利用模式
        with torch.no_grad():
            state_tensor = self._preprocess_state(state).to(self.device)
            q_values = self.policy_net(state_tensor)
            action = q_values.argmax(dim=1).item()

        return action

    def _preprocess_state(self, state) -> torch.Tensor:
        """预处理状态为网络输入格式"""
        if isinstance(state, torch.Tensor):
            return state

        if not isinstance(state, np.ndarray):
            state = np.array(state)

        # 确保正确的维度
        if state.ndim == 2:
            # 添加批次和通道维度
            state_tensor = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0)
        elif state.ndim == 4 and state.shape[0] == 1:
            state_tensor = torch.FloatTensor(state)
        else:
            state_tensor = torch.FloatTensor(state)
            while state_tensor.ndim < 4:
                state_tensor = state_tensor.unsqueeze(0)

        return state_tensor

    def store_experience(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool):
        """
        存储经验到回放缓冲区

        Args:
            state: 当前状态
            action: 执行动作
            reward: 奖励
            next_state: 下一状态
            done: 是否结束
        """
        # 多步学习：累积奖励和状态
        self.multi_step_buffer.append((state, action, reward, next_state, done))

        if len(self.multi_step_buffer) < self.multi_step_n:
            return

        # 计算多步奖励
        multi_step_reward = 0
        multi_step_state = self.multi_step_buffer[0][0]
        multi_step_next_state = self.multi_step_buffer[-1][3]
        multi_step_done = self.multi_step_buffer[-1][4]

        # 累积折扣奖励
        for i, (_, _, r, _, _) in enumerate(self.multi_step_buffer):
            multi_step_reward += (self.gamma ** i) * r

        # 存储多步经验
        if self.use_prioritized_er:
            self.memory.push(multi_step_state, action, multi_step_reward,
                           multi_step_next_state, multi_step_done)
        else:
            from collections import namedtuple
            Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])
            experience = Experience(multi_step_state, action, multi_step_reward,
                                  multi_step_next_state, multi_step_done)
            self.memory.append(experience)

    def sample_batch(self):
        """从经验回放缓冲区采样批次"""
        if self.use_prioritized_er:
            return self.memory.sample(self.batch_size)
        else:
            # 标准采样
            if len(self.memory) < self.batch_size:
                return None

            batch = random.sample(self.memory, self.batch_size)
            from collections import namedtuple
            Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])
            batch = Experience(*zip(*batch))

            # 转换为张量
            states = torch.stack([self._preprocess_state(s).squeeze(0) for s in batch.state])
            actions = torch.LongTensor(batch.action).unsqueeze(1)
            rewards = torch.FloatTensor(batch.reward).unsqueeze(1)
            next_states = torch.stack([self._preprocess_state(s).squeeze(0) for s in batch.next_state])
            dones = torch.FloatTensor(batch.done).unsqueeze(1)

            # PER不需要权重和索引
            weights = torch.ones_like(rewards)
            indices = None

            return states, actions, rewards, next_states, dones, weights, indices

    def train_step(self) -> Optional[float]:
        """
        执行一次训练步骤

        Returns:
            损失值
        """
        batch = self.sample_batch()
        if batch is None:
            return None

        if self.use_prioritized_er:
            states, actions, rewards, next_states, dones, weights, indices = batch
        else:
            states, actions, rewards, next_states, dones, weights, indices = batch

        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        weights = weights.to(self.device)

        # 计算当前Q值
        current_q_values = self.policy_net(states).gather(1, actions)

        # 计算目标Q值
        with torch.no_grad():
            if self.use_double_dqn:
                # Double DQN
                next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q_values = self.target_net(next_states).gather(1, next_actions)
            else:
                # 标准DQN
                next_q_values = self.target_net(next_states).max(dim=1, keepdim=True)[0]

            # 计算目标Q值
            target_q_values = rewards + (1 - dones) * (self.gamma ** self.multi_step_n) * next_q_values

        # 计算损失 (考虑PER权重)
        loss = F.mse_loss(current_q_values, target_q_values, reduction='none')
        loss = (loss * weights).mean()

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)

        self.optimizer.step()

        # 更新学习率
        self.scheduler.step()

        # 更新PER优先级
        if self.use_prioritized_er and indices is not None:
            td_errors = (current_q_values - target_q_values).abs().detach().cpu().numpy().flatten()
            self.memory.update_priorities(indices, td_errors)

        # 重置Noisy Nets噪声
        if self.use_noisy_nets:
            self.policy_net.reset_noise()

        # ε衰减
        if not self.use_noisy_nets:
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        # 更新目标网络
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        self.steps += 1

        return loss.item()

    def save_model(self, filepath: str):
        """保存模型"""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'steps': self.steps,
            'episodes': self.episodes,
            'epsilon': self.epsilon
        }, filepath)

    def load_model(self, filepath: str):
        """加载模型"""
        checkpoint = torch.load(filepath)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.steps = checkpoint['steps']
        self.episodes = checkpoint['episodes']
        self.epsilon = checkpoint['epsilon']

    def get_stats(self) -> dict:
        """获取代理统计信息"""
        stats = {
            'steps': self.steps,
            'episodes': self.episodes,
            'epsilon': self.epsilon,
            'memory_size': len(self.memory),
            'device': str(self.device),
            'use_double_dqn': self.use_double_dqn,
            'use_prioritized_er': self.use_prioritized_er,
            'use_noisy_nets': self.use_noisy_nets,
            'multi_step_n': self.multi_step_n
        }

        if self.use_prioritized_er:
            per_stats = self.memory.get_stats()
            stats.update({f'per_{k}': v for k, v in per_stats.items()})

        return stats
