"""
优先经验回放 (Prioritized Experience Replay) 缓冲区

该模块实现了PER算法的核心组件：
- 优先级采样
- 重要性采样权重
- TD误差更新优先级
"""

import torch
import numpy as np
from collections import namedtuple
import random
from typing import Tuple, List, Optional


# 带优先级的经验元组
PrioritizedExperience = namedtuple('PrioritizedExperience',
                                  ['state', 'action', 'reward', 'next_state', 'done', 'priority'])


class PrioritizedReplayBuffer:
    """
    优先经验回放缓冲区

    基于TD误差的优先级来采样经验，提高样本效率
    """

    def __init__(self,
                 capacity: int = 10000,
                 alpha: float = 0.6,
                 beta: float = 0.4,
                 beta_increment: float = 1e-4,
                 epsilon: float = 1e-6):
        """
        初始化优先经验回放缓冲区

        Args:
            capacity: 缓冲区容量
            alpha: 优先级指数，控制采样偏差 (0=均匀采样, 1=完全按优先级)
            beta: 重要性采样权重指数，控制权重偏差纠正
            beta_increment: beta的增量，用于annealing
            epsilon: 最小优先级，避免0优先级
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = epsilon

        # 存储经验和优先级
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0

        # 用于计算重要性采样权重
        self.max_priority = 1.0

    def push(self, state, action, reward, next_state, done, priority=None):
        """
        添加经验到缓冲区

        Args:
            state: 当前状态
            action: 执行动作
            reward: 奖励
            next_state: 下一状态
            done: 是否结束
            priority: 优先级 (如果为None，使用max_priority)
        """
        if priority is None:
            priority = self.max_priority

        # 创建经验对象
        experience = PrioritizedExperience(state, action, reward, next_state, done, priority)

        if self.size < self.capacity:
            self.buffer.append(experience)
            self.priorities[self.size] = priority ** self.alpha
            self.size += 1
        else:
            # 替换最旧的经验
            self.buffer[self.position] = experience
            self.priorities[self.position] = priority ** self.alpha

        self.position = (self.position + 1) % self.capacity

        # 更新最大优先级
        if priority > self.max_priority:
            self.max_priority = priority

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                              torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
        """
        优先级采样批次经验

        Returns:
            (states, actions, rewards, next_states, dones, weights, indices)
        """
        if self.size < batch_size:
            return None

        # 计算采样概率
        priorities = self.priorities[:self.size]
        probs = priorities / priorities.sum()

        # 优先级采样
        indices = np.random.choice(self.size, batch_size, p=probs, replace=False)

        # 获取采样经验
        batch = [self.buffer[idx] for idx in indices]
        batch = PrioritizedExperience(*zip(*batch))

        # 转换为张量
        states = torch.stack([self._preprocess_state(s) for s in batch.state])
        actions = torch.LongTensor(batch.action).unsqueeze(1)
        rewards = torch.FloatTensor(batch.reward).unsqueeze(1)
        next_states = torch.stack([self._preprocess_state(s) for s in batch.next_state])
        dones = torch.FloatTensor(batch.done).unsqueeze(1)

        # 计算重要性采样权重
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights = weights / weights.max()  # 归一化
        weights = torch.FloatTensor(weights).unsqueeze(1)

        # 更新beta
        self.beta = min(1.0, self.beta + self.beta_increment)

        return states, actions, rewards, next_states, dones, weights, indices

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        """
        更新经验的优先级

        Args:
            indices: 经验在缓冲区中的索引
            priorities: 新的优先级值
        """
        for idx, priority in zip(indices, priorities):
            priority = max(priority + self.epsilon, self.epsilon)  # 避免零优先级
            self.priorities[idx] = priority ** self.alpha

            # 更新最大优先级
            if priority > self.max_priority:
                self.max_priority = priority

    def _preprocess_state(self, state) -> torch.Tensor:
        """
        预处理状态为张量格式
        """
        if isinstance(state, torch.Tensor):
            return state

        if not isinstance(state, np.ndarray):
            state = np.array(state)

        # 添加批次和通道维度
        if state.ndim == 2:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0)
        elif state.ndim == 4 and state.shape[0] == 1 and state.shape[1] == 1:
            state_tensor = torch.FloatTensor(state)
        else:
            state_tensor = torch.FloatTensor(state)
            while state_tensor.ndim < 4:
                state_tensor = state_tensor.unsqueeze(0)

        return state_tensor.squeeze(0)  # 移除批次维度用于批处理

    def __len__(self) -> int:
        """返回缓冲区大小"""
        return self.size

    def get_stats(self) -> dict:
        """获取缓冲区统计信息"""
        return {
            'size': self.size,
            'capacity': self.capacity,
            'max_priority': self.max_priority,
            'beta': self.beta,
            'alpha': self.alpha
        }
