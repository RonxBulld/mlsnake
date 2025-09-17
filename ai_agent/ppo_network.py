"""
PPO (Proximal Policy Optimization) 网络架构

该模块实现了PPO算法的核心网络组件：
- Actor网络：策略网络，输出动作概率分布
- Critic网络：价值网络，输出状态价值估计
- Actor-Critic架构：共享特征提取器的完整架构
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional
import math


class PPOActor(nn.Module):
    """
    PPO Actor网络

    负责学习策略，输出动作的概率分布
    """

    def __init__(self, input_channels: int, height: int, width: int,
                 num_actions: int, hidden_size: int = 256):
        """
        初始化Actor网络

        Args:
            input_channels: 输入通道数
            height: 网格高度
            width: 网格宽度
            num_actions: 动作数量
            hidden_size: 隐藏层大小
        """
        super(PPOActor, self).__init__()

        self.input_channels = input_channels
        self.height = height
        self.width = width
        self.num_actions = num_actions

        # 特征提取卷积层
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # 自适应池化
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # 计算展平后的特征维度
        conv_output_size = 128 * 4 * 4

        # 策略头
        self.policy_fc1 = nn.Linear(conv_output_size, hidden_size)
        self.policy_fc2 = nn.Linear(hidden_size, hidden_size)
        self.policy_out = nn.Linear(hidden_size, num_actions)

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入状态 (batch_size, channels, height, width)

        Returns:
            动作概率分布 (batch_size, num_actions)
        """
        # 特征提取
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)

        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)  # 展平

        # 策略网络
        x = F.relu(self.policy_fc1(x))
        x = F.relu(self.policy_fc2(x))
        action_logits = self.policy_out(x)

        return action_logits

    def get_action_probs(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取动作概率分布

        Args:
            x: 输入状态

        Returns:
            动作概率 (batch_size, num_actions)
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def get_action_log_probs(self, x: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        获取指定动作的对数概率

        Args:
            x: 输入状态
            actions: 动作索引 (batch_size,)

        Returns:
            动作对数概率 (batch_size,)
        """
        logits = self.forward(x)
        log_probs = F.log_softmax(logits, dim=-1)
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        return action_log_probs


class PPOCritic(nn.Module):
    """
    PPO Critic网络

    负责学习价值函数，输出状态价值估计
    """

    def __init__(self, input_channels: int, height: int, width: int,
                 hidden_size: int = 256):
        """
        初始化Critic网络

        Args:
            input_channels: 输入通道数
            height: 网格高度
            width: 网格宽度
            hidden_size: 隐藏层大小
        """
        super(PPOCritic, self).__init__()

        self.input_channels = input_channels
        self.height = height
        self.width = width

        # 特征提取卷积层（与Actor共享架构）
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # 自适应池化
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # 计算展平后的特征维度
        conv_output_size = 128 * 4 * 4

        # 价值头
        self.value_fc1 = nn.Linear(conv_output_size, hidden_size)
        self.value_fc2 = nn.Linear(hidden_size, hidden_size)
        self.value_out = nn.Linear(hidden_size, 1)

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入状态 (batch_size, channels, height, width)

        Returns:
            状态价值估计 (batch_size, 1)
        """
        # 特征提取（与Actor相同）
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)

        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)  # 展平

        # 价值网络
        x = F.relu(self.value_fc1(x))
        x = F.relu(self.value_fc2(x))
        state_values = self.value_out(x)

        return state_values


class PPOActorCritic(nn.Module):
    """
    PPO Actor-Critic完整架构

    包含共享特征提取器的Actor和Critic网络
    """

    def __init__(self, input_channels: int, height: int, width: int,
                 num_actions: int, hidden_size: int = 256,
                 use_shared_extractor: bool = True):
        """
        初始化Actor-Critic网络

        Args:
            input_channels: 输入通道数
            height: 网格高度
            width: 网格宽度
            num_actions: 动作数量
            hidden_size: 隐藏层大小
            use_shared_extractor: 是否使用共享特征提取器
        """
        super(PPOActorCritic, self).__init__()

        self.input_channels = input_channels
        self.height = height
        self.width = width
        self.num_actions = num_actions
        self.use_shared_extractor = use_shared_extractor

        if use_shared_extractor:
            # 共享特征提取器
            self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
            self.bn1 = nn.BatchNorm2d(32)

            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
            self.bn2 = nn.BatchNorm2d(64)

            self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
            self.bn3 = nn.BatchNorm2d(128)

            self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

            # 计算特征维度
            conv_output_size = 128 * 4 * 4

            # Actor分支
            self.actor_fc1 = nn.Linear(conv_output_size, hidden_size)
            self.actor_fc2 = nn.Linear(hidden_size, hidden_size)
            self.actor_out = nn.Linear(hidden_size, num_actions)

            # Critic分支
            self.critic_fc1 = nn.Linear(conv_output_size, hidden_size)
            self.critic_fc2 = nn.Linear(hidden_size, hidden_size)
            self.critic_out = nn.Linear(hidden_size, 1)
        else:
            # 分离的Actor和Critic
            self.actor = PPOActor(input_channels, height, width, num_actions, hidden_size)
            self.critic = PPOCritic(input_channels, height, width, hidden_size)

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化网络权重"""
        if self.use_shared_extractor:
            for module in self.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
                elif isinstance(module, nn.Linear):
                    nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                    nn.init.constant_(module.bias, 0)
        else:
            # 分离网络的初始化由各自类处理
            pass

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入状态 (batch_size, channels, height, width)

        Returns:
            (action_logits, state_values)
        """
        if self.use_shared_extractor:
            # 共享特征提取
            features = self._extract_features(x)

            # Actor分支
            actor_features = F.relu(self.actor_fc1(features))
            actor_features = F.relu(self.actor_fc2(actor_features))
            action_logits = self.actor_out(actor_features)

            # Critic分支
            critic_features = F.relu(self.critic_fc1(features))
            critic_features = F.relu(self.critic_fc2(critic_features))
            state_values = self.critic_out(critic_features)

            return action_logits, state_values
        else:
            # 分离网络
            action_logits = self.actor(x)
            state_values = self.critic(x)
            return action_logits, state_values

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """共享特征提取"""
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)

        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)  # 展平

        return x

    def get_action_probs(self, x: torch.Tensor) -> torch.Tensor:
        """获取动作概率分布"""
        if self.use_shared_extractor:
            logits, _ = self.forward(x)
        else:
            logits = self.actor(x)
        return F.softmax(logits, dim=-1)

    def get_state_values(self, x: torch.Tensor) -> torch.Tensor:
        """获取状态价值"""
        if self.use_shared_extractor:
            _, values = self.forward(x)
        else:
            values = self.critic(x)
        return values

    def get_action_log_probs(self, x: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """获取动作对数概率"""
        if self.use_shared_extractor:
            logits, _ = self.forward(x)
        else:
            logits = self.actor(x)

        log_probs = F.log_softmax(logits, dim=-1)
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        return action_log_probs


class PPOBuffer:
    """
    PPO经验缓冲区

    存储一个完整episode的经验用于PPO训练
    """

    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def store(self, state: torch.Tensor, action: int, log_prob: torch.Tensor,
              reward: float, value: torch.Tensor, done: bool):
        """存储经验"""
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def clear(self):
        """清空缓冲区"""
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()

    def get_data(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                               torch.Tensor, torch.Tensor, torch.Tensor]:
        """获取训练数据"""
        states = torch.stack(self.states)
        actions = torch.LongTensor(self.actions)
        old_log_probs = torch.stack(self.log_probs)
        rewards = torch.FloatTensor(self.rewards)
        values = torch.stack(self.values)
        dones = torch.FloatTensor(self.dones)

        return states, actions, old_log_probs, rewards, values, dones

    def __len__(self) -> int:
        return len(self.states)
