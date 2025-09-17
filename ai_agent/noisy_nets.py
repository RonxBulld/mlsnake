"""
Noisy Networks 噪声网络实现

该模块实现了Noisy Nets算法的核心组件：
- NoisyLinear层：带噪声的全连接层
- 噪声参数初始化和更新
- 探索-利用平衡的自动调节
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Tuple


class NoisyLinear(nn.Module):
    """
    Noisy Linear层

    用参数化的噪声替换传统的ε-greedy探索
    通过学习噪声参数来自动调节探索强度
    """

    def __init__(self, in_features: int, out_features: int, sigma_init: float = 0.017):
        """
        初始化Noisy Linear层

        Args:
            in_features: 输入特征数
            out_features: 输出特征数
            sigma_init: 噪声标准差初始值
        """
        super(NoisyLinear, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.sigma_init = sigma_init

        # 权重参数 (μ和σ)
        self.weight_mu = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.FloatTensor(out_features, in_features))

        # 偏置参数 (μ和σ)
        self.bias_mu = nn.Parameter(torch.FloatTensor(out_features))
        self.bias_sigma = nn.Parameter(torch.FloatTensor(out_features))

        # 注册噪声缓冲区
        self.register_buffer('weight_epsilon', torch.FloatTensor(out_features, in_features))
        self.register_buffer('bias_epsilon', torch.FloatTensor(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        """初始化参数"""
        # 初始化权重μ
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.bias_mu.data.uniform_(-mu_range, mu_range)

        # 初始化权重σ
        self.weight_sigma.data.fill_(self.sigma_init / math.sqrt(self.in_features))
        self.bias_sigma.data.fill_(self.sigma_init / math.sqrt(self.out_features))

    def reset_noise(self):
        """重置噪声参数"""
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)

        # 生成权重噪声
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))

        # 生成偏置噪声
        self.bias_epsilon.copy_(epsilon_out)

    def _scale_noise(self, size: int) -> torch.Tensor:
        """生成缩放噪声"""
        x = torch.randn(size)
        return x.sign().mul_(x.abs().sqrt_())

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        使用μ + σ * ε进行计算，其中ε是噪声
        """
        if self.training:
            # 训练模式：使用噪声参数
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            # 评估模式：使用确定性参数
            weight = self.weight_mu
            bias = self.bias_mu

        return F.linear(input, weight, bias)

    def extra_repr(self) -> str:
        """额外的表示信息"""
        return f'in_features={self.in_features}, out_features={self.out_features}, sigma_init={self.sigma_init}'


class NoisyFactorizedLinear(NoisyLinear):
    """
    Noisy Factorized Linear层

    使用因子化噪声来减少参数数量，提高效率
    """

    def __init__(self, in_features: int, out_features: int, sigma_init: float = 0.4):
        super(NoisyFactorizedLinear, self).__init__(in_features, out_features, sigma_init)

    def reset_noise(self):
        """重置因子化噪声"""
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)

        # 因子化噪声：外积形式
        self.weight_epsilon.copy_(epsilon_out.unsqueeze(-1) * epsilon_in.unsqueeze(0))
        self.bias_epsilon.copy_(epsilon_out)


class NoisyDuelingNetwork(nn.Module):
    """
    Noisy Dueling Network

    结合Noisy Nets和Dueling架构的网络
    """

    def __init__(self, input_channels: int, height: int, width: int,
                 num_actions: int = 3, sigma_init: float = 0.5):
        """
        初始化Noisy Dueling Network

        Args:
            input_channels: 输入通道数
            height: 网格高度
            width: 网格宽度
            num_actions: 动作数量
            sigma_init: 噪声标准差初始值
        """
        super(NoisyDuelingNetwork, self).__init__()

        self.input_channels = input_channels
        self.height = height
        self.width = width
        self.num_actions = num_actions

        # 特征提取卷积层 (共享)
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # 自适应池化到固定大小
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # 计算展平后的特征维度
        conv_output_size = 128 * 4 * 4  # 128 channels * 4 * 4

        # 价值流 (Value Stream) - 状态价值估计
        self.value_fc1 = NoisyLinear(conv_output_size, 512, sigma_init)
        self.value_fc2 = NoisyLinear(512, 1, sigma_init)  # 单个价值输出

        # 优势流 (Advantage Stream) - 动作优势估计
        self.advantage_fc1 = NoisyLinear(conv_output_size, 512, sigma_init)
        self.advantage_fc2 = NoisyLinear(512, num_actions, sigma_init)  # 每个动作的优势

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, channels, height, width)

        Returns:
            Q值 (batch_size, num_actions)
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

        # 价值流
        value = F.relu(self.value_fc1(x))
        value = self.value_fc2(value)  # (batch_size, 1)

        # 优势流
        advantage = F.relu(self.advantage_fc1(x))
        advantage = self.advantage_fc2(advantage)  # (batch_size, num_actions)

        # 组合价值和优势 (Dueling公式)
        # Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)

        return q_values

    def reset_noise(self):
        """重置所有噪声参数"""
        self.value_fc1.reset_noise()
        self.value_fc2.reset_noise()
        self.advantage_fc1.reset_noise()
        self.advantage_fc2.reset_noise()

    def get_q_values(self, x: torch.Tensor) -> torch.Tensor:
        """获取Q值（与forward相同，用于兼容性）"""
        return self.forward(x)
