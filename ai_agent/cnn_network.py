"""
CNN网络架构 - 贪吃蛇游戏AI代理

该模块定义了用于贪吃蛇游戏的卷积神经网络架构，
专门设计用于处理四帧堆叠的二维网格游戏状态输入。

采用Dueling DQN架构：
- Dueling Networks：分别估计状态值V(s)和优势函数A(s,a)
- Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))
- 能够更好地学习状态值和动作优势，提高收敛速度和性能
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class SnakeCNN(nn.Module):
    """
    贪吃蛇游戏的Dueling DQN网络架构

    将Q值分解为状态值V(s)和优势函数A(s,a)：
    Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))

    这有助于网络更好地学习状态值和动作优势，提高收敛速度和性能。

    输入: 四帧堆叠的二维网格 (batch_size, 4, height, width)
    输出: 3个动作的Q值 (batch_size, 3)
    """

    def __init__(self, input_height: int, input_width: int, num_actions: int = 3):
        """
        初始化Dueling DQN网络

        Args:
            input_height: 输入网格高度
            input_width: 输入网格宽度
            num_actions: 动作数量（默认3: left, right, straight）
        """
        super(SnakeCNN, self).__init__()

        self.input_height = input_height
        self.input_width = input_width
        self.num_actions = num_actions

        # 特征提取层（与优化后的基础网络相同）
        self.conv1 = nn.Conv2d(4, 64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # 计算特征层输出尺寸
        pooled_height = input_height // 4
        pooled_width = input_width // 4

        if input_height % 4 != 0 or input_width % 4 != 0:
            self.adaptive_pool = nn.AdaptiveAvgPool2d((pooled_height, pooled_width))
        else:
            self.adaptive_pool = None

        feature_size = 256 * pooled_height * pooled_width

        # 状态值流 (Value Stream) - 估计V(s)
        self.value_fc1 = nn.Linear(feature_size, 256)
        self.value_dropout = nn.Dropout(0.3)
        self.value_fc2 = nn.Linear(256, 1)  # 输出单个状态值

        # 优势流 (Advantage Stream) - 估计A(s,a)
        self.advantage_fc1 = nn.Linear(feature_size, 256)
        self.advantage_dropout = nn.Dropout(0.3)
        self.advantage_fc2 = nn.Linear(256, num_actions)  # 输出每个动作的优势值

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化网络权重参数"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播 - Dueling架构

        Args:
            x: 输入张量，形状为 (batch_size, 4, height, width)

        Returns:
            Q值输出，形状为 (batch_size, num_actions)
        """
        # 特征提取（与基础网络相同）
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))

        if self.adaptive_pool is not None:
            x = self.adaptive_pool(x)

        x = x.view(x.size(0), -1)

        # 状态值流
        value = F.relu(self.value_fc1(x))
        value = self.value_dropout(value)
        value = self.value_fc2(value)  # V(s)

        # 优势流
        advantage = F.relu(self.advantage_fc1(x))
        advantage = self.advantage_dropout(advantage)
        advantage = self.advantage_fc2(advantage)  # A(s,a)

        # Dueling组合: Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))
        # 减去平均优势值确保算法的唯一性
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)

        return q_values




def create_snake_cnn(input_height: int, input_width: int, num_actions: int = 3) -> nn.Module:
    """
    创建贪吃蛇Dueling DQN网络的工厂函数

    Args:
        input_height: 输入网格高度
        input_width: 输入网格宽度
        num_actions: 动作数量（默认3）

    Returns:
        Dueling DQN网络模型（4通道输入）
    """
    return SnakeCNN(input_height, input_width, num_actions)


# 测试代码
if __name__ == "__main__":
    # 测试不同尺寸的输入
    test_configs = [
        (10, 10),  # 小网格
        (20, 20),  # 中等网格
        (32, 32),  # 大网格
        (15, 25),  # 不规则尺寸
    ]

    for height, width in test_configs:
        print(f"\n测试网格尺寸: {height}x{width}")

        # 创建简化CNN网络
        model = create_snake_cnn(height, width, num_actions=3)
        print(f"  网络参数数量: {sum(p.numel() for p in model.parameters())}")

        # 测试前向传播（4通道输入）
        batch_size = 4
        x = torch.randn(batch_size, 4, height, width)  # 4帧堆叠

        with torch.no_grad():
            output = model(x)

        print(f"  输入形状: {x.shape} (4帧堆叠)")
        print(f"  输出形状: {output.shape}")
        assert output.shape == (batch_size, 3), f"输出形状错误: {output.shape}"

        # 验证输出范围合理（Q值应该有正有负）
        print(f"  输出范围: [{output.min():.3f}, {output.max():.3f}]")

    print("\n✅ 简化CNN网络测试通过!")
    print("🎉 重构完成：网络架构大幅简化，专注4通道输入，无复杂特征工程!")




# 测试代码
if __name__ == "__main__":
    # 测试Dueling CNN网络
    test_configs = [
        (10, 10),  # 小网格
        (20, 20),  # 中等网格
        (15, 25),  # 不规则尺寸
    ]

    print("🧠 测试Dueling DQN网络架构")
    print("=" * 50)

    for height, width in test_configs:
        print(f"\n🎯 测试网格尺寸: {height}x{width}")

        # 创建Dueling CNN网络
        model = create_snake_cnn(height, width, num_actions=3)
        params_count = sum(p.numel() for p in model.parameters())
        print(f"  参数数量: {params_count:,}")

        # 测试前向传播
        batch_size = 4
        x = torch.randn(batch_size, 4, height, width)

        with torch.no_grad():
            output = model(x)

        print(f"  输入形状: {x.shape}")
        print(f"  输出形状: {output.shape}")

        # 验证输出合理性
        print(f"  Q值范围: [{output.min():.3f}, {output.max():.3f}]")

        assert output.shape == (batch_size, 3), f"输出形状错误: {output.shape}"

        # 验证Dueling架构的特性
        # 在Dueling中，所有动作的Q值应该相对于状态值有所不同
        q_values = output[0]  # 第一个样本的Q值
        state_value = q_values.mean()  # 近似状态值
        advantages = q_values - state_value  # 优势值
        print(f"  状态值估计: {state_value:.3f}")
        print(f"  优势值范围: [{advantages.min():.3f}, {advantages.max():.3f}]")

    print("\n✅ Dueling DQN网络测试通过!")
    print("🎉 采用Dueling架构：更好地分离状态值和动作优势!")
