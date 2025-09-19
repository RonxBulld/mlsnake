"""
CNN网络架构 - 贪吃蛇游戏AI代理

该模块定义了用于贪吃蛇游戏的卷积神经网络架构，
专门设计用于处理四帧堆叠的二维网格游戏状态输入。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class SimpleSnakeCNN(nn.Module):
    """
    贪吃蛇游戏的简化CNN网络架构

    完全放弃手动特征工程，直接处理四帧堆叠的二维网格数据。
    输入: 四帧堆叠的二维网格 (batch_size, 4, height, width)
    输出: 3个动作的Q值 (batch_size, 3)

    架构特点：
    - 4通道输入（4帧原始游戏盘面）
    - 简化卷积层设计
    - 标准的全连接层
    - 无复杂的特征工程
    """

    def __init__(self, input_height: int, input_width: int, num_actions: int = 3):
        """
        初始化简化CNN网络

        Args:
            input_height: 输入网格高度
            input_width: 输入网格宽度
            num_actions: 动作数量（默认3: left, right, straight）
        """
        super(SimpleSnakeCNN, self).__init__()

        self.input_height = input_height
        self.input_width = input_width
        self.num_actions = num_actions

        # 卷积层1: 4通道输入 -> 32通道输出
        self.conv1 = nn.Conv2d(4, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # 卷积层2: 32 -> 64通道
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # 卷积层3: 64 -> 128通道
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # 池化层: 2x2最大池化
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # 计算全连接层输入尺寸
        # 经过3次卷积（保持尺寸）和2次池化（尺寸减半）
        pooled_height = input_height // 4  # 2^2 = 4
        pooled_width = input_width // 4

        # 如果输入尺寸不能被4整除，使用自适应池化
        if input_height % 4 != 0 or input_width % 4 != 0:
            self.adaptive_pool = nn.AdaptiveAvgPool2d((pooled_height, pooled_width))
            fc_input_size = 128 * pooled_height * pooled_width
        else:
            self.adaptive_pool = None
            fc_input_size = 128 * pooled_height * pooled_width

        # 全连接层
        self.fc1 = nn.Linear(fc_input_size, 256)
        self.dropout1 = nn.Dropout(0.3)

        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.3)

        self.fc3 = nn.Linear(128, num_actions)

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
        前向传播

        Args:
            x: 输入张量，形状为 (batch_size, 4, height, width)

        Returns:
            Q值输出，形状为 (batch_size, num_actions)
        """
        # 卷积层1 + 批归一化 + ReLU + 池化
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # 卷积层2 + 批归一化 + ReLU + 池化
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # 卷积层3 + 批归一化 + ReLU
        x = F.relu(self.bn3(self.conv3(x)))

        # 自适应池化（如果需要）
        if self.adaptive_pool is not None:
            x = self.adaptive_pool(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)

        x = F.relu(self.fc2(x))
        x = self.dropout2(x)

        # 输出层（不使用激活函数，因为是Q值）
        x = self.fc3(x)
        return x




def create_snake_cnn(input_height: int, input_width: int, num_actions: int = 3) -> nn.Module:
    """
    创建贪吃蛇CNN网络的工厂函数

    Args:
        input_height: 输入网格高度
        input_width: 输入网格宽度
        num_actions: 动作数量（默认3）

    Returns:
        简化的CNN网络模型（4通道输入）
    """
    return SimpleSnakeCNN(input_height, input_width, num_actions)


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
