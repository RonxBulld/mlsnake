"""
CNN网络架构 - 贪吃蛇游戏AI代理

该模块定义了用于贪吃蛇游戏的卷积神经网络架构，
专门设计用于处理二维网格游戏状态输入。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ResidualBlock(nn.Module):
    """
    残差块 - 增强特征提取能力
    """
    def __init__(self, channels: int):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x += residual  # 残差连接
        x = F.relu(x)
        return x


class SnakeCNN(nn.Module):
    """
    贪吃蛇游戏的CNN网络架构 (优化版)

    输入: 二维网格状态 (batch_size, 8, height, width)
    输出: 3个动作的Q值 (batch_size, 3)

    优化特性：
    - 残差连接增强梯度流动
    - 注意力机制聚焦重要区域
    - 更大的网络容量
    - 包含方向信息编码
    """

    def __init__(self, input_height: int, input_width: int, num_actions: int = 3, input_channels: int = 8):
        """
        初始化CNN网络

        Args:
            input_height: 输入网格高度
            input_width: 输入网格宽度
            num_actions: 动作数量（默认3: left, right, straight）
            input_channels: 输入通道数（默认3，根据预处理器类型调整）
        """
        super(SnakeCNN, self).__init__()

        self.input_height = input_height
        self.input_width = input_width
        self.num_actions = num_actions
        self.input_channels = input_channels

        # 卷积层1: 输入通道可变 -> 输出通道64, 更大的初始容量
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        # 卷积层2: 64 -> 128通道
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        # 残差块增强特征提取
        self.res_block1 = ResidualBlock(128)
        self.res_block2 = ResidualBlock(128)

        # 卷积层3: 128 -> 256通道，进一步提取特征
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        # 池化层: 2x2最大池化，减少特征图尺寸
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # 注意力机制
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(256, 256 // 16, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(256 // 16, 256, kernel_size=1),
            nn.Sigmoid()
        )

        # 计算全连接层输入尺寸
        # 经过3次卷积（保持尺寸）和2次池化（尺寸减半）
        pooled_height = input_height // 4  # 2^2 = 4
        pooled_width = input_width // 4

        # 如果输入尺寸不能被4整除，需要调整计算
        if input_height % 4 != 0 or input_width % 4 != 0:
            # 使用自适应池化来处理任意尺寸
            self.adaptive_pool = nn.AdaptiveAvgPool2d((pooled_height, pooled_width))
            fc_input_size = 256 * pooled_height * pooled_width  # 更新为256通道
        else:
            self.adaptive_pool = None
            fc_input_size = 256 * pooled_height * pooled_width

        # 全连接层（更大的网络容量）
        self.fc1 = nn.Linear(fc_input_size, 1024)
        self.dropout1 = nn.Dropout(0.4)  # 增加dropout防止过拟合

        self.fc2 = nn.Linear(1024, 512)
        self.dropout2 = nn.Dropout(0.4)

        self.fc3 = nn.Linear(512, 256)
        self.dropout3 = nn.Dropout(0.3)

        self.fc4 = nn.Linear(256, num_actions)

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化网络权重参数

        使用Kaiming正态分布初始化卷积层权重，使用常数初始化偏置。
        这种初始化方法有助于缓解梯度消失问题，提高网络训练稳定性。

        初始化策略：
        - 卷积层：Kaiming正态分布（fan_out模式），偏置初始化为0
        - 批归一化层：权重初始化为1，偏置初始化为0
        - 全连接层：Kaiming正态分布（fan_in模式），偏置初始化为0
        """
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
        前向传播 (优化版)

        Args:
            x: 输入张量，形状为 (batch_size, 3, height, width)

        Returns:
            Q值输出，形状为 (batch_size, num_actions)
        """
        # 卷积层1 + 批归一化 + ReLU + 池化
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # 卷积层2 + 批归一化 + ReLU
        x = F.relu(self.bn2(self.conv2(x)))

        # 残差块增强特征提取
        x = self.res_block1(x)
        x = self.res_block2(x)

        # 卷积层3 + 批归一化 + 池化
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # 注意力机制
        attention_weights = self.attention(x)
        x = x * attention_weights

        # 自适应池化（如果需要）
        if self.adaptive_pool is not None:
            x = self.adaptive_pool(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层（4层深度网络）
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)

        x = F.relu(self.fc2(x))
        x = self.dropout2(x)

        x = F.relu(self.fc3(x))
        x = self.dropout3(x)

        # 输出层（不使用激活函数，因为是Q值）
        x = self.fc4(x)
        return x


class SnakeCNNDueling(nn.Module):
    """
    Dueling DQN架构 - 分离状态价值和动作优势

    这种架构将Q值分解为:
    Q(s,a) = V(s) + A(s,a)
    其中V(s)是状态价值，A(s,a)是动作优势

    输入: 二维网格状态 (batch_size, 8, height, width)
    输出: 3个动作的Q值 (batch_size, 3)
    """

    def __init__(self, input_height: int, input_width: int, num_actions: int = 3, input_channels: int = 8):
        super(SnakeCNNDueling, self).__init__()

        self.input_height = input_height
        self.input_width = input_width
        self.num_actions = num_actions
        self.input_channels = input_channels

        # 特征提取层（与基础CNN相同）
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # 计算特征层输出尺寸
        pooled_height = input_height // 4
        pooled_width = input_width // 4

        if input_height % 4 != 0 or input_width % 4 != 0:
            self.adaptive_pool = nn.AdaptiveAvgPool2d((pooled_height, pooled_width))
            feature_size = 128 * pooled_height * pooled_width
        else:
            self.adaptive_pool = None
            feature_size = 128 * pooled_height * pooled_width

        # 价值流 (Value Stream)
        self.value_fc1 = nn.Linear(feature_size, 256)
        self.value_dropout = nn.Dropout(0.3)
        self.value_fc2 = nn.Linear(256, 1)  # 输出单个价值

        # 优势流 (Advantage Stream)
        self.advantage_fc1 = nn.Linear(feature_size, 256)
        self.advantage_dropout = nn.Dropout(0.3)
        self.advantage_fc2 = nn.Linear(256, num_actions)  # 输出每个动作的优势

        self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重"""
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
        Dueling DQN前向传播

        Args:
            x: 输入张量，形状为 (batch_size, 3, height, width)

        Returns:
            Q值输出，形状为 (batch_size, num_actions)
        """
        # 特征提取（与基础CNN相同）
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))

        if self.adaptive_pool is not None:
            x = self.adaptive_pool(x)

        x = x.view(x.size(0), -1)

        # 价值流
        value = F.relu(self.value_fc1(x))
        value = self.value_dropout(value)
        value = self.value_fc2(value)  # (batch_size, 1)

        # 优势流
        advantage = F.relu(self.advantage_fc1(x))
        advantage = self.advantage_dropout(advantage)
        advantage = self.advantage_fc2(advantage)  # (batch_size, num_actions)

        # 组合Q值: Q = V + (A - mean(A))
        # 这样可以确保优势的平均值为0，价值表示平均Q值
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_values


def create_snake_cnn(input_height: int, input_width: int, num_actions: int = 3,
                     use_dueling: bool = False, use_enhanced: bool = True,
                     input_channels: int = 8) -> nn.Module:
    """
    创建贪吃蛇CNN网络的工厂函数

    Args:
        input_height: 输入网格高度
        input_width: 输入网格宽度
        num_actions: 动作数量
        use_dueling: 是否使用Dueling DQN架构
        use_enhanced: 是否使用增强版网络架构（残差连接+注意力）
        input_channels: 输入通道数（根据预处理器类型调整）

    Returns:
        CNN网络模型
    """
    if use_dueling:
        return SnakeCNNDueling(input_height, input_width, num_actions, input_channels)
    else:
        return SnakeCNN(input_height, input_width, num_actions, input_channels)


# 测试代码
if __name__ == "__main__":
    # 测试不同尺寸的输入
    test_configs = [
        (10, 10),  # 小网格
        (20, 20),  # 中等网格
        (32, 32),  # 大网格
        (15, 25),  # 不规则尺寸
    ]

    # 测试不同输入通道数的配置
    channel_configs = [3, 4, 8]  # 3为向后兼容，4为旧版本，8为新版本（4个方向通道）

    for height, width in test_configs:
        print(f"\n测试网格尺寸: {height}x{width}")

        for channels in channel_configs:
            print(f"\n  测试{channels}通道输入:")

            # 测试基础CNN
            model = create_snake_cnn(height, width, use_dueling=False, input_channels=channels)
            print(f"    基础CNN参数数量: {sum(p.numel() for p in model.parameters())}")

            # 测试Dueling CNN
            dueling_model = create_snake_cnn(height, width, use_dueling=True, input_channels=channels)
            print(f"    Dueling CNN参数数量: {sum(p.numel() for p in dueling_model.parameters())}")

            # 测试前向传播
            batch_size = 4
            x = torch.randn(batch_size, channels, height, width)

            with torch.no_grad():
                output = model(x)
                dueling_output = dueling_model(x)

            print(f"    输入形状: {x.shape} ({channels}通道)")
            print(f"    基础CNN输出形状: {output.shape}")
            print(f"    Dueling CNN输出形状: {dueling_output.shape}")
            assert output.shape == (batch_size, 3), f"输出形状错误: {output.shape}"
            assert dueling_output.shape == (batch_size, 3), f"Dueling输出形状错误: {dueling_output.shape}"

    print("\n✅ 所有网络架构测试通过!")
