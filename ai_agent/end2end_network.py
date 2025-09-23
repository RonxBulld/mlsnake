"""
端到端CNN网络（One-Hot+坐标输入）- ResNet + SPP + Dueling

设计目标：
- 端到端：直接使用 one-hot + 坐标通道输入（不做手工特征）
- 空间敏感：保留空间分辨率，避免过早全局池化
- 稳定训练：使用GroupNorm，RL小批次/非i.i.d.更稳
- 表达增强：引入多尺度池化（SPP）并使用Dueling头
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ConvGNReLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1, groups: int = 8):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        # GroupNorm组数需整除通道数，退化处理：找一个不大于groups的因子
        gn_groups = 1
        for g in range(min(groups, out_channels), 0, -1):
            if out_channels % g == 0:
                gn_groups = g
                break
        self.norm = nn.GroupNorm(gn_groups, out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        self.conv1 = ConvGNReLU(channels, channels, kernel_size=3, stride=1, padding=1, groups=groups)
        # 第二层不激活，残差后再激活
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        gn_groups = 1
        for g in range(min(groups, channels), 0, -1):
            if channels % g == 0:
                gn_groups = g
                break
        self.norm2 = nn.GroupNorm(gn_groups, channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.norm2(out)
        out = out + identity
        out = self.act(out)
        return out


class SpatialPyramidPooling(nn.Module):
    """简化版SPP：多尺度自适应平均池化并拼接。"""
    def __init__(self, pool_sizes: Tuple[Tuple[int, int], ...] = ((1, 1), (2, 2), (4, 4))):
        super().__init__()
        self.pool_sizes = pool_sizes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = []
        for size in self.pool_sizes:
            pooled = F.adaptive_avg_pool2d(x, output_size=size)
            features.append(pooled.flatten(1))  # (N, C*size*size)
        return torch.cat(features, dim=1)


class SnakeEnd2EndNet(nn.Module):
    """
    端到端网络：Conv stem → 残差堆叠 + 下采样 → SPP → Dueling 头。

    输入: (N, in_channels, H, W)，建议 in_channels=22（4帧×5类=20 + 2坐标）
    输出: (N, num_actions)
    """

    def __init__(self, input_height: int, input_width: int, num_actions: int = 3, in_channels: int = 22):
        super().__init__()
        self.input_height = input_height
        self.input_width = input_width
        self.num_actions = num_actions

        # Stem
        self.stem = ConvGNReLU(in_channels, 64, kernel_size=3, stride=1, padding=1)

        # Stage 1 (保持分辨率)
        self.stage1_block1 = ResidualBlock(64)
        self.stage1_block2 = ResidualBlock(64)

        # Downsample 1
        self.down1 = ConvGNReLU(64, 128, kernel_size=3, stride=2, padding=1)

        # Stage 2
        self.stage2_block1 = ResidualBlock(128)
        self.stage2_block2 = ResidualBlock(128)

        # Downsample 2（可选再降一次分辨率，提高感受野）
        self.down2 = ConvGNReLU(128, 128, kernel_size=3, stride=2, padding=1)

        # Stage 3
        self.stage3_block1 = ResidualBlock(128)

        # SPP 多尺度池化
        self.spp = SpatialPyramidPooling(pool_sizes=((1, 1), (2, 2), (4, 4)))

        # 计算SPP输出维度：C * (1*1 + 2*2 + 4*4) = C * 21
        spp_scale = 1 + 4 + 16
        spp_out_features = 128 * spp_scale

        # Dueling 头
        hidden = 256
        self.fc = nn.Sequential(
            nn.Linear(spp_out_features, hidden),
            nn.ReLU(inplace=True)
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1)
        )
        self.adv_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_actions)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if getattr(m, 'bias', None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, H, W)
        x = self.stem(x)
        x = self.stage1_block1(x)
        x = self.stage1_block2(x)

        x = self.down1(x)
        x = self.stage2_block1(x)
        x = self.stage2_block2(x)

        x = self.down2(x)
        x = self.stage3_block1(x)

        x = self.spp(x)
        x = self.fc(x)

        value = self.value_head(x)
        adv = self.adv_head(x)
        q = value + adv - adv.mean(dim=1, keepdim=True)
        return q


def create_snake_end2end(input_height: int, input_width: int, num_actions: int = 3, in_channels: int = 22) -> nn.Module:
    return SnakeEnd2EndNet(input_height, input_width, num_actions=num_actions, in_channels=in_channels)


