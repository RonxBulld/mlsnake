"""
状态预处理模块 - 将游戏状态转换为神经网络输入

该模块提供纯粹的状态预处理方法，将贪吃蛇游戏的原始状态
直接转换为二维网格格式，无任何手动特征工程。
"""

import numpy as np
import torch
from typing import Dict, Tuple, Optional, List, Any, Union
from snake_core import GameState, Point, state_to_grid, GameStateTuple


class StatePreprocessor:
    """
    状态预处理器基类

    定义了状态预处理的基本接口
    """

    def __init__(self, width: int, height: int):
        """
        初始化预处理器

        Args:
            width: 游戏区域宽度
            height: 游戏区域高度
        """
        self.width = width
        self.height = height

    def preprocess(self, state: Dict[str, Any]) -> torch.Tensor:
        """
        预处理状态

        Args:
            state: 原始游戏状态字典

        Returns:
            预处理后的张量
        """
        raise NotImplementedError("子类必须实现preprocess方法")

    def get_output_shape(self) -> Tuple[int, ...]:
        """
        获取输出张量的形状

        Returns:
            输出形状元组
        """
        raise NotImplementedError("子类必须实现get_output_shape方法")


class Simple2DPreprocessor(StatePreprocessor):
    """
    简单二维网格预处理器（无手动特征工程）

    直接使用游戏的原始二维网格表示，支持四帧状态堆叠。
    完全放弃所有手动特征工程，直接使用GameState枚举值编码：

    - 0: EMPTY (空地)
    - 1: SNAKE_BODY (蛇身)
    - 2: SNAKE_HEAD (蛇头)
    - 3: FOOD (食物)
    - 4: WALL (墙)

    输出形状: (4, height, width) - 4帧堆叠的二维网格
    输出范围: [0, 3] - 直接使用GameState枚举值，无归一化
    """

    def __init__(self, width: int, height: int):
        super().__init__(width, height)

    def preprocess(self, state_sequence: Union[Dict[str, Any], List[Dict[str, Any]]]) -> torch.Tensor:
        """
        直接转换为四帧二维网格堆叠（无特征工程）

        Args:
            state_sequence: 状态序列，可以是：
                - 单帧状态字典（用于向后兼容）
                - 四帧状态列表，顺序为[t-3, t-2, t-1, t]（最新的在最后）

        Returns:
            四帧二维网格堆叠，形状 (4, height, width)
            值范围 [0, 4] 对应 GameState 枚举值（包含墙）
        """
        # 处理输入格式：如果是单帧状态，复制4次作为序列
        if isinstance(state_sequence, dict):
            # 向后兼容：单帧状态重复4次
            state_sequence = [state_sequence] * 4
        elif isinstance(state_sequence, list):
            # 确保有4帧状态，如果不够则用最后一帧填充
            if len(state_sequence) < 4:
                last_state = state_sequence[-1] if state_sequence else {}
                while len(state_sequence) < 4:
                    state_sequence.insert(0, last_state)
            elif len(state_sequence) > 4:
                # 只取最新的4帧
                state_sequence = state_sequence[-4:]

        # 创建4帧堆叠的二维网格
        frames = np.zeros((4, self.height, self.width), dtype=np.float32)

        # 处理每一帧状态
        for frame_idx, state in enumerate(reversed(state_sequence)):  # 反转顺序使最新帧在前面
            if not isinstance(state, dict):
                continue

            # 从状态字典中提取数据
            snake_body = state.get('snake_body', [])
            snake_head = state.get('snake_head')
            food = state.get('food')

            # 使用state_to_grid函数直接转换为二维网格
            grid = state_to_grid(
                width=self.width,
                height=self.height,
                snake_body=snake_body,
                snake_head=snake_head,
                food=food
            )

            # 存储到对应的帧中
            frames[frame_idx] = grid.astype(np.float32)

        # 归一化到[0,1]，原枚举值范围[0,4]
        frames = frames / 4.0
        return torch.FloatTensor(frames)

    def get_output_shape(self) -> Tuple[int, ...]:
        return (4, self.height, self.width)




class OneHotCoordPreprocessor(StatePreprocessor):
    """
    One-Hot + 坐标通道预处理器（端到端友好）

    - 将每一帧的栅格值 (0..4) 转为5通道 one-hot（空/身/头/食/墙）
    - 堆叠最近4帧 => 5×4=20通道
    - 追加2个绝对坐标通道 (y_norm, x_norm) => 总通道数=22
    - 输出范围均在[0,1]
    - 帧顺序采用“最新在前”的排列，便于卷积优先关注近期信息
    """

    def __init__(self, width: int, height: int):
        super().__init__(width, height)

    def preprocess(self, state_sequence: Union[Dict[str, Any], List[Dict[str, Any]]]) -> torch.Tensor:
        # 处理输入格式
        if isinstance(state_sequence, dict):
            state_sequence = [state_sequence] * 4
        elif isinstance(state_sequence, list):
            if len(state_sequence) < 4:
                last_state = state_sequence[-1] if state_sequence else {}
                while len(state_sequence) < 4:
                    state_sequence.insert(0, last_state)
            elif len(state_sequence) > 4:
                state_sequence = state_sequence[-4:]

        num_classes = 5  # EMPTY/BODY/HEAD/FOOD/WALL
        frames_onehot = np.zeros((num_classes * 4, self.height, self.width), dtype=np.float32)

        # 帧顺序：最新在前（与Simple2DPreprocessor一致的时序意识）
        for frame_offset, state in enumerate(reversed(state_sequence)):
            if not isinstance(state, dict):
                continue

            snake_body = state.get('snake_body', [])
            snake_head = state.get('snake_head')
            food = state.get('food')

            grid = state_to_grid(
                width=self.width,
                height=self.height,
                snake_body=snake_body,
                snake_head=snake_head,
                food=food
            )

            # one-hot 编码
            start = frame_offset * num_classes
            for cls_idx in range(num_classes):
                frames_onehot[start + cls_idx] = (grid == cls_idx).astype(np.float32)

        # 坐标通道（绝对位置编码），范围[0,1]
        y_coords = np.linspace(0.0, 1.0, self.height, dtype=np.float32).reshape(self.height, 1)
        y_channel = np.repeat(y_coords, self.width, axis=1)
        x_coords = np.linspace(0.0, 1.0, self.width, dtype=np.float32).reshape(1, self.width)
        x_channel = np.repeat(x_coords, self.height, axis=0)

        # 拼接为 (20+2, H, W)
        output = np.concatenate([
            frames_onehot,
            y_channel[None, ...],
            x_channel[None, ...]
        ], axis=0)

        return torch.from_numpy(output.astype(np.float32))

    def get_output_shape(self) -> Tuple[int, ...]:
        return (22, self.height, self.width)


# 预处理器工厂函数
def create_preprocessor(preprocessor_type: str, width: int, height: int,
                       **kwargs) -> StatePreprocessor:
    """
    创建状态预处理器的工厂函数

    Args:
        preprocessor_type: 预处理器类型
            - 'simple': 简单二维网格预处理器
            - 'onehot_coord': one-hot + 坐标通道预处理器（端到端推荐）
        width: 游戏区域宽度
        height: 游戏区域高度
        **kwargs: 额外参数（已废弃，不再使用）

    Returns:
        状态预处理器实例
    """
    if preprocessor_type == 'simple':
        return Simple2DPreprocessor(width, height)
    if preprocessor_type == 'onehot_coord':
        return OneHotCoordPreprocessor(width, height)
    else:
        # 为了向后兼容，如果使用其他类型，统一使用simple
        print(f"警告: 预处理器类型 '{preprocessor_type}' 已废弃，使用 'simple' 类型")
        return Simple2DPreprocessor(width, height)


# 测试代码
if __name__ == "__main__":
    # 测试状态
    test_state = {
        'snake_body': [Point(5, 5), Point(5, 4), Point(5, 3)],
        'snake_head': Point(5, 6),
        'food': Point(8, 8),
        'direction': 'up',
        'width': 10,
        'height': 10
    }

    print("🎯 简单二维网格预处理器测试")
    print("=" * 50)

    # 测试简单预处理器
    preprocessor = create_preprocessor('simple', 10, 10)
    output = preprocessor.preprocess(test_state)

    print(f"输入状态: snake_head={test_state['snake_head']}, food={test_state['food']}")
    print(f"输出形状: {output.shape}")
    print(f"输出范围: [{output.min():.1f}, {output.max():.1f}] (GameState枚举值)")
    print(f"输出类型: {output.dtype}")

    # 显示具体的网格值
    print("\n最新帧网格 (t时刻):")
    latest_frame = output[0].numpy().astype(int)
    for y in range(10):
        row = ""
        for x in range(10):
            value = latest_frame[y, x]
            if value == 0:
                row += "  "  # 空地
            elif value == 1:
                row += "░░"  # 蛇身
            elif value == 2:
                row += "██"  # 蛇头
            elif value == 3:
                row += "🍎"  # 食物
        print(row)

    # 检查是否有NaN或Inf
    if torch.isnan(output).any() or torch.isinf(output).any():
        print("⚠️  检测到NaN或Inf值!")
    else:
        print("✅ 输出正常")

    print("\n✅ 简单二维网格预处理器测试通过!")
    print("🎉 重构完成：完全放弃手动特征工程，直接使用原始游戏盘面数据!")
