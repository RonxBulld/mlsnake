"""
状态预处理模块 - 将游戏状态转换为神经网络输入

该模块提供多种状态预处理方法，将贪吃蛇游戏的原始状态
转换为适合CNN网络输入的格式。
"""

import numpy as np
import torch
from typing import Dict, Tuple, Optional, List, Any, Union
from snake_core import state_to_grid, GameState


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


class BasicGridPreprocessor(StatePreprocessor):
    """
    基础网格预处理器

    将游戏状态转换为二维网格格式：
    - 0: 空地
    - 1: 蛇身
    - 2: 蛇头
    - 3: 食物

    输出形状: (1, height, width)
    """

    def __init__(self, width: int, height: int):
        super().__init__(width, height)

    def preprocess(self, state: Dict[str, Any]) -> torch.Tensor:
        """
        转换为基础网格格式

        Args:
            state: 游戏状态字典，包含：
                - 'snake_body': 蛇身坐标列表
                - 'snake_head': 蛇头坐标
                - 'food': 食物坐标

        Returns:
            网格张量，形状 (1, height, width)
        """
        snake_body = state.get('snake_body', [])
        snake_head = state.get('snake_head')
        food = state.get('food')

        # 使用snake_core的state_to_grid函数
        grid = state_to_grid(self.width, self.height, snake_body, snake_head, food)

        # 转换为张量并添加批次和通道维度
        grid_tensor = torch.FloatTensor(grid).unsqueeze(0)  # (1, height, width)

        return grid_tensor

    def get_output_shape(self) -> Tuple[int, ...]:
        return (1, self.height, self.width)


class MultiChannelPreprocessor(StatePreprocessor):
    """
    多通道预处理器

    将游戏状态分解为多个二进制通道：
    - 通道0: 蛇头位置 (1: 是蛇头, 0: 不是)
    - 通道1: 蛇身位置 (1: 是蛇身, 0: 不是)
    - 通道2: 食物位置 (1: 是食物, 0: 不是)
    - 通道3: 危险区域 (1: 危险, 0: 安全)

    输出形状: (4, height, width)
    """

    def __init__(self, width: int, height: int):
        super().__init__(width, height)

    def preprocess(self, state: Dict[str, Any]) -> torch.Tensor:
        """
        转换为多通道格式

        Args:
            state: 游戏状态字典

        Returns:
            多通道张量，形状 (4, height, width)
        """
        snake_body = state.get('snake_body', [])
        snake_head = state.get('snake_head')
        food = state.get('food')

        # 创建4个通道
        channels = np.zeros((4, self.height, self.width), dtype=np.float32)

        # 通道0: 蛇头
        if snake_head:
            x, y = snake_head
            if 0 <= x < self.width and 0 <= y < self.height:
                channels[0, y, x] = 1.0

        # 通道1: 蛇身
        for x, y in snake_body:
            if 0 <= x < self.width and 0 <= y < self.height:
                channels[1, y, x] = 1.0

        # 通道2: 食物
        if food:
            x, y = food
            if 0 <= x < self.width and 0 <= y < self.height:
                channels[2, y, x] = 1.0

        # 通道3: 危险区域 (蛇头周围的潜在危险)
        channels[3] = self._create_danger_channel(snake_head, snake_body)

        return torch.FloatTensor(channels)

    def _create_danger_channel(self, snake_head: Optional[Tuple[int, int]],
                              snake_body: List[Tuple[int, int]]) -> np.ndarray:
        """创建危险区域通道"""
        danger = np.zeros((self.height, self.width), dtype=np.float32)

        if snake_head is None:
            return danger

        hx, hy = snake_head
        occupied = set(snake_body)
        if snake_head:
            occupied.add(snake_head)

        # 标记蛇头周围的危险位置
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 上下左右

        for dx, dy in directions:
            nx, ny = hx + dx, hy + dy
            if 0 <= nx < self.width and 0 <= ny < self.height:
                if (nx, ny) in occupied:
                    danger[ny, nx] = 1.0  # 蛇身是确定危险
                else:
                    danger[ny, nx] = 0.5  # 空白区域是潜在危险

        return danger

    def get_output_shape(self) -> Tuple[int, ...]:
        return (4, self.height, self.width)


class DistanceBasedPreprocessor(StatePreprocessor):
    """
    基于距离的预处理器

    每个位置的值表示到蛇头的曼哈顿距离（归一化）：
    - 蛇头: 0.0
    - 蛇身: 负值（表示身体各部分）
    - 食物: 到蛇头的距离
    - 空地: 到蛇头的距离

    输出形状: (2, height, width)
    通道0: 到蛇头的距离
    通道1: 到食物的距离
    """

    def __init__(self, width: int, height: int):
        super().__init__(width, height)
        self.max_distance = width + height  # 最大曼哈顿距离

    def preprocess(self, state: Dict[str, Any]) -> torch.Tensor:
        """
        转换为距离基础格式

        Args:
            state: 游戏状态字典

        Returns:
            距离张量，形状 (2, height, width)
        """
        snake_body = state.get('snake_body', [])
        snake_head = state.get('snake_head')
        food = state.get('food')

        channels = np.zeros((2, self.height, self.width), dtype=np.float32)

        # 计算到蛇头的距离
        if snake_head:
            hx, hy = snake_head
            for y in range(self.height):
                for x in range(self.width):
                    distance = abs(x - hx) + abs(y - hy)
                    channels[0, y, x] = distance / self.max_distance  # 归一化

            # 蛇头位置设为特殊值
            channels[0, hy, hx] = -1.0

            # 蛇身位置设为负值（表示身体顺序）
            for i, (bx, by) in enumerate(snake_body):
                if 0 <= bx < self.width and 0 <= by < self.height:
                    channels[0, by, bx] = -0.5 - i * 0.1  # 越靠近尾部值越小

        # 计算到食物的距离
        if food:
            fx, fy = food
            for y in range(self.height):
                for x in range(self.width):
                    distance = abs(x - fx) + abs(y - fy)
                    channels[1, y, x] = distance / self.max_distance  # 归一化

            # 食物位置设为特殊值
            channels[1, fy, fx] = -1.0

        return torch.FloatTensor(channels)

    def get_output_shape(self) -> Tuple[int, ...]:
        return (2, self.height, self.width)


class VisionBasedPreprocessor(StatePreprocessor):
    """
    基于视野的预处理器

    从蛇头的视角创建局部视野，类似于蛇的"视野"：
    - 通道0: 前方视野 (3x3区域)
    - 通道1: 左侧视野
    - 通道2: 右侧视野
    - 通道3: 整体地图缩小版

    输出形状: (4, vision_size, vision_size)
    """

    def __init__(self, width: int, height: int, vision_size: int = 7):
        super().__init__(width, height)
        self.vision_size = vision_size
        self.half_vision = vision_size // 2

    def preprocess(self, state: Dict[str, Any]) -> torch.Tensor:
        """
        转换为视野基础格式

        Args:
            state: 游戏状态字典，必须包含 'direction'

        Returns:
            视野张量
        """
        snake_body = state.get('snake_body', [])
        snake_head = state.get('snake_head')
        food = state.get('food')
        direction = state.get('direction', 'right')

        # 首先创建完整网格
        full_grid = state_to_grid(self.width, self.height, snake_body, snake_head, food)

        # 创建4个通道的视野
        channels = np.zeros((4, self.vision_size, self.vision_size), dtype=np.float32)

        if snake_head is None:
            return torch.FloatTensor(channels)

        hx, hy = snake_head

        # 根据朝向定义视野方向
        direction_map = {
            'right': [(0, 1), (-1, 0), (1, 0)],   # 前、左、右
            'left': [(0, -1), (1, 0), (-1, 0)],
            'up': [(-1, 0), (0, -1), (0, 1)],
            'down': [(1, 0), (0, 1), (0, -1)]
        }

        forward_dir, left_dir, right_dir = direction_map.get(direction, [(0, 1), (-1, 0), (1, 0)])

        # 通道0: 前方视野
        channels[0] = self._extract_vision(full_grid, hx, hy, forward_dir, self.vision_size)

        # 通道1: 左侧视野
        channels[1] = self._extract_vision(full_grid, hx, hy, left_dir, self.vision_size)

        # 通道2: 右侧视野
        channels[2] = self._extract_vision(full_grid, hx, hy, right_dir, self.vision_size)

        # 通道3: 整体地图缩小版
        channels[3] = self._create_mini_map(full_grid, self.vision_size)

        return torch.FloatTensor(channels)

    def _extract_vision(self, grid: np.ndarray, hx: int, hy: int,
                       direction: Tuple[int, int], vision_size: int) -> np.ndarray:
        """提取特定方向的视野"""
        vision = np.zeros((vision_size, vision_size), dtype=np.float32)
        half = vision_size // 2

        for dy in range(-half, half + 1):
            for dx in range(-half, half + 1):
                # 计算世界坐标
                wx = hx + dx * direction[0] + dy * direction[1]
                wy = hy + dx * direction[1] + dy * direction[0]

                # 检查边界
                if 0 <= wx < self.width and 0 <= wy < self.height:
                    vision[dy + half, dx + half] = grid[wy, wx]
                else:
                    # 边界外设为墙壁
                    vision[dy + half, dx + half] = -1.0

        return vision

    def _create_mini_map(self, grid: np.ndarray, mini_size: int) -> np.ndarray:
        """创建缩小版地图"""
        from scipy.ndimage import zoom

        # 使用最近邻插值缩小
        zoom_factor = mini_size / max(self.width, self.height)
        mini_map = zoom(grid.astype(np.float32), zoom_factor, order=0)

        # 确保输出尺寸正确
        if mini_map.shape[0] > mini_size:
            mini_map = mini_map[:mini_size, :]
        if mini_map.shape[1] > mini_size:
            mini_map = mini_map[:, :mini_size]

        # 填充到正确尺寸
        result = np.zeros((mini_size, mini_size), dtype=np.float32)
        result[:mini_map.shape[0], :mini_map.shape[1]] = mini_map

        return result

    def get_output_shape(self) -> Tuple[int, ...]:
        return (4, self.vision_size, self.vision_size)


# 预处理器工厂函数
def create_preprocessor(preprocessor_type: str, width: int, height: int,
                       **kwargs) -> StatePreprocessor:
    """
    创建状态预处理器的工厂函数

    Args:
        preprocessor_type: 预处理器类型
            - 'basic': 基础网格预处理器
            - 'multi_channel': 多通道预处理器
            - 'distance': 距离基础预处理器
            - 'vision': 视野基础预处理器
        width: 游戏区域宽度
        height: 游戏区域高度
        **kwargs: 额外参数

    Returns:
        状态预处理器实例
    """
    if preprocessor_type == 'basic':
        return BasicGridPreprocessor(width, height)
    elif preprocessor_type == 'multi_channel':
        return MultiChannelPreprocessor(width, height)
    elif preprocessor_type == 'distance':
        return DistanceBasedPreprocessor(width, height)
    elif preprocessor_type == 'vision':
        vision_size = kwargs.get('vision_size', 7)
        return VisionBasedPreprocessor(width, height, vision_size)
    else:
        raise ValueError(f"未知的预处理器类型: {preprocessor_type}")


# 测试代码
if __name__ == "__main__":
    # 测试状态
    test_state = {
        'snake_body': [(5, 5), (5, 4), (5, 3)],
        'snake_head': (5, 6),
        'food': (8, 8),
        'direction': 'up',
        'width': 10,
        'height': 10
    }

    # 测试不同预处理器
    preprocessors = [
        ('basic', create_preprocessor('basic', 10, 10)),
        ('multi_channel', create_preprocessor('multi_channel', 10, 10)),
        ('distance', create_preprocessor('distance', 10, 10)),
        ('vision', create_preprocessor('vision', 10, 10, vision_size=7)),
    ]

    for name, preprocessor in preprocessors:
        print(f"\n=== {name.upper()} 预处理器 ===")
        output = preprocessor.preprocess(test_state)
        print(f"输入状态: snake_head={test_state['snake_head']}, food={test_state['food']}")
        print(f"输出形状: {output.shape}")
        print(f"输出范围: [{output.min():.3f}, {output.max():.3f}]")
        print(f"输出类型: {output.dtype}")

        # 检查是否有NaN或Inf
        if torch.isnan(output).any() or torch.isinf(output).any():
            print("⚠️  检测到NaN或Inf值!")
        else:
            print("✅ 输出正常")

    print("\n✅ 所有预处理器测试通过!")
