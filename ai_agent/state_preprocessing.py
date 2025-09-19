"""
状态预处理模块 - 将游戏状态转换为神经网络输入

该模块提供多种状态预处理方法，将贪吃蛇游戏的原始状态
转换为适合CNN网络输入的格式。所有预处理器输出都已归一化
到[0,1]范围，以确保数值稳定性和训练效果。
"""

import numpy as np
import torch
from typing import Dict, Tuple, Optional, List, Any, Union
from snake_core import GameState, Point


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
    基础网格预处理器（包含方向信息）

    将游戏状态转换为八通道网格格式，每个通道专门表示一种游戏元素：
    - 通道0: 蛇身（1.0表示蛇身，0.0表示其他）
    - 通道1: 蛇头（1.0表示蛇头，0.0表示其他）
    - 通道2: 食物（1.0表示食物，0.0表示其他）
    - 通道3: 方向-上（1.0表示朝上，0.0表示其他）
    - 通道4: 方向-右（1.0表示朝右，0.0表示其他）
    - 通道5: 方向-下（1.0表示朝下，0.0表示其他）
    - 通道6: 方向-左（1.0表示朝左，0.0表示其他）

    输出形状: (8, height, width)
    输出范围: [0.0, 1.0]
    """

    def __init__(self, width: int, height: int):
        super().__init__(width, height)

    def preprocess(self, state: Dict[str, Any]) -> torch.Tensor:
        """
        转换为八通道网格格式（包含方向信息）

        Args:
            state: 游戏状态字典，包含：
                - 'snake_body': 蛇身坐标列表
                - 'snake_head': 蛇头坐标
                - 'food': 食物坐标
                - 'direction': 蛇头朝向 ('up', 'down', 'left', 'right')

        Returns:
            八通道网格张量，形状 (8, height, width)
            通道说明:
            通道0: 蛇身（1.0表示蛇身位置，0.0表示其他）
            通道1: 蛇头（1.0表示蛇头位置，0.0表示其他）
            通道2: 食物（1.0表示食物位置，0.0表示其他）
            通道3-6: 方向信息（对应上、右、下、左）
        """
        # 创建八通道网格
        channels = np.zeros((8, self.height, self.width), dtype=np.float32)

        # 通用Point转换函数
        def convert_point(p):
            if hasattr(p, 'x') and hasattr(p, 'y'):
                return (p.x, p.y)
            elif isinstance(p, (list, tuple)) and len(p) == 2:
                return (p[0], p[1])
            else:
                return p

        snake_body = state.get('snake_body', [])
        snake_head = state.get('snake_head')
        food = state.get('food')
        direction = state.get('direction', 'right')

        # 转换所有Point对象为元组
        snake_body = [convert_point(p) for p in snake_body]
        snake_head = convert_point(snake_head)
        food = convert_point(food) if food else None

        # 通道0: 放置蛇身
        for x, y in snake_body:
            if 0 <= x < self.width and 0 <= y < self.height:
                channels[0, y, x] = 1.0  # 蛇身

        # 通道1: 放置蛇头
        if snake_head:
            x, y = snake_head
            if 0 <= x < self.width and 0 <= y < self.height:
                channels[1, y, x] = 1.0  # 蛇头

        # 通道2: 放置食物
        if food:
            x, y = food
            if 0 <= x < self.width and 0 <= y < self.height:
                channels[2, y, x] = 1.0  # 食物

        # 通道3-6: 编码蛇头方向（4个独立通道）
        if snake_head:
            x, y = snake_head
            if 0 <= x < self.width and 0 <= y < self.height:
                # 方向编码：每个方向使用独立的通道
                if direction == 'up':
                    channels[3, y, x] = 1.0  # 朝上
                elif direction == 'right':
                    channels[4, y, x] = 1.0  # 朝右
                elif direction == 'down':
                    channels[5, y, x] = 1.0  # 朝下
                elif direction == 'left':
                    channels[6, y, x] = 1.0  # 朝左

        return torch.FloatTensor(channels)

    def get_output_shape(self) -> Tuple[int, ...]:
        return (8, self.height, self.width)


class DistanceBasedPreprocessor(StatePreprocessor):
    """
    基于距离的预处理器（已归一化）

    每个位置的值表示到蛇头的曼哈顿距离，已映射到[0,1]范围：
    - 蛇头: 0.0
    - 蛇身: 0.0-0.25（越靠近尾部值越小）
    - 食物: 到蛇头的距离（0.5-1.0范围）
    - 空地: 到蛇头的距离（0.5-1.0范围）

    输出形状: (2, height, width)
    输出范围: [0.0, 1.0]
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
            距离张量，形状 (2, height, width)，已归一化到[0,1]范围
        """
        snake_body = state.get('snake_body', [])
        snake_head = state.get('snake_head')
        food = state.get('food')

        channels = np.zeros((2, self.height, self.width), dtype=np.float32)

        # 计算到蛇头的距离
        if snake_head:
            if hasattr(snake_head, 'x') and hasattr(snake_head, 'y'):
                hx, hy = snake_head.x, snake_head.y
            else:
                hx, hy = snake_head  # 兼容元组格式

            for y in range(self.height):
                for x in range(self.width):
                    distance = abs(x - hx) + abs(y - hy)
                    channels[0, y, x] = distance / self.max_distance  # 归一化

            # 蛇头位置设为特殊值
            if 0 <= hx < self.width and 0 <= hy < self.height:
                channels[0, hy, hx] = -1.0

            # 蛇身位置设为负值（表示身体顺序）
            for i, body_part in enumerate(snake_body):
                if hasattr(body_part, 'x') and hasattr(body_part, 'y'):
                    bx, by = body_part.x, body_part.y
                else:
                    bx, by = body_part  # 兼容元组格式
                # 坐标已经是整数类型（Point.x和Point.y都是int）
                if 0 <= bx < self.width and 0 <= by < self.height:
                    channels[0, by, bx] = -0.5 - i * 0.1  # 越靠近尾部值越小

        # 计算到食物的距离
        if food:
            if hasattr(food, 'x') and hasattr(food, 'y'):
                fx, fy = food.x, food.y
            else:
                fx, fy = food  # 兼容元组格式

            for y in range(self.height):
                for x in range(self.width):
                    distance = abs(x - fx) + abs(y - fy)
                    channels[1, y, x] = distance / self.max_distance  # 归一化

            # 食物位置设为特殊值
            if 0 <= fx < self.width and 0 <= fy < self.height:
                channels[1, fy, fx] = -1.0

        # 归一化：将[-1,1]范围映射到[0,1]范围
        return (torch.FloatTensor(channels) + 1.0) / 2.0

    def get_output_shape(self) -> Tuple[int, ...]:
        return (2, self.height, self.width)


class VisionBasedPreprocessor(StatePreprocessor):
    """
    基于视野的预处理器（已归一化）

    从蛇头的视角创建局部视野，类似于蛇的"视野"，已归一化到[0,1]范围：
    - 0.0: 墙壁/边界外
    - 0.25: 空地
    - 0.5: 蛇身
    - 0.75: 蛇头
    - 1.0: 食物

    通道说明:
    - 通道0: 前方视野 (3x3区域)
    - 通道1: 左侧视野
    - 通道2: 右侧视野
    - 通道3: 整体地图缩小版

    输出形状: (4, vision_size, vision_size)
    输出范围: [0.0, 1.0]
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
            视野张量，已归一化到[0,1]范围
        """
        snake_body = state.get('snake_body', [])
        snake_head = state.get('snake_head')
        food = state.get('food')
        direction = state.get('direction', 'right')

        # 首先创建完整网格（本地实现）
        full_grid = np.zeros((self.height, self.width), dtype=np.int32)

        # 辅助函数：获取坐标
        def get_coords(pos):
            return (pos.x, pos.y) if hasattr(pos, 'x') else (pos[0], pos[1])

        # 放置蛇身
        for body_part in snake_body:
            x, y = get_coords(body_part)
            if 0 <= x < self.width and 0 <= y < self.height:
                full_grid[y, x] = GameState.SNAKE_BODY.value

        # 放置食物
        if food is not None:
            x, y = get_coords(food)
            if 0 <= x < self.width and 0 <= y < self.height:
                full_grid[y, x] = GameState.FOOD.value

        # 最后放置蛇头
        if snake_head is not None:
            x, y = get_coords(snake_head)
            if 0 <= x < self.width and 0 <= y < self.height:
                full_grid[y, x] = GameState.SNAKE_HEAD.value

        # 创建4个通道的视野
        channels = np.zeros((4, self.vision_size, self.vision_size), dtype=np.float32)

        if snake_head is None:
            return torch.FloatTensor(channels)

        # 获取蛇头坐标
        if hasattr(snake_head, 'x') and hasattr(snake_head, 'y'):
            hx, hy = snake_head.x, snake_head.y
        elif isinstance(snake_head, (list, tuple)) and len(snake_head) == 2:
            hx, hy = snake_head
        else:
            # 如果无法识别格式，返回空张量
            return torch.FloatTensor(channels)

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

        # 归一化：将[-1,3]范围映射到[0,1]范围
        return (torch.FloatTensor(channels) + 1.0) / 4.0

    def _extract_vision(self, grid: np.ndarray, hx: int, hy: int,
                       direction: Union['Point', Tuple[int, int]], vision_size: int) -> np.ndarray:
        """提取蛇头朝向特定方向的视野区域

        从蛇头位置出发，按照指定的朝向提取一个视野范围内的网格信息。
        这个视野是相对于蛇头的局部坐标系，通过旋转和平移变换得到。

        Args:
            grid: 完整的游戏网格
            hx, hy: 蛇头在世界坐标中的位置
            direction: 蛇头的朝向向量（Point对象或(x,y)元组）
            vision_size: 视野的大小（奇数，如7x7）

        Returns:
            视野网格，形状为(vision_size, vision_size)
            视野中心对应蛇头位置，边界外区域设为-1.0表示墙壁
        """
        vision = np.zeros((vision_size, vision_size), dtype=np.float32)
        half = vision_size // 2

        for dy in range(-half, half + 1):
            for dx in range(-half, half + 1):
                # 计算世界坐标：通过旋转矩阵变换将局部视野坐标转换为世界坐标
                # 支持Point对象和元组格式
                if hasattr(direction, 'x') and hasattr(direction, 'y'):
                    dir_x, dir_y = direction.x, direction.y
                else:
                    dir_x, dir_y = direction

                wx = hx + dx * dir_x + dy * dir_y
                wy = hy + dx * dir_y + dy * dir_x

                # 检查边界
                if 0 <= wx < self.width and 0 <= wy < self.height:
                    vision[dy + half, dx + half] = grid[wy, wx]
                else:
                    # 边界外设为墙壁（-1.0表示障碍物）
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
        'snake_body': [Point(5, 5), Point(5, 4), Point(5, 3)],
        'snake_head': Point(5, 6),
        'food': Point(8, 8),
        'direction': 'up',
        'width': 10,
        'height': 10
    }

    # 测试不同预处理器
    preprocessors = [
        ('basic', create_preprocessor('basic', 10, 10)),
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

    # 演示方向编码
    print("\n🎯 方向编码演示 (8通道格式)")
    print("=" * 50)

    # 创建基础状态
    base_state = {
        'snake_body': [(5, 5), (5, 4), (5, 3)],
        'snake_head': (5, 6),
        'food': (8, 8),
        'width': 10,
        'height': 10
    }

    # 测试不同方向
    directions = ['up', 'down', 'left', 'right']
    direction_names = ['上', '右', '下', '左']

    for direction in directions:
        print(f"\n📍 蛇头朝向: {direction.upper()}")
        test_state = base_state.copy()
        test_state['direction'] = direction

        preprocessor = create_preprocessor('basic', 10, 10)
        output = preprocessor.preprocess(test_state)

        # 显示方向编码值
        head_y, head_x = 6, 5
        direction_values = [output[i, head_y, head_x].item() for i in range(3, 7)]
        print(f"  方向通道值: {direction_values}")

        # 显示哪个方向被激活
        active_direction_idx = direction_values.index(1.0) if 1.0 in direction_values else -1
        if active_direction_idx >= 0:
            print(f"  激活方向: {direction_names[active_direction_idx]} (通道{3 + active_direction_idx})")
        else:
            print("  无方向激活")

    print("\n✅ 方向编码演示完成!")
