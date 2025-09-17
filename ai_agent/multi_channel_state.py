"""
多通道状态表示

该模块实现了丰富的多通道状态表示，包括：
- 基础通道：蛇身、食物、墙壁
- 距离通道：到食物的距离场
- 危险通道：危险程度评估
- 食物吸引力通道：食物吸引力场
- 蛇头方向通道：蛇头朝向信息
- 历史通道：移动历史信息
"""

import numpy as np
import torch
from typing import Dict, Any, Tuple, List, Optional
from .state_preprocessing import StatePreprocessor


class MultiChannelStatePreprocessor(StatePreprocessor):
    """
    多通道状态预处理器

    生成包含多种游戏信息的多通道状态表示
    """

    def __init__(self, width: int = 20, height: int = 20,
                 use_distance_channel: bool = True,
                 use_danger_channel: bool = True,
                 use_attraction_channel: bool = True,
                 use_direction_channel: bool = True,
                 use_history_channel: bool = True,
                 history_length: int = 3):
        """
        初始化多通道状态预处理器

        Args:
            width: 游戏区域宽度
            height: 游戏区域高度
            use_distance_channel: 是否使用距离通道
            use_danger_channel: 是否使用危险通道
            use_attraction_channel: 是否使用食物吸引力通道
            use_direction_channel: 是否使用方向通道
            use_history_channel: 是否使用历史通道
            history_length: 历史长度
        """
        super().__init__(width, height)

        self.use_distance_channel = use_distance_channel
        self.use_danger_channel = use_danger_channel
        self.use_attraction_channel = use_attraction_channel
        self.use_direction_channel = use_direction_channel
        self.use_history_channel = use_history_channel
        self.history_length = history_length

        # 历史状态缓冲区
        self.state_history = []

        # 计算总通道数
        self.num_channels = self._calculate_channels()

    def _calculate_channels(self) -> int:
        """计算总通道数"""
        channels = 0

        # 基础通道（继承自父类）
        channels += 3  # 蛇头、蛇身、食物

        # 距离通道
        if self.use_distance_channel:
            channels += 1  # 到食物的距离场

        # 危险通道
        if self.use_danger_channel:
            channels += 2  # 墙壁危险 + 蛇身危险

        # 食物吸引力通道
        if self.use_attraction_channel:
            channels += 1  # 食物吸引力场

        # 方向通道
        if self.use_direction_channel:
            channels += 4  # 上下左右方向

        # 历史通道
        if self.use_history_channel:
            channels += self.history_length  # 历史位置

        return channels

    def _create_distance_channel(self, snake_head: Tuple[int, int],
                                food: Tuple[int, int]) -> np.ndarray:
        """
        创建距离通道：到食物的曼哈顿距离场

        距离越近值越大，形成吸引场
        """
        distance_field = np.zeros((self.height, self.width), dtype=np.float32)

        if snake_head and food:
            for i in range(self.height):
                for j in range(self.width):
                    # 计算到食物的距离
                    distance = abs(i - food[1]) + abs(j - food[0])
                    # 归一化距离（越近值越大）
                    normalized_distance = 1.0 / (distance + 1)
                    distance_field[i, j] = normalized_distance

        return distance_field

    def _create_danger_channel(self, snake_body: List[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
        """
        创建危险通道

        Returns:
            (wall_danger_field, body_danger_field)
        """
        wall_danger_field = np.zeros((self.height, self.width), dtype=np.float32)
        body_danger_field = np.zeros((self.height, self.width), dtype=np.float32)

        for i in range(self.height):
            for j in range(self.width):
                # 墙壁危险：距离墙壁越近越危险
                wall_distances = [i, j, self.height-1-i, self.width-1-j]
                min_wall_dist = min(wall_distances)
                wall_danger = 1.0 / (min_wall_dist + 1)
                wall_danger_field[i, j] = wall_danger

                # 蛇身危险：距离蛇身越近越危险
                if snake_body:
                    body_distances = [abs(i-by) + abs(j-bx) for bx, by in snake_body]
                    min_body_dist = min(body_distances) if body_distances else float('inf')
                    if min_body_dist < float('inf'):
                        body_danger = 1.0 / (min_body_dist + 1)
                        body_danger_field[i, j] = body_danger

        return wall_danger_field, body_danger_field

    def _create_attraction_channel(self, food: Tuple[int, int],
                                  snake_head: Tuple[int, int]) -> np.ndarray:
        """
        创建食物吸引力通道

        基于距离和方向的吸引力场
        """
        attraction_field = np.zeros((self.height, self.width), dtype=np.float32)

        if food and snake_head:
            food_x, food_y = food
            head_x, head_y = snake_head

            # 计算从蛇头到食物的方向向量
            dx = food_x - head_x
            dy = food_y - head_y
            distance = abs(dx) + abs(dy)

            if distance > 0:
                # 归一化方向向量
                dx_norm = dx / distance
                dy_norm = dy / distance

                # 为每个位置计算吸引力
                for i in range(self.height):
                    for j in range(self.width):
                        # 计算当前位置到蛇头的向量
                        pos_dx = j - head_x
                        pos_dy = i - head_y
                        pos_distance = abs(pos_dx) + abs(pos_dy)

                        if pos_distance > 0:
                            # 计算与目标方向的相似度
                            pos_dx_norm = pos_dx / pos_distance
                            pos_dy_norm = pos_dy / pos_distance

                            # 方向相似度（点积）
                            direction_similarity = pos_dx_norm * dx_norm + pos_dy_norm * dy_norm
                            direction_similarity = max(0, direction_similarity)  # 只考虑正方向

                            # 距离衰减
                            distance_factor = 1.0 / (pos_distance + 1)

                            # 吸引力 = 方向相似度 * 距离衰减
                            attraction = direction_similarity * distance_factor
                            attraction_field[i, j] = attraction

        return attraction_field

    def _create_direction_channel(self, snake_head: Tuple[int, int],
                                 snake_body: List[Tuple[int, int]]) -> np.ndarray:
        """
        创建方向通道

        编码蛇头朝向和移动方向信息
        """
        direction_field = np.zeros((self.height, self.width, 4), dtype=np.float32)

        if snake_head and len(snake_body) > 0:
            head_x, head_y = snake_head

            # 确定蛇头朝向（基于蛇身第一个节点）
            neck_x, neck_y = snake_body[0]

            # 计算朝向向量
            dir_x = head_x - neck_x
            dir_y = head_y - neck_y

            # 编码四个基本方向
            if dir_x == 1:  # 向右
                direction_field[head_y, head_x, 0] = 1.0  # 右
            elif dir_x == -1:  # 向左
                direction_field[head_y, head_x, 1] = 1.0  # 左
            elif dir_y == 1:  # 向下
                direction_field[head_y, head_x, 2] = 1.0  # 下
            elif dir_y == -1:  # 向上
                direction_field[head_y, head_x, 3] = 1.0  # 上

        return direction_field

    def _create_history_channel(self) -> np.ndarray:
        """
        创建历史通道

        记录最近几次蛇头位置
        """
        history_field = np.zeros((self.height, self.width, self.history_length), dtype=np.float32)

        # 使用历史位置数据
        for t, state in enumerate(self.state_history[-self.history_length:]):
            if state and 'snake_head' in state:
                head_x, head_y = state['snake_head']
                if 0 <= head_x < self.width and 0 <= head_y < self.height:
                    history_field[head_y, head_x, t] = 1.0

        return history_field

    def preprocess_state(self, state_info: Dict[str, Any]) -> torch.Tensor:
        """
        预处理状态为多通道表示

        Args:
            state_info: 原始状态信息

        Returns:
            多通道状态张量 (channels, height, width)
        """
        # 基础通道（使用父类方法）
        basic_state = super().preprocess_state(state_info)
        # basic_state shape: (3, height, width)

        channels = [basic_state]  # 基础3通道

        # 提取状态信息
        snake_head = state_info.get('snake_head')
        snake_body = state_info.get('snake_body', [])
        food = state_info.get('food')

        # 距离通道
        if self.use_distance_channel:
            distance_channel = self._create_distance_channel(snake_head, food)
            distance_channel = torch.FloatTensor(distance_channel).unsqueeze(0)
            channels.append(distance_channel)

        # 危险通道
        if self.use_danger_channel:
            wall_danger, body_danger = self._create_danger_channel(snake_body)
            wall_danger = torch.FloatTensor(wall_danger).unsqueeze(0)
            body_danger = torch.FloatTensor(body_danger).unsqueeze(0)
            channels.extend([wall_danger, body_danger])

        # 食物吸引力通道
        if self.use_attraction_channel:
            attraction_channel = self._create_attraction_channel(food, snake_head)
            attraction_channel = torch.FloatTensor(attraction_channel).unsqueeze(0)
            channels.append(attraction_channel)

        # 方向通道
        if self.use_direction_channel:
            direction_channels = self._create_direction_channel(snake_head, snake_body)
            direction_channels = torch.FloatTensor(direction_channels).permute(2, 0, 1)
            channels.append(direction_channels)

        # 历史通道
        if self.use_history_channel:
            history_channels = self._create_history_channel()
            history_channels = torch.FloatTensor(history_channels).permute(2, 0, 1)
            channels.append(history_channels)

        # 合并所有通道
        multi_channel_state = torch.cat(channels, dim=0)

        # 更新历史记录
        self._update_history(state_info)

        return multi_channel_state

    def _update_history(self, state_info: Dict[str, Any]):
        """更新历史状态记录"""
        self.state_history.append(state_info.copy())

        # 保持历史长度
        if len(self.state_history) > self.history_length:
            self.state_history.pop(0)

    def get_channel_info(self) -> Dict[str, Any]:
        """
        获取通道信息

        用于调试和可视化
        """
        return {
            'total_channels': self.num_channels,
            'channels': {
                'basic': 3,
                'distance': 1 if self.use_distance_channel else 0,
                'danger': 2 if self.use_danger_channel else 0,
                'attraction': 1 if self.use_attraction_channel else 0,
                'direction': 4 if self.use_direction_channel else 0,
                'history': self.history_length if self.use_history_channel else 0
            },
            'channel_names': self._get_channel_names(),
            'history_length': self.history_length
        }

    def _get_channel_names(self) -> List[str]:
        """获取所有通道名称"""
        names = ['snake_head', 'snake_body', 'food']

        if self.use_distance_channel:
            names.append('distance_to_food')

        if self.use_danger_channel:
            names.extend(['wall_danger', 'body_danger'])

        if self.use_attraction_channel:
            names.append('food_attraction')

        if self.use_direction_channel:
            names.extend(['direction_right', 'direction_left', 'direction_down', 'direction_up'])

        if self.use_history_channel:
            for i in range(self.history_length):
                names.append(f'history_t-{self.history_length-1-i}')

        return names

    def reset_history(self):
        """重置历史记录"""
        self.state_history.clear()

    def get_state_dimensions(self) -> Tuple[int, int, int]:
        """
        获取状态维度

        Returns:
            (channels, height, width)
        """
        return (self.num_channels, self.height, self.width)
