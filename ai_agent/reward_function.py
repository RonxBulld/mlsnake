"""
奖励函数设计 - 贪吃蛇游戏AI训练

该模块实现了各种奖励函数，用于指导AI学习贪吃蛇游戏策略。
奖励函数的设计直接影响AI的行为和学习效果。
"""

import numpy as np
from typing import Dict, Any, Optional, Tuple, List
import math
from snake_core import Point


class RewardFunction:
    """
    奖励函数基类

    定义了奖励函数的基本接口和通用功能
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化奖励函数

        Args:
            config: 配置参数字典
        """
        self.config = config or {}

    def calculate_reward(self, state_info: Dict[str, Any]) -> float:
        """
        计算奖励值

        Args:
            state_info: 状态信息字典，包含游戏状态、动作等信息

        Returns:
            奖励值
        """
        raise NotImplementedError("子类必须实现calculate_reward方法")

    def get_reward_info(self) -> Dict[str, Any]:
        """
        获取奖励函数的配置信息

        Returns:
            配置信息字典
        """
        return {
            'name': self.__class__.__name__,
            'config': self.config
        }


class BasicRewardFunction(RewardFunction):
    """
    基础奖励函数

    简单的奖励设计：
    - 吃食物: +10
    - 撞墙/撞自己: -10
    - 饥饿: -1
    - 生存: +0.1 (每步)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)

        # 默认配置
        default_config = {
            'food_reward': 10.0,      # 吃食物奖励
            'death_penalty': -10.0,   # 死亡惩罚
            'starvation_penalty': -1.0, # 饥饿惩罚
            'survival_reward': 0.1,   # 生存奖励
            'step_penalty': 0.0,      # 每步惩罚（可选）
        }

        # 更新配置
        self.config.update(default_config)

    def calculate_reward(self, state_info: Dict[str, Any]) -> float:
        """
        计算基础奖励

        Args:
            state_info: 包含以下键的状态信息：
                - 'game_over': 是否游戏结束
                - 'reason': 结束原因 ('hit_wall', 'hit_self', 'starvation', None)
                - 'ate_food': 是否吃到食物
                - 'steps': 当前步数
                - 'last_food_steps': 距离上次吃食物步数

        Returns:
            奖励值
        """
        reward = 0.0

        game_over = state_info.get('game_over', False)
        reason = state_info.get('reason', None)
        ate_food = state_info.get('ate_food', False)

        # 吃食物奖励
        if ate_food:
            reward += self.config['food_reward']

        # 死亡惩罚
        if game_over:
            if reason in ['hit_wall', 'hit_self']:
                reward += self.config['death_penalty']
            elif reason == 'starvation':
                reward += self.config['starvation_penalty']

        # 生存奖励（如果游戏未结束）
        if not game_over:
            reward += self.config['survival_reward']

        # 每步惩罚（可选，用于鼓励更快完成）
        reward += self.config['step_penalty']

        return reward


class DistanceBasedRewardFunction(RewardFunction):
    """
    基于距离的奖励函数

    考虑蛇头到食物的距离变化：
    - 距离变近: 正奖励
    - 距离变远: 负奖励
    - 吃食物: 大额正奖励
    - 死亡: 大额负奖励
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)

        default_config = {
            'food_reward': 20.0,         # 吃食物奖励
            'death_penalty': -20.0,      # 死亡惩罚
            'distance_reward_scale': 0.5, # 距离奖励缩放因子
            'max_distance': None,        # 最大距离（自动计算）
            'survival_reward': 0.05,     # 生存奖励
        }

        self.config.update(default_config)
        self.previous_distance = None

    def _calculate_manhattan_distance(self, head, food) -> float:
        """计算曼哈顿距离"""
        # 支持Point对象和元组
        head_x, head_y = (head.x, head.y) if hasattr(head, 'x') else (head[0], head[1])
        food_x, food_y = (food.x, food.y) if hasattr(food, 'x') else (food[0], food[1])
        return abs(head_x - food_x) + abs(head_y - food_y)

    def calculate_reward(self, state_info: Dict[str, Any]) -> float:
        """
        计算基于距离的奖励

        Args:
            state_info: 状态信息，包含：
                - 'snake_head': 蛇头位置 (x, y)
                - 'food': 食物位置 (x, y)
                - 'game_over': 是否结束
                - 'reason': 结束原因
                - 'ate_food': 是否吃食物
                - 'width': 游戏区域宽度
                - 'height': 游戏区域高度

        Returns:
            奖励值
        """
        reward = 0.0

        game_over = state_info.get('game_over', False)
        reason = state_info.get('reason', None)
        ate_food = state_info.get('ate_food', False)
        snake_head = state_info.get('snake_head')
        food = state_info.get('food')

        # 死亡惩罚
        if game_over:
            reward += self.config['death_penalty']
            self.previous_distance = None  # 重置距离
            return reward

        # 吃食物奖励
        if ate_food:
            reward += self.config['food_reward']
            self.previous_distance = None  # 重置距离
            return reward

        # 计算距离奖励
        if snake_head is not None and food is not None:
            current_distance = self._calculate_manhattan_distance(snake_head, food)

            if self.previous_distance is not None:
                distance_change = self.previous_distance - current_distance
                reward += distance_change * self.config['distance_reward_scale']

            self.previous_distance = current_distance

        # 生存奖励
        reward += self.config['survival_reward']

        return reward


class AdvancedRewardFunction(RewardFunction):
    """
    高级奖励函数

    综合考虑多个因素：
    - 食物奖励（动态调整）
    - 距离变化奖励
    - 危险区域惩罚
    - 蛇身长度奖励
    - 时间效率奖励
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)

        default_config = {
            'base_food_reward': 15.0,      # 基础食物奖励
            'length_bonus_scale': 2.0,     # 长度奖励系数
            'distance_reward_scale': 0.3,  # 距离奖励系数
            'danger_penalty_scale': -0.2,  # 危险区域惩罚系数
            'death_penalty': -25.0,        # 死亡惩罚
            'starvation_penalty': -5.0,    # 饥饿惩罚
            'time_penalty_scale': -0.01,   # 时间惩罚系数
            'survival_reward': 0.02,       # 生存奖励
            'trap_penalty': -1.0,          # 陷入死胡同惩罚
        }

        self.config.update(default_config)
        self.previous_distance = None
        self.previous_length = 1
        self.trap_counter = 0

    def _calculate_manhattan_distance(self, head, food) -> float:
        """计算曼哈顿距离"""
        # 支持Point对象和元组
        head_x, head_y = (head.x, head.y) if hasattr(head, 'x') else (head[0], head[1])
        food_x, food_y = (food.x, food.y) if hasattr(food, 'x') else (food[0], food[1])
        return abs(head_x - food_x) + abs(head_y - food_y)

    def _calculate_danger_level(self, head, body,
                               width: int, height: int) -> float:
        """
        计算当前位置的危险程度

        危险因素：
        - 距离墙壁的距离
        - 距离蛇身的距离
        - 可移动空间大小
        """
        # 支持Point对象和元组
        head_x, head_y = (head.x, head.y) if hasattr(head, 'x') else (head[0], head[1])

        # 距离墙壁的距离（归一化）
        wall_distance = min(head_x, head_y, width-1-head_x, height-1-head_y)
        wall_danger = 1.0 / (wall_distance + 1)  # 越近越危险

        # 距离蛇身的最近距离
        if body:
            def get_coords(pos):
                return (pos.x, pos.y) if hasattr(pos, 'x') else (pos[0], pos[1])

            body_distances = [abs(head_x-bx) + abs(head_y-by) for bx, by in map(get_coords, body)]
            min_body_distance = min(body_distances)
            body_danger = 1.0 / (min_body_distance + 1) if min_body_distance > 0 else 1.0
        else:
            body_danger = 0.0

        # 综合危险程度
        danger_level = (wall_danger + body_danger) / 2.0

        return danger_level

    def _detect_trap(self, head, body, food, width: int, height: int) -> bool:
        """
        检测是否陷入死胡同

        判断标准：蛇头周围的有效移动空间是否过少
        """
        x, y = head
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 左、右、上、下

        valid_moves = 0
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            # 检查是否在边界内且不是蛇身
            if (0 <= nx < width and 0 <= ny < height and
                (nx, ny) not in body):
                valid_moves += 1

        # 如果有效移动小于等于1，认为是陷阱
        return valid_moves <= 1

    def calculate_reward(self, state_info: Dict[str, Any]) -> float:
        """
        计算高级奖励

        Args:
            state_info: 状态信息字典

        Returns:
            奖励值
        """
        reward = 0.0

        # 提取状态信息
        game_over = state_info.get('game_over', False)
        reason = state_info.get('reason', None)
        ate_food = state_info.get('ate_food', False)
        snake_head = state_info.get('snake_head')
        snake_body = state_info.get('snake_body', [])
        food = state_info.get('food')
        width = state_info.get('width', 20)
        height = state_info.get('height', 20)
        steps = state_info.get('steps', 0)

        # 游戏结束处理
        if game_over:
            if reason in ['hit_wall', 'hit_self']:
                reward += self.config['death_penalty']
            elif reason == 'starvation':
                reward += self.config['starvation_penalty']

            # 重置状态
            self.previous_distance = None
            self.previous_length = 1
            self.trap_counter = 0
            return reward

        # 吃食物奖励（考虑蛇长度）
        if ate_food:
            current_length = len(snake_body) + 1  # 蛇头 + 蛇身
            length_bonus = (current_length - 1) * self.config['length_bonus_scale']
            food_reward = self.config['base_food_reward'] + length_bonus
            reward += food_reward

            self.previous_distance = None  # 重置距离
            self.trap_counter = 0  # 重置陷阱计数器
            return reward

        # 距离变化奖励
        if snake_head is not None and food is not None:
            current_distance = self._calculate_manhattan_distance(snake_head, food)

            if self.previous_distance is not None:
                distance_change = self.previous_distance - current_distance
                distance_reward = distance_change * self.config['distance_reward_scale']
                reward += distance_reward

                # 如果距离没有改善，增加陷阱计数
                if distance_change <= 0:
                    self.trap_counter += 1
                else:
                    self.trap_counter = max(0, self.trap_counter - 1)

            self.previous_distance = current_distance

        # 危险区域惩罚
        if snake_head is not None:
            danger_level = self._calculate_danger_level(snake_head, snake_body, width, height)
            danger_penalty = danger_level * self.config['danger_penalty_scale']
            reward += danger_penalty

        # 陷阱惩罚
        if self.trap_counter > 5:  # 连续5步没有接近食物
            reward += self.config['trap_penalty']
            self.trap_counter = 0  # 重置计数器

        # 时间效率惩罚（鼓励更快完成）
        time_penalty = steps * self.config['time_penalty_scale']
        reward += time_penalty

        # 生存奖励
        reward += self.config['survival_reward']

        return reward


class AggressiveRewardFunction(RewardFunction):
    """
    激进奖励函数

    设计理念：
    - 大幅提高距离奖励，鼓励积极向食物移动
    - 简化惩罚机制，只保留必要的死亡惩罚
    - 增加生存奖励，减少保守行为
    - 添加食物接近奖励，引导AI学习路径规划
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)

        default_config = {
            'food_reward': 50.0,           # 食物奖励（大幅提高）
            'death_penalty': -10.0,        # 死亡惩罚（减轻）
            'survival_reward': 0.1,        # 生存奖励（提高）
            'distance_reward_scale': 2.0,  # 距离奖励系数（大幅提高）
            'close_food_bonus': 5.0,       # 接近食物额外奖励
            'close_distance_threshold': 3, # 接近食物的距离阈值
            'loop_penalty': -2.0,          # 死循环惩罚
            'max_loop_steps': 20,          # 检测死循环的最大步数
        }

        self.config.update(default_config)
        self.previous_distance = None
        self.step_history = []  # 记录最近的行动历史，用于检测循环
        self.loop_counter = 0

    def _calculate_manhattan_distance(self, head, food) -> float:
        """计算曼哈顿距离"""
        head_x, head_y = (head.x, head.y) if hasattr(head, 'x') else (head[0], head[1])
        food_x, food_y = (food.x, food.y) if hasattr(food, 'x') else (food[0], food[1])
        return abs(head_x - food_x) + abs(head_y - food_y)

    def _detect_loop(self, current_head, current_food) -> bool:
        """
        检测是否陷入循环

        通过检查最近的蛇头位置是否重复出现来检测循环
        """
        current_pos = (current_head[0], current_head[1]) if isinstance(current_head, (list, tuple)) else (current_head.x, current_head.y)

        # 保持最近20步的历史
        self.step_history.append(current_pos)
        if len(self.step_history) > self.config['max_loop_steps']:
            self.step_history.pop(0)

        # 检查是否有重复的位置（表示可能在循环）
        if len(self.step_history) >= 10:
            recent_positions = self.step_history[-10:]
            if len(set(recent_positions)) < 5:  # 如果10步内只有少于5个不同位置
                return True

        return False

    def calculate_reward(self, state_info: Dict[str, Any]) -> float:
        """
        计算激进奖励

        Args:
            state_info: 状态信息字典

        Returns:
            奖励值
        """
        reward = 0.0

        # 提取状态信息
        game_over = state_info.get('game_over', False)
        reason = state_info.get('reason', None)
        ate_food = state_info.get('ate_food', False)
        snake_head = state_info.get('snake_head')
        food = state_info.get('food')

        # 游戏结束处理
        if game_over:
            if reason in ['hit_wall', 'hit_self']:
                reward += self.config['death_penalty']
            return reward

        # 吃食物奖励（大幅提高）
        if ate_food:
            reward += self.config['food_reward']
            self.previous_distance = None  # 重置距离
            self.step_history.clear()  # 清空历史
            return reward

        # 距离变化奖励（大幅提高系数）
        if snake_head is not None and food is not None:
            current_distance = self._calculate_manhattan_distance(snake_head, food)

            if self.previous_distance is not None:
                distance_change = self.previous_distance - current_distance
                distance_reward = distance_change * self.config['distance_reward_scale']
                reward += distance_reward

                # 接近食物额外奖励
                if current_distance <= self.config['close_distance_threshold']:
                    reward += self.config['close_food_bonus']

            self.previous_distance = current_distance

        # 检测并惩罚循环行为
        if snake_head is not None and food is not None:
            if self._detect_loop(snake_head, food):
                reward += self.config['loop_penalty']
                self.loop_counter += 1
            else:
                self.loop_counter = max(0, self.loop_counter - 1)

        # 生存奖励（提高，鼓励探索）
        reward += self.config['survival_reward']

        return reward


class ProgressiveRewardFunction(RewardFunction):
    """
    渐进式奖励函数

    根据蛇的长度动态调整奖励策略：
    - 短蛇（长度<5）：激进策略，鼓励快速成长
    - 中等蛇（5<=长度<10）：平衡策略
    - 长蛇（长度>=10）：保守策略，避免冒险
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)

        # 短蛇策略（激进）
        self.short_snake_config = {
            'food_reward': 40.0,
            'death_penalty': -5.0,
            'survival_reward': 0.2,
            'distance_reward_scale': 1.5,
            'close_food_bonus': 3.0,
        }

        # 中等蛇策略（平衡）
        self.medium_snake_config = {
            'food_reward': 30.0,
            'death_penalty': -15.0,
            'survival_reward': 0.1,
            'distance_reward_scale': 1.0,
            'close_food_bonus': 2.0,
        }

        # 长蛇策略（保守）
        self.long_snake_config = {
            'food_reward': 25.0,
            'death_penalty': -25.0,
            'survival_reward': 0.05,
            'distance_reward_scale': 0.8,
            'close_food_bonus': 1.0,
            'danger_penalty_scale': -0.1,  # 长蛇时增加危险惩罚
        }

        default_config = {
            'close_distance_threshold': 3,
            'loop_penalty': -1.0,
            'max_loop_steps': 15,
            'length_thresholds': {'short': 5, 'medium': 10},  # 长度阈值
        }

        self.config.update(default_config)
        self.previous_distance = None
        self.step_history = []
        self.loop_counter = 0

    def _get_current_config(self, snake_length: int) -> Dict[str, float]:
        """根据蛇长度选择合适的配置"""
        if snake_length < self.config['length_thresholds']['short']:
            return self.short_snake_config
        elif snake_length < self.config['length_thresholds']['medium']:
            return self.medium_snake_config
        else:
            return self.long_snake_config

    def _calculate_manhattan_distance(self, head, food) -> float:
        """计算曼哈顿距离"""
        head_x, head_y = (head.x, head.y) if hasattr(head, 'x') else (head[0], head[1])
        food_x, food_y = (food.x, food.y) if hasattr(food, 'x') else (food[0], food[1])
        return abs(head_x - food_x) + abs(head_y - food_y)

    def _detect_loop(self, current_head, current_food) -> bool:
        """检测循环行为"""
        current_pos = (current_head[0], current_head[1]) if isinstance(current_head, (list, tuple)) else (current_head.x, current_head.y)

        self.step_history.append(current_pos)
        if len(self.step_history) > self.config['max_loop_steps']:
            self.step_history.pop(0)

        if len(self.step_history) >= 10:
            recent_positions = self.step_history[-10:]
            if len(set(recent_positions)) < 5:
                return True

        return False

    def _calculate_danger_level(self, head, body, width: int, height: int) -> float:
        """计算危险程度（仅长蛇时使用）"""
        head_x, head_y = (head.x, head.y) if hasattr(head, 'x') else (head[0], head[1])

        wall_distance = min(head_x, head_y, width-1-head_x, height-1-head_y)
        wall_danger = 1.0 / (wall_distance + 1)

        if body:
            def get_coords(pos):
                return (pos.x, pos.y) if hasattr(pos, 'x') else (pos[0], pos[1])

            body_distances = [abs(head_x-bx) + abs(head_y-by) for bx, by in map(get_coords, body)]
            min_body_distance = min(body_distances)
            body_danger = 1.0 / (min_body_distance + 1) if min_body_distance > 0 else 1.0
        else:
            body_danger = 0.0

        return (wall_danger + body_danger) / 2.0

    def calculate_reward(self, state_info: Dict[str, Any]) -> float:
        """
        计算渐进式奖励

        Args:
            state_info: 状态信息字典

        Returns:
            奖励值
        """
        reward = 0.0

        # 提取状态信息
        game_over = state_info.get('game_over', False)
        reason = state_info.get('reason', None)
        ate_food = state_info.get('ate_food', False)
        snake_head = state_info.get('snake_head')
        snake_body = state_info.get('snake_body', [])
        food = state_info.get('food')
        width = state_info.get('width', 20)
        height = state_info.get('height', 20)

        # 计算当前蛇长度
        current_length = len(snake_body) + 1 if snake_body else 1
        current_config = self._get_current_config(current_length)

        # 游戏结束处理
        if game_over:
            if reason in ['hit_wall', 'hit_self']:
                reward += current_config['death_penalty']
            return reward

        # 吃食物奖励
        if ate_food:
            reward += current_config['food_reward']
            self.previous_distance = None
            self.step_history.clear()
            return reward

        # 距离变化奖励
        if snake_head is not None and food is not None:
            current_distance = self._calculate_manhattan_distance(snake_head, food)

            if self.previous_distance is not None:
                distance_change = self.previous_distance - current_distance
                distance_reward = distance_change * current_config['distance_reward_scale']
                reward += distance_reward

                # 接近食物额外奖励
                if current_distance <= self.config['close_distance_threshold']:
                    reward += current_config['close_food_bonus']

            self.previous_distance = current_distance

        # 长蛇时增加危险惩罚
        if current_length >= self.config['length_thresholds']['medium']:
            if snake_head is not None:
                danger_level = self._calculate_danger_level(snake_head, snake_body, width, height)
                danger_penalty = danger_level * current_config.get('danger_penalty_scale', 0)
                reward += danger_penalty

        # 检测并惩罚循环行为
        if snake_head is not None and food is not None:
            if self._detect_loop(snake_head, food):
                reward += self.config['loop_penalty']
                self.loop_counter += 1
            else:
                self.loop_counter = max(0, self.loop_counter - 1)

        # 生存奖励
        reward += current_config['survival_reward']

        return reward


# 奖励函数工厂
def create_reward_function(reward_type: str = 'advanced', config: Optional[Dict[str, Any]] = None) -> RewardFunction:
    """
    创建奖励函数的工厂函数

    Args:
        reward_type: 奖励函数类型 ('basic', 'distance', 'advanced')
        config: 配置参数

    Returns:
        奖励函数实例
    """
    if reward_type == 'basic':
        return BasicRewardFunction(config)
    elif reward_type == 'distance':
        return DistanceBasedRewardFunction(config)
    elif reward_type == 'advanced':
        return AdvancedRewardFunction(config)
    elif reward_type == 'aggressive':
        return AggressiveRewardFunction(config)
    elif reward_type == 'progressive':
        return ProgressiveRewardFunction(config)
    else:
        raise ValueError(f"未知的奖励函数类型: {reward_type}")


# 测试代码
if __name__ == "__main__":
    # 测试不同奖励函数
    reward_functions = [
        ('basic', BasicRewardFunction()),
        ('distance', DistanceBasedRewardFunction()),
        ('advanced', AdvancedRewardFunction()),
        ('aggressive', AggressiveRewardFunction()),
        ('progressive', ProgressiveRewardFunction()),
    ]

    # 测试场景
    test_scenarios = [
        {
            'name': '吃食物',
            'state': {'ate_food': True, 'game_over': False}
        },
        {
            'name': '撞墙死亡',
            'state': {'game_over': True, 'reason': 'hit_wall'}
        },
        {
            'name': '饥饿死亡',
            'state': {'game_over': True, 'reason': 'starvation'}
        },
        {
            'name': '正常移动',
            'state': {
                'game_over': False,
                'snake_head': Point(5, 5),
                'food': Point(7, 7),
                'snake_body': [Point(5, 4)],
                'width': 10,
                'height': 10,
                'steps': 10
            }
        }
    ]

    for rf_name, rf in reward_functions:
        print(f"\n=== {rf_name.upper()} 奖励函数测试 ===")

        for scenario in test_scenarios:
            reward = rf.calculate_reward(scenario['state'])
            print(f"{scenario['name']:10}: {reward:+.3f}")

    print("\n✅ 奖励函数测试完成!")
