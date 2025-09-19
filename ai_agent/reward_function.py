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










class SimplifiedRewardFunction(RewardFunction):
    """
    简化奖励函数

    完全简化的奖励设计，只考虑四个基本情况：
    - 吃到食物: +100
    - 死亡: -100
    - 靠近食物: +0.1
    - 距离不变或远离: -0.1
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)

        default_config = {
            'food_reward': 100.0,      # 吃食物奖励
            'death_penalty': -100.0,   # 死亡惩罚
            'closer_reward': 0.1,      # 靠近食物奖励
            'farther_penalty': -0.1,   # 距离不变或远离惩罚
        }

        self.config.update(default_config)
        self.previous_distance = None

    def _calculate_manhattan_distance(self, head, food) -> float:
        """计算蛇头到食物的曼哈顿距离

        曼哈顿距离是两个点在网格上的最短路径长度（不允许对角移动）。
        用于奖励函数中评估蛇头距离食物的远近。

        Args:
            head: 蛇头位置，支持Point对象或(x,y)元组
            food: 食物位置，支持Point对象或(x,y)元组

        Returns:
            曼哈顿距离（整数值）
        """
        head_x, head_y = (head.x, head.y) if hasattr(head, 'x') else (head[0], head[1])
        food_x, food_y = (food.x, food.y) if hasattr(food, 'x') else (food[0], food[1])
        return abs(head_x - food_x) + abs(head_y - food_y)

    def calculate_reward(self, state_info: Dict[str, Any]) -> float:
        """
        计算简化奖励

        Args:
            state_info: 状态信息字典，包含：
                - 'game_over': 是否游戏结束
                - 'reason': 结束原因 ('hit_wall', 'hit_self', 'starvation')
                - 'ate_food': 是否吃到食物
                - 'snake_head': 蛇头位置
                - 'food': 食物位置

        Returns:
            奖励值
        """
        # 死亡惩罚（优先处理）
        game_over = state_info.get('game_over', False)
        if game_over:
            self.previous_distance = None  # 重置距离
            return self.config['death_penalty']

        # 吃食物奖励
        ate_food = state_info.get('ate_food', False)
        if ate_food:
            self.previous_distance = None  # 重置距离
            return self.config['food_reward']

        # 计算距离变化
        snake_head = state_info.get('snake_head')
        food = state_info.get('food')

        if snake_head is not None and food is not None:
            current_distance = self._calculate_manhattan_distance(snake_head, food)

            if self.previous_distance is not None:
                distance_change = self.previous_distance - current_distance

                if distance_change > 0:
                    # 距离变近（靠近食物）
                    reward = self.config['closer_reward']
                else:
                    # 距离不变或变远
                    reward = self.config['farther_penalty']

                self.previous_distance = current_distance
                return reward

            # 第一次计算距离，只记录，不给奖励
            self.previous_distance = current_distance

        # 默认情况（没有足够信息计算距离变化）
        return self.config['farther_penalty']


# 奖励函数工厂
def create_reward_function(reward_type: str = 'simplified', config: Optional[Dict[str, Any]] = None) -> RewardFunction:
    """
    创建奖励函数的工厂函数

    Args:
        reward_type: 奖励函数类型 ('simplified')
        config: 配置参数

    Returns:
        奖励函数实例
    """
    if reward_type == 'simplified':
        return SimplifiedRewardFunction(config)
    else:
        raise ValueError(f"未知的奖励函数类型: {reward_type}. 只支持 'simplified' 类型")


# 测试代码
if __name__ == "__main__":
    # 测试简化奖励函数
    print("=== SIMPLIFIED 奖励函数测试 ===")

    rf = SimplifiedRewardFunction()

    # 测试场景
    test_scenarios = [
        {
            'name': '吃食物',
            'state': {'ate_food': True, 'game_over': False}
        },
        {
            'name': '死亡',
            'state': {'game_over': True, 'reason': 'hit_wall'}
        },
        {
            'name': '第一次移动',
            'state': {
                'game_over': False,
                'ate_food': False,
                'snake_head': Point(5, 5),
                'food': Point(7, 7)
            }
        },
        {
            'name': '靠近食物',
            'state': {
                'game_over': False,
                'ate_food': False,
                'snake_head': Point(6, 6),  # 从(5,5)到(6,6)，距离从4变为2
                'food': Point(7, 7)
            }
        },
        {
            'name': '远离食物',
            'state': {
                'game_over': False,
                'ate_food': False,
                'snake_head': Point(4, 4),  # 从(6,6)到(4,4)，距离从2变为6
                'food': Point(7, 7)
            }
        }
    ]

    for scenario in test_scenarios:
        reward = rf.calculate_reward(scenario['state'])
        print(f"{scenario['name']:12}: {reward:+.3f}")

    print("\n✅ 简化奖励函数测试完成!")
