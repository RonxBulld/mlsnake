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
    - 吃到食物: +100 × 蛇身体长度（含蛇头）
    - 死亡: -100 × 蛇身体长度（含蛇头）
    - 靠近食物: +1.1 × 蛇身体长度
    - 距离不变或远离: -0.9 × 蛇身体长度
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)

        default_config = {
            'food_reward': 100.0,      # 吃食物奖励
            'death_penalty': -100.0,   # 死亡惩罚
            'closer_reward': 1.1,      # 靠近食物奖励（基数），最终乘以蛇长
            'farther_penalty': -0.9,   # 距离不变或远离惩罚（基数），最终乘以蛇长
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
            snake_body = state_info.get('snake_body') or []
            snake_length = len(snake_body) + 1  # 蛇身段数 + 蛇头
            return -100.0 * snake_length

        # 吃食物奖励
        ate_food = state_info.get('ate_food', False)
        if ate_food:
            self.previous_distance = None  # 重置距离
            snake_body = state_info.get('snake_body') or []
            snake_length = len(snake_body) + 1
            return 100.0 * snake_length

        # 计算距离变化
        snake_head = state_info.get('snake_head')
        food = state_info.get('food')

        if snake_head is not None and food is not None:
            current_distance = self._calculate_manhattan_distance(snake_head, food)

            if self.previous_distance is not None:
                distance_change = self.previous_distance - current_distance

                # 依据蛇长缩放微奖励
                snake_body = state_info.get('snake_body') or []
                snake_length = len(snake_body) + 1

                if distance_change > 0:
                    # 距离变近（靠近食物）
                    reward = self.config['closer_reward'] * snake_length
                else:
                    # 距离不变或变远
                    reward = self.config['farther_penalty'] * snake_length

                self.previous_distance = current_distance
                return reward

            # 第一次计算距离，只记录，不给奖励
            self.previous_distance = current_distance

        # 默认情况（没有足够信息计算距离变化），按蛇长缩放回退惩罚
        snake_body = state_info.get('snake_body') or []
        snake_length = len(snake_body) + 1
        return self.config['farther_penalty'] * snake_length

class ImprovedRewardFunction(RewardFunction):
    """
    改进奖励函数 - 解决Action原地转圈问题

    改进的设计考虑更多因素：
    - 吃到食物: +100 (高奖励)
    - 死亡: -100 (强惩罚)
    - 靠近食物: +1.0 (正激励主动接近)
    - 远离食物: -2.0 (负惩罚防止远离)
    - 生存奖励: +0.1 (鼓励长期生存)
    - 动作重复惩罚: 动态惩罚 (防止原地转圈)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)

        default_config = {
            'food_reward': 100.0,        # 吃食物奖励
            'death_penalty': -100.0,     # 死亡惩罚
            'closer_reward': 1.0,        # 基础靠近奖励系数（会结合距离变化幅度）
            'farther_penalty': -0.5,     # 基础远离惩罚系数（会结合距离变化幅度）
            'survival_reward': 0.1,      # 生存奖励
            'action_repeat_penalty': -0.2, # 摇摆/连续转弯惩罚
            'max_repeat_window': 3,      # 重复检测窗口大小
            'wall_distance_penalty': -0.2, # 贴墙惩罚（距离为0或1时）
        }

        self.config.update(default_config)
        self.previous_distance = None
        self.action_history = []  # 记录最近动作历史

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

    def _check_action_repeat(self, current_action: int) -> float:
        """
        检查动作重复模式并返回惩罚

        Args:
            current_action: 当前执行的动作

        Returns:
            重复惩罚值（负值表示惩罚）
        """
        # 更新动作历史
        self.action_history.append(current_action)

        # 保持历史长度在窗口大小内
        if len(self.action_history) > self.config['max_repeat_window']:
            self.action_history.pop(0)

        # 如果历史记录不够，不计算重复惩罚
        if len(self.action_history) < self.config['max_repeat_window']:
            return 0.0

        # 仅惩罚摇摆与连续转弯
        # 模式1：左右摇摆 ...0,1,0,1 或 1,0,1,0
        if self.action_history == [0,1,0] or self.action_history == [1,0,1]:
            return self.config['action_repeat_penalty']
        # 模式2：连续转弯 0,0 或 1,1（直行不惩罚）
        if len(self.action_history) >= 2 and self.action_history[-1] == self.action_history[-2] and self.action_history[-1] in (0,1):
            return self.config['action_repeat_penalty'] * 0.5

        return 0.0

    def calculate_reward(self, state_info: Dict[str, Any]) -> float:
        """
        计算改进奖励

        Args:
            state_info: 状态信息字典，包含：
                - 'game_over': 是否游戏结束
                - 'reason': 结束原因 ('hit_wall', 'hit_self', 'starvation')
                - 'ate_food': 是否吃到食物
                - 'snake_head': 蛇头位置
                - 'food': 食物位置
                - 'action': 当前执行的动作 (可选，用于重复检测)

        Returns:
            奖励值
        """
        # 死亡惩罚（优先处理）
        game_over = state_info.get('game_over', False)
        if game_over:
            self.previous_distance = None  # 重置距离
            self.action_history.clear()  # 重置动作历史
            return self.config['death_penalty']

        # 吃食物奖励
        ate_food = state_info.get('ate_food', False)
        if ate_food:
            self.previous_distance = None  # 重置距离
            # 吃食物时不清空动作历史，因为这是一个积极的行为
            return self.config['food_reward']

        # 基础生存奖励
        reward = self.config['survival_reward']

        # 检查动作重复惩罚
        current_action = state_info.get('action')
        if current_action is not None:
            repeat_penalty = self._check_action_repeat(current_action)
            reward += repeat_penalty

        # 计算距离变化奖励
        snake_head = state_info.get('snake_head')
        food = state_info.get('food')

        if snake_head is not None and food is not None:
            current_distance = self._calculate_manhattan_distance(snake_head, food)

            # 距离塑形：按距离变化幅度给予奖励
            if self.previous_distance is not None:
                distance_change = self.previous_distance - current_distance
                # 归一化系数：用网格半周长近似最大距离
                # 优先使用state_info中的宽高，其次使用配置，最后默认20
                width = state_info.get('width', self.config.get('width', 20))
                height = state_info.get('height', self.config.get('height', 20))
                norm = max(1.0, (width + height))
                shaped = (distance_change / norm)
                if distance_change > 0:
                    reward += self.config['closer_reward'] * shaped * norm  # 恢复幅度量纲
                elif distance_change < 0:
                    reward += self.config['farther_penalty'] * (-shaped) * norm

            # 靠墙惩罚
            if hasattr(snake_head, 'x'):
                x, y = snake_head.x, snake_head.y
            else:
                x, y = snake_head
            w = state_info.get('width', self.config.get('width', 20))
            h = state_info.get('height', self.config.get('height', 20))
            dist_wall = min(x, y, w-1-x, h-1-y)
            if dist_wall <= 0:
                reward += self.config['wall_distance_penalty'] * 2.0
            elif dist_wall == 1:
                reward += self.config['wall_distance_penalty']

            self.previous_distance = current_distance

        return reward


# 奖励函数工厂
def create_reward_function(reward_type: str = 'improved', config: Optional[Dict[str, Any]] = None) -> RewardFunction:
    """
    创建奖励函数的工厂函数

    Args:
        reward_type: 奖励函数类型 ('simplified', 'improved')
        config: 配置参数

    Returns:
        奖励函数实例
    """
    if reward_type == 'simplified':
        return SimplifiedRewardFunction(config)
    elif reward_type == 'improved':
        return ImprovedRewardFunction(config)
    else:
        raise ValueError(f"未知的奖励函数类型: {reward_type}. 支持的类型: 'simplified', 'improved'")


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

    # 测试改进奖励函数
    print("\n=== IMPROVED 奖励函数测试 ===")

    irf = ImprovedRewardFunction()

    # 改进奖励函数测试场景
    improved_test_scenarios = [
        {
            'name': '吃食物',
            'state': {'ate_food': True, 'game_over': False, 'action': 0}
        },
        {
            'name': '死亡',
            'state': {'game_over': True, 'reason': 'hit_wall', 'action': 0}
        },
        {
            'name': '生存奖励',
            'state': {
                'game_over': False,
                'ate_food': False,
                'snake_head': Point(5, 5),
                'food': Point(7, 7),
                'action': 2  # 直行
            }
        },
        {
            'name': '靠近食物',
            'state': {
                'game_over': False,
                'ate_food': False,
                'snake_head': Point(6, 6),  # 从(5,5)到(6,6)，距离从4变为2
                'food': Point(7, 7),
                'action': 1  # 右转
            }
        },
        {
            'name': '远离食物',
            'state': {
                'game_over': False,
                'ate_food': False,
                'snake_head': Point(4, 4),  # 从(6,6)到(4,4)，距离从2变为6
                'food': Point(7, 7),
                'action': 0  # 左转
            }
        },
        {
            'name': '动作重复惩罚',
            'state': {
                'game_over': False,
                'ate_food': False,
                'snake_head': Point(6, 6),
                'food': Point(7, 7),
                'action': 0  # 连续左转（第3次）
            }
        }
    ]

    # 先执行一些动作来建立历史记录
    print("建立动作历史...")
    for i in range(2):  # 执行2次左转，建立历史
        irf.calculate_reward({
            'game_over': False,
            'ate_food': False,
            'snake_head': Point(5, 5),
            'food': Point(7, 7),
            'action': 0  # 左转
        })

    print("测试场景结果:")
    for scenario in improved_test_scenarios:
        reward = irf.calculate_reward(scenario['state'])
        action_name = ['左转', '右转', '直行'][scenario['state'].get('action', 2)]
        print(f"{scenario['name']:12} ({action_name}): {reward:+.3f}")

    print("\n✅ 改进奖励函数测试完成!")
    print("💡 新特性:")
    print("   • 生存奖励: +0.1 (鼓励长期生存)")
    print("   • 靠近奖励: +1.0 (激励接近食物)")
    print("   • 远离惩罚: -2.0 (阻止远离食物)")
    print("   • 重复惩罚: -0.5 (防止原地转圈)")
