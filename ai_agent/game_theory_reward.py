"""
基于游戏理论的奖励函数优化

该模块实现了基于游戏理论概念的奖励函数设计：
- 纳什均衡：平衡探索与利用
- 零和博弈：蛇与环境对抗
- 最小最大策略：避免最坏情况
- 风险评估：基于概率的决策
- 长期规划：考虑未来状态价值

核心思想：将贪吃蛇游戏建模为蛇与环境之间的策略博弈
"""

import numpy as np
import math
from typing import Dict, Any, Optional, Tuple, List
from .reward_function import RewardFunction


class GameTheoryRewardFunction(RewardFunction):
    """
    基于游戏理论的奖励函数

    综合考虑：
    - 纳什均衡：探索-利用平衡
    - 风险评估：基于概率的生存分析
    - 零和博弈：蛇 vs 环境
    - 最小最大策略：避免灾难性决策
    - 长期价值：考虑未来状态
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)

        # 游戏理论参数
        default_config = {
            # 基础奖励
            'food_reward': 25.0,              # 吃食物奖励
            'death_penalty': -50.0,           # 死亡惩罚
            'starvation_penalty': -15.0,      # 饥饿惩罚

            # 纳什均衡参数
            'exploration_bonus': 0.5,         # 探索奖励
            'exploitation_bonus': 1.0,        # 利用奖励

            # 风险评估参数
            'risk_penalty_scale': -2.0,       # 风险惩罚系数
            'safety_margin': 3,               # 安全边际（最小安全距离）
            'survival_probability_weight': 0.8, # 生存概率权重

            # 零和博弈参数
            'environmental_pressure': -0.1,   # 环境压力（时间惩罚）
            'territory_control_bonus': 0.3,   # 领土控制奖励

            # 最小最大策略参数
            'worst_case_penalty': -5.0,       # 最坏情况惩罚
            'minimax_depth': 2,               # 最小最大搜索深度

            # 长期规划参数
            'future_discount': 0.9,           # 未来折扣因子
            'strategic_planning_horizon': 5,  # 战略规划视野

            # 自适应参数
            'adaptive_learning_rate': 0.01,   # 自适应学习率
            'performance_memory_size': 100,   # 性能记忆大小
        }

        self.config.update(default_config)

        # 状态记忆
        self.previous_state = None
        self.action_history = []
        self.performance_memory = []
        self.risk_assessment_history = []

        # 策略评估
        self.nash_equilibrium_tracker = {
            'exploration_actions': 0,
            'exploitation_actions': 0,
            'total_actions': 0
        }

    def _calculate_nash_equilibrium_score(self, state_info: Dict[str, Any]) -> float:
        """
        计算纳什均衡得分

        平衡探索（寻找新食物）和利用（优化当前路径）
        """
        snake_head = state_info.get('snake_head')
        food = state_info.get('food')
        snake_body = state_info.get('snake_body', [])

        if not snake_head or not food:
            return 0.0

        # 计算到食物的距离
        distance_to_food = abs(snake_head[0] - food[0]) + abs(snake_head[1] - food[1])

        # 计算探索度（基于未探索区域）
        width, height = state_info.get('width', 20), state_info.get('height', 20)
        total_cells = width * height
        explored_cells = len(set([(x, y) for x, y in snake_body] + [snake_head]))
        exploration_ratio = explored_cells / total_cells

        # 纳什均衡：平衡探索和利用
        exploration_score = exploration_ratio * self.config['exploration_bonus']
        exploitation_score = (1.0 / (distance_to_food + 1)) * self.config['exploitation_bonus']

        # 更新纳什均衡跟踪器
        if exploration_ratio > 0.7:  # 高探索度
            self.nash_equilibrium_tracker['exploration_actions'] += 1
        else:  # 高利用度
            self.nash_equilibrium_tracker['exploitation_actions'] += 1
        self.nash_equilibrium_tracker['total_actions'] += 1

        return exploration_score + exploitation_score

    def _calculate_risk_assessment(self, state_info: Dict[str, Any]) -> Tuple[float, float]:
        """
        风险评估：计算生存概率和风险水平

        Returns:
            (risk_penalty, survival_probability)
        """
        snake_head = state_info.get('snake_head')
        snake_body = state_info.get('snake_body', [])
        width, height = state_info.get('width', 20), state_info.get('height', 20)

        if not snake_head:
            return self.config['worst_case_penalty'], 0.0

        x, y = snake_head

        # 计算危险因素
        danger_factors = []

        # 1. 距离墙壁的危险
        wall_distances = [x, y, width-1-x, height-1-y]
        min_wall_distance = min(wall_distances)
        wall_risk = 1.0 / (min_wall_distance + 1)
        danger_factors.append(wall_risk)

        # 2. 距离蛇身的危险
        if snake_body:
            body_distances = [abs(x-bx) + abs(y-by) for bx, by in snake_body]
            min_body_distance = min(body_distances) if body_distances else float('inf')
            body_risk = 1.0 / (min_body_distance + 1) if min_body_distance < float('inf') else 0
            danger_factors.append(body_risk)

        # 3. 移动空间限制
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        valid_moves = 0
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if (0 <= nx < width and 0 <= ny < height and
                (nx, ny) not in snake_body):
                valid_moves += 1

        space_risk = 1.0 - (valid_moves / 4.0)  # 空间受限程度
        danger_factors.append(space_risk)

        # 综合风险水平
        overall_risk = np.mean(danger_factors)

        # 生存概率计算（基于危险水平和安全边际）
        safety_margin = self.config['safety_margin']
        survival_prob = max(0.0, 1.0 - (overall_risk / safety_margin))

        # 风险惩罚
        risk_penalty = overall_risk * self.config['risk_penalty_scale']

        # 记录风险评估历史
        self.risk_assessment_history.append({
            'risk_level': overall_risk,
            'survival_prob': survival_prob,
            'valid_moves': valid_moves
        })

        # 保持历史记录大小
        if len(self.risk_assessment_history) > self.config['performance_memory_size']:
            self.risk_assessment_history.pop(0)

        return risk_penalty, survival_prob

    def _calculate_zero_sum_score(self, state_info: Dict[str, Any]) -> float:
        """
        零和博弈得分：蛇 vs 环境

        环境的目标是让蛇死亡，蛇的目标是生存并得分
        """
        snake_length = len(state_info.get('snake_body', [])) + 1
        steps = state_info.get('steps', 0)
        width, height = state_info.get('width', 20), state_info.get('height', 20)

        # 环境压力：随着时间增加，环境变得更具敌意
        environmental_pressure = self.config['environmental_pressure'] * math.log(steps + 1)

        # 领土控制：蛇控制的区域比例
        total_area = width * height
        controlled_area = snake_length  # 近似为蛇长度
        territory_control = controlled_area / total_area
        territory_bonus = territory_control * self.config['territory_control_bonus']

        # 零和得分：蛇的收益 = -环境的收益
        zero_sum_score = territory_bonus + environmental_pressure

        return zero_sum_score

    def _calculate_minimax_score(self, state_info: Dict[str, Any]) -> float:
        """
        最小最大策略得分：考虑最坏情况

        评估当前决策的最坏可能后果
        """
        snake_head = state_info.get('snake_head')
        snake_body = state_info.get('snake_body', [])
        width, height = state_info.get('width', 20), state_info.get('height', 20)

        if not snake_head:
            return self.config['worst_case_penalty']

        # 模拟可能的移动后果
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        worst_case_penalty = 0

        for dx, dy in directions:
            nx, ny = snake_head[0] + dx, snake_head[1] + dy

            # 检查移动后果
            if not (0 <= nx < width and 0 <= ny < height):
                # 撞墙 - 最坏情况
                worst_case_penalty = max(worst_case_penalty, self.config['death_penalty'])
            elif (nx, ny) in snake_body:
                # 撞自己 - 最坏情况
                worst_case_penalty = max(worst_case_penalty, self.config['death_penalty'])
            else:
                # 计算该移动的风险
                move_risk = self._calculate_move_risk((nx, ny), snake_body, width, height)
                worst_case_penalty = max(worst_case_penalty, move_risk * self.config['risk_penalty_scale'])

        # 最小最大得分：考虑最坏情况但不过度悲观
        minimax_score = -worst_case_penalty * 0.5  # 减轻最坏情况的影响

        return minimax_score

    def _calculate_move_risk(self, position: Tuple[int, int],
                           snake_body: List[Tuple[int, int]],
                           width: int, height: int) -> float:
        """计算特定位置的风险水平"""
        x, y = position

        # 距离墙壁
        wall_dist = min(x, y, width-1-x, height-1-y)
        wall_risk = 1.0 / (wall_dist + 1)

        # 距离蛇身
        if snake_body:
            body_dists = [abs(x-bx) + abs(y-by) for bx, by in snake_body]
            body_risk = 1.0 / (min(body_dists) + 1) if body_dists else 0
        else:
            body_risk = 0

        return (wall_risk + body_risk) / 2.0

    def _calculate_long_term_value(self, state_info: Dict[str, Any]) -> float:
        """
        长期价值评估：考虑未来规划视野
        """
        snake_head = state_info.get('snake_head')
        food = state_info.get('food')
        snake_length = len(state_info.get('snake_body', [])) + 1

        if not snake_head or not food:
            return 0.0

        # 当前到食物的距离
        current_distance = abs(snake_head[0] - food[0]) + abs(snake_head[1] - food[1])

        # 估计未来价值：考虑蛇长度增长潜力
        future_value = 0
        discount = self.config['future_discount']

        for i in range(1, self.config['strategic_planning_horizon'] + 1):
            # 假设每次吃食物长度+1，距离重置
            potential_length = snake_length + i
            step_value = self.config['food_reward'] * (potential_length ** 0.5)  # 长度奖励递减
            future_value += step_value * (discount ** i)

        # 距离惩罚：距离越远，长期价值越低
        distance_penalty = -current_distance * 0.1

        return future_value * 0.1 + distance_penalty  # 缩放长期价值影响

    def _adaptive_parameter_tuning(self, state_info: Dict[str, Any]):
        """
        自适应参数调节：基于历史性能调整奖励参数
        """
        if len(self.performance_memory) < 10:
            return

        # 计算近期性能
        recent_performance = self.performance_memory[-10:]
        avg_performance = np.mean(recent_performance)

        # 根据性能调整风险评估权重
        if avg_performance > 0.5:  # 表现良好，增加风险敏感度
            self.config['risk_penalty_scale'] *= (1 + self.config['adaptive_learning_rate'])
        else:  # 表现不佳，降低风险敏感度鼓励探索
            self.config['risk_penalty_scale'] *= (1 - self.config['adaptive_learning_rate'])

        # 保持参数在合理范围内
        self.config['risk_penalty_scale'] = np.clip(
            self.config['risk_penalty_scale'], -5.0, -0.5
        )

    def calculate_reward(self, state_info: Dict[str, Any]) -> float:
        """
        计算基于游戏理论的综合奖励

        集成多种游戏理论概念：
        - 纳什均衡：探索-利用平衡
        - 风险评估：生存概率分析
        - 零和博弈：蛇 vs 环境
        - 最小最大策略：最坏情况考虑
        - 长期规划：未来价值评估
        """
        reward = 0.0

        # 基础事件处理
        game_over = state_info.get('game_over', False)
        reason = state_info.get('reason', None)
        ate_food = state_info.get('ate_food', False)

        # 死亡惩罚
        if game_over:
            if reason in ['hit_wall', 'hit_self']:
                reward += self.config['death_penalty']
            elif reason == 'starvation':
                reward += self.config['starvation_penalty']

            # 记录性能用于自适应调整
            self.performance_memory.append(0)  # 失败
            if len(self.performance_memory) > self.config['performance_memory_size']:
                self.performance_memory.pop(0)

            return reward

        # 吃食物奖励
        if ate_food:
            reward += self.config['food_reward']

            # 记录性能
            self.performance_memory.append(1)  # 成功
            if len(self.performance_memory) > self.config['performance_memory_size']:
                self.performance_memory.pop(0)

        # 游戏理论组件
        if not game_over:
            # 1. 纳什均衡得分
            nash_score = self._calculate_nash_equilibrium_score(state_info)
            reward += nash_score

            # 2. 风险评估
            risk_penalty, survival_prob = self._calculate_risk_assessment(state_info)
            reward += risk_penalty
            reward += survival_prob * self.config['survival_probability_weight']

            # 3. 零和博弈得分
            zero_sum_score = self._calculate_zero_sum_score(state_info)
            reward += zero_sum_score

            # 4. 最小最大策略得分
            minimax_score = self._calculate_minimax_score(state_info)
            reward += minimax_score

            # 5. 长期价值
            long_term_value = self._calculate_long_term_value(state_info)
            reward += long_term_value

        # 自适应参数调节
        self._adaptive_parameter_tuning(state_info)

        # 存储当前状态用于下一轮比较
        self.previous_state = state_info.copy()

        return reward

    def get_game_theory_stats(self) -> Dict[str, Any]:
        """
        获取游戏理论统计信息

        用于分析和调试奖励函数性能
        """
        stats = {
            'nash_equilibrium_ratio': {
                'exploration': self.nash_equilibrium_tracker['exploration_actions'],
                'exploitation': self.nash_equilibrium_tracker['exploitation_actions'],
                'total': self.nash_equilibrium_tracker['total_actions']
            },
            'risk_assessment': {
                'history_size': len(self.risk_assessment_history),
                'avg_risk_level': np.mean([h['risk_level'] for h in self.risk_assessment_history]) if self.risk_assessment_history else 0,
                'avg_survival_prob': np.mean([h['survival_prob'] for h in self.risk_assessment_history]) if self.risk_assessment_history else 0,
            },
            'performance': {
                'success_rate': np.mean(self.performance_memory) if self.performance_memory else 0,
                'total_episodes': len(self.performance_memory)
            },
            'adaptive_params': {
                'current_risk_penalty_scale': self.config['risk_penalty_scale']
            }
        }

        return stats
