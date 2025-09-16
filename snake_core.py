"""
贪吃蛇游戏核心函数
纯函数实现，支持机器学习训练
"""

import numpy as np
import random
from typing import List, Tuple, Dict, Optional, Union
from enum import Enum

# 游戏状态编码定义
class GameState(Enum):
    """游戏网格中各个位置的状态枚举"""
    EMPTY = 0      # 空地
    SNAKE_BODY = 1 # 蛇身
    SNAKE_HEAD = 2 # 蛇头
    FOOD = 3       # 食物

    def __str__(self):
        """返回枚举值的字符串表示"""
        return self.name.lower()

    def __int__(self):
        """返回枚举值的整数表示"""
        return self.value


def get_new_direction(current_direction: str, action: str) -> str:
    """
    根据当前朝向和动作计算新的朝向

    Args:
        current_direction: 当前朝向 ('up', 'down', 'left', 'right')
        action: 动作 ('left', 'right', 'straight')

    Returns:
        新朝向

    Raises:
        ValueError: 当direction或action无效时抛出
        TypeError: 当参数类型不正确时抛出
    """
    # 验证输入类型
    if not isinstance(current_direction, str):
        raise TypeError(f"current_direction必须是字符串，得到{type(current_direction)}")
    if not isinstance(action, str):
        raise TypeError(f"action必须是字符串，得到{type(action)}")

    # 验证输入值
    valid_directions = ['up', 'down', 'left', 'right']
    valid_actions = ['left', 'right', 'straight']

    if current_direction not in valid_directions:
        raise ValueError(f"无效的current_direction: '{current_direction}'，必须是 {valid_directions} 之一")
    if action not in valid_actions:
        raise ValueError(f"无效的action: '{action}'，必须是 {valid_actions} 之一")

    directions = ['up', 'right', 'down', 'left']
    current_idx = directions.index(current_direction)

    if action == 'left':
        new_idx = (current_idx - 1) % 4
    elif action == 'right':
        new_idx = (current_idx + 1) % 4
    else:  # straight
        new_idx = current_idx

    return directions[new_idx]


def get_new_head_position(head: Tuple[int, int], direction: str) -> Tuple[int, int]:
    """
    根据当前蛇头位置和朝向计算新的蛇头位置

    Args:
        head: 当前蛇头坐标 (x, y)
        direction: 朝向 ('up', 'down', 'left', 'right')

    Returns:
        新蛇头坐标

    Raises:
        ValueError: 当direction或head无效时抛出
        TypeError: 当参数类型不正确时抛出
    """
    # 验证输入类型
    if not isinstance(head, tuple):
        raise TypeError(f"head必须是元组，得到{type(head)}")
    if not isinstance(direction, str):
        raise TypeError(f"direction必须是字符串，得到{type(direction)}")

    # 验证head的格式
    if len(head) != 2:
        raise ValueError(f"head必须是包含两个元素的元组，得到{len(head)}个元素")

    # 验证坐标类型
    x, y = head
    if not isinstance(x, int):
        raise TypeError(f"head的x坐标必须是整数，得到{type(x)}")
    if not isinstance(y, int):
        raise TypeError(f"head的y坐标必须是整数，得到{type(y)}")

    # 验证direction的有效性
    valid_directions = ['up', 'down', 'left', 'right']
    if direction not in valid_directions:
        raise ValueError(f"无效的direction: {direction}，必须是 {valid_directions} 之一")

    if direction == 'up':
        return (x, y - 1)
    elif direction == 'down':
        return (x, y + 1)
    elif direction == 'left':
        return (x - 1, y)
    elif direction == 'right':
        return (x + 1, y)


def check_collision(head: Tuple[int, int], body: List[Tuple[int, int]],
                   width: int, height: int) -> Tuple[bool, Optional[str]]:
    """
    检查蛇头是否发生碰撞

    Args:
        head: 蛇头坐标
        body: 蛇身坐标列表
        width: 游戏区域宽度
        height: 游戏区域高度

    Returns:
        (是否碰撞, 碰撞类型)

    Raises:
        ValueError: 当width或height无效时抛出
        TypeError: 当参数类型不正确时抛出
    """
    # 验证输入参数
    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"无效的width: {width}，必须是正整数")
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"无效的height: {height}，必须是正整数")

    # 验证head参数
    if not isinstance(head, tuple) or len(head) != 2:
        raise TypeError(f"head必须是包含两个元素的元组，得到{type(head)}")

    # 验证body参数
    if not isinstance(body, list):
        raise TypeError(f"body必须是列表，得到{type(body)}")

    # 验证body中的每个元素
    for i, segment in enumerate(body):
        if not isinstance(segment, tuple) or len(segment) != 2:
            raise TypeError(f"body[{i}]必须是包含两个元素的元组，得到{type(segment)}")
        if not all(isinstance(coord, int) for coord in segment):
            raise TypeError(f"body[{i}]的坐标必须都是整数，得到{segment}")

    x, y = head

    # 检查撞墙
    if x < 0 or x >= width or y < 0 or y >= height:
        return True, 'hit_wall'

    # 检查撞到蛇身
    if head in body:
        return True, 'hit_self'

    return False, None


def state_to_grid(width: int, height: int, snake_body: List[Tuple[int, int]],
                  snake_head: Tuple[int, int], food: Tuple[int, int]) -> np.ndarray:
    """
    将游戏状态转换为二维数组表示

    Args:
        width: 游戏区域宽度
        height: 游戏区域高度
        snake_body: 蛇身坐标列表
        snake_head: 蛇头坐标
        food: 食物坐标

    Returns:
        二维数组，形状为 (height, width)，编码规则：
        GameState.EMPTY.value (0): 空地
        GameState.SNAKE_BODY.value (1): 蛇身
        GameState.SNAKE_HEAD.value (2): 蛇头
        GameState.FOOD.value (3): 食物

    Raises:
        ValueError: 当width或height无效时抛出
    """
    # 验证输入参数
    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"无效的width: {width}，必须是正整数")
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"无效的height: {height}，必须是正整数")

    # 验证snake_body
    if not isinstance(snake_body, list):
        raise TypeError(f"snake_body必须是列表，得到{type(snake_body)}")
    for i, body_part in enumerate(snake_body):
        if not isinstance(body_part, tuple) or len(body_part) != 2:
            raise TypeError(f"snake_body[{i}]必须是包含两个元素的元组，得到{type(body_part)}")

    # 验证snake_head
    if not isinstance(snake_head, tuple) or len(snake_head) != 2:
        raise TypeError(f"snake_head必须是包含两个元素的元组，得到{type(snake_head)}")
    if not all(isinstance(coord, int) for coord in snake_head):
        raise TypeError("snake_head坐标必须都是整数")

    # 验证food
    if not isinstance(food, tuple) or len(food) != 2:
        raise TypeError(f"food必须是包含两个元素的元组，得到{type(food)}")
    if not all(isinstance(coord, int) for coord in food):
        raise TypeError("food坐标必须都是整数")

    # 创建空的游戏盘面
    grid = np.zeros((height, width), dtype=np.int32)

    # 放置蛇身
    for x, y in snake_body:
        if 0 <= x < width and 0 <= y < height:
            grid[y, x] = GameState.SNAKE_BODY.value

    # 放置食物
    if 0 <= food[0] < width and 0 <= food[1] < height:
        grid[food[1], food[0]] = GameState.FOOD.value

    # 最后放置蛇头（覆盖蛇身或食物，如果重合的话）
    if 0 <= snake_head[0] < width and 0 <= snake_head[1] < height:
        grid[snake_head[1], snake_head[0]] = GameState.SNAKE_HEAD.value

    return grid


def grid_to_state(grid: np.ndarray) -> Tuple[List[Tuple[int, int]], Tuple[int, int], Tuple[int, int]]:
    """
    将二维数组转换为游戏状态（用于反向转换）

    Args:
        grid: 游戏盘面二维数组

    Returns:
        (snake_body, snake_head, food)

    Raises:
        TypeError: 当grid不是numpy数组时抛出
        ValueError: 当grid维度不正确时抛出

    Note:
        这个函数假设网格是按照state_to_grid的顺序生成的：
        1. 先放置蛇身
        2. 再放置食物
        3. 最后放置蛇头（覆盖蛇身或食物）

        蛇身按照从蛇头到蛇尾的逻辑顺序返回。
        如果蛇头和食物重合，蛇头会覆盖食物，在网格中显示为蛇头。
        这种情况下，我们无法从网格中恢复食物的位置。
    """
    # 验证输入参数
    if not isinstance(grid, np.ndarray):
        raise TypeError(f"grid必须是numpy数组，得到{type(grid)}")

    # 验证数组维度
    if grid.ndim != 2:
        raise ValueError(f"grid必须是二维数组，得到{grid.ndim}维")

    height, width = grid.shape
    snake_body_positions = []
    snake_head = None
    food = None

    # 首先收集所有位置
    for y in range(height):
        for x in range(width):
            if grid[y, x] == GameState.SNAKE_BODY.value:
                snake_body_positions.append((x, y))
            elif grid[y, x] == GameState.SNAKE_HEAD.value:
                snake_head = (x, y)
            elif grid[y, x] == GameState.FOOD.value:
                food = (x, y)

    # 重建蛇身的正确逻辑顺序
    snake_body = []
    if snake_head is not None and snake_body_positions:
        # 从蛇头开始，沿着蛇身追踪
        # 蛇身应该形成连续的路径
        current_positions = set(snake_body_positions)
        ordered_body = []

        # 从蛇头开始，寻找相邻的蛇身段
        current = snake_head
        visited = set([current])

        # 尝试4个方向
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 左、右、上、下

        while current_positions:
            found_next = False
            for dx, dy in directions:
                next_pos = (current[0] + dx, current[1] + dy)
                if next_pos in current_positions and next_pos not in visited:
                    ordered_body.append(next_pos)
                    visited.add(next_pos)
                    current_positions.remove(next_pos)
                    current = next_pos
                    found_next = True
                    break

            if not found_next:
                # 如果没有找到下一个，说明蛇身可能有分支或不连续
                # 简单地添加剩余的位置（按照原始顺序）
                ordered_body.extend(sorted(current_positions))
                break

        snake_body = ordered_body

    # 注意：如果蛇头覆盖了食物，我们无法从网格中恢复食物位置
    # 这种情况下返回None表示需要外部重新生成食物
    # 但是对于1x1网格这种特殊情况，我们知道食物就在蛇头位置
    if food is None and snake_head is not None and width == 1 and height == 1:
        food = snake_head  # 在1x1网格中，食物必然在蛇头位置

    return snake_body, snake_head, food


def snake_game_step(
    grid: np.ndarray,
    direction: str,
    action: str,
    steps: int = 0,
    score: int = 0,
    last_food_steps: int = 0,
    max_starvation_steps: int = 100,
    return_grid: bool = True
) -> Tuple[np.ndarray, bool, Optional[str]]:
    """
    贪吃蛇游戏的核心函数 - 纯函数，使用二维数组表示游戏状态

    Args:
        grid: 二维数组游戏状态，形状为 (height, width)
              编码规则：GameState.EMPTY.value=空地,
                       GameState.SNAKE_BODY.value=蛇身,
                       GameState.SNAKE_HEAD.value=蛇头,
                       GameState.FOOD.value=食物
        direction: 当前朝向 ('up', 'down', 'left', 'right')
        action: 动作 ('left', 'right', 'straight')
        steps: 当前步数
        score: 当前得分
        last_food_steps: 距离上次吃到食物的步数
        max_starvation_steps: 最大允许未进食步数
        return_grid: 必须为True，返回二维数组状态

    Returns:
        (new_grid, game_over, reason)
        new_grid: 新的游戏状态二维数组，形状为 (height, width)
        game_over: 是否结束游戏
        reason: 结束原因 ('hit_wall', 'hit_self', 'starvation', None)

    Raises:
        ValueError: 当输入参数无效时抛出
        TypeError: 当grid不是numpy数组时抛出
    """
    # 验证输入参数
    if not isinstance(grid, np.ndarray):
        raise TypeError(f"grid必须是numpy数组，得到{type(grid)}")
    if grid.ndim != 2:
        raise ValueError(f"grid必须是二维数组，得到{grid.ndim}维")

    height, width = grid.shape

    if not isinstance(steps, int) or steps < 0:
        raise ValueError(f"无效的steps: {steps}，必须是非负整数")
    if not isinstance(score, int):
        raise TypeError(f"score必须是整数，得到{type(score)}")
    if score < 0:
        raise ValueError(f"无效的score: {score}，必须是非负整数")
    if not isinstance(last_food_steps, int) or last_food_steps < 0:
        raise ValueError(f"无效的last_food_steps: {last_food_steps}，必须是非负整数")
    if not isinstance(max_starvation_steps, int) or max_starvation_steps < 0:
        raise ValueError(f"无效的max_starvation_steps: {max_starvation_steps}，必须是非负整数")

    # 验证direction
    if not isinstance(direction, str):
        raise TypeError(f"direction必须是字符串，得到{type(direction)}")
    valid_directions = ['up', 'down', 'left', 'right']
    if direction not in valid_directions:
        raise ValueError(f"无效的direction: '{direction}'，必须是 {valid_directions} 之一")

    # 验证action
    if not isinstance(action, str):
        raise TypeError(f"action必须是字符串，得到{type(action)}")
    valid_actions = ['left', 'right', 'straight']
    if action not in valid_actions:
        raise ValueError(f"无效的action: '{action}'，必须是 {valid_actions} 之一")

    # 从网格中提取蛇头、蛇身和食物的位置
    snake_body, snake_head, food = grid_to_state(grid)

    # 如果无法从网格中恢复食物位置（蛇头覆盖食物的情况），需要特殊处理
    if food is None:
        # 这种情况通常不会发生，因为正常游戏中食物不会被蛇头覆盖
        # 但为了健壮性，我们假设食物在网格中某个空位置
        food = (0, 0)  # 默认位置，实际使用时应该重新生成食物

    # 1. 计算新朝向
    new_direction = get_new_direction(direction, action)

    # 2. 计算新蛇头位置
    new_head = get_new_head_position(snake_head, new_direction)

    # 3. 检查是否吃到食物
    # 吃食物有两个时机：1) 移动前蛇头就在食物位置 2) 移动后蛇头到达食物位置
    ate_food = (snake_head == food) or (new_head == food)

    # 4. 检查碰撞（注意：吃食物优先于碰撞检查）
    collision, collision_reason = check_collision(new_head, snake_body, width, height)
    if collision:
        # 返回当前网格状态，游戏结束
        return grid.copy(), True, collision_reason

    # 5. 更新蛇身
    new_body = snake_body.copy()
    if ate_food:
        # 吃到食物，蛇身增长，新食物位置需要外部生成
        new_body.insert(0, snake_head)
        new_score = score + 1
        new_last_food_steps = 0
        new_food = food  # 保持原有食物，实际使用时需要重新生成
    else:
        # 没吃到食物，蛇正常移动
        new_body.insert(0, snake_head)
        new_body.pop()  # 移除尾部
        new_score = score
        new_last_food_steps = last_food_steps + 1

    # 6. 检查长时间未进食
    if new_last_food_steps >= max_starvation_steps:
        # 创建新的网格状态
        new_grid = state_to_grid(width, height, new_body, new_head, new_food if ate_food else food)
        return new_grid, True, 'starvation'

    # 7. 返回新的游戏状态
    new_grid = state_to_grid(width, height, new_body, new_head, new_food if ate_food else food)
    return new_grid, False, None


def generate_random_food(grid: np.ndarray) -> Tuple[int, int]:
    """
    生成随机食物位置，避免与蛇身重叠

    Args:
        grid: 二维数组游戏状态，形状为 (height, width)

    Returns:
        食物坐标 (x, y)

    Raises:
        TypeError: 当grid不是numpy数组时抛出
        ValueError: 当grid维度不正确时抛出
    """
    # 验证输入参数
    if not isinstance(grid, np.ndarray):
        raise TypeError(f"grid必须是numpy数组，得到{type(grid)}")
    if grid.ndim != 2:
        raise ValueError(f"grid必须是二维数组，得到{grid.ndim}维")

    height, width = grid.shape

    # 从网格中提取蛇头和蛇身位置
    snake_body, snake_head, _ = grid_to_state(grid)

    # 计算被占用的位置
    occupied = set()
    if snake_body:
        occupied.update(snake_body)
    if snake_head:
        occupied.add(snake_head)

    available_positions = []

    for x in range(width):
        for y in range(height):
            if (x, y) not in occupied:
                available_positions.append((x, y))

    if not available_positions:
        # 游戏区域已满，返回无效位置（实际使用时需要处理）
        return (-1, -1)

    return random.choice(available_positions)


def create_initial_state(width: int = 20, height: int = 20) -> np.ndarray:
    """
    创建初始游戏状态，返回二维数组

    Args:
        width: 游戏区域宽度
        height: 游戏区域高度

    Returns:
        初始游戏状态二维数组，形状为 (height, width)

    Raises:
        ValueError: 当width或height无效时抛出
    """
    # 验证输入参数
    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"无效的width: {width}，必须是正整数")
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"无效的height: {height}，必须是正整数")

    snake_head = (width // 2, height // 2)
    snake_body = []

    # 对于1x1网格，食物必须在蛇头位置
    if width == 1 and height == 1:
        food = snake_head
    else:
        # 创建临时网格来生成食物位置
        temp_grid = state_to_grid(width, height, snake_body, snake_head, (0, 0))
        food = generate_random_food(temp_grid)

    return state_to_grid(width, height, snake_body, snake_head, food)


# 使用示例
if __name__ == "__main__":
    # 创建初始状态（二维数组）
    grid = create_initial_state(10, 10)
    print("初始网格状态:")
    print(grid)
    print(f"编码说明: {GameState.EMPTY.value}=空地, {GameState.SNAKE_BODY.value}=蛇身, {GameState.SNAKE_HEAD.value}=蛇头, {GameState.FOOD.value}=食物")
    print()

    # 执行一步游戏
    direction = 'right'  # 初始朝向
    new_grid, game_over, reason = snake_game_step(grid, direction, action='straight')
    print("新网格状态:")
    print(new_grid)
    print("游戏结束:", game_over)
    print("结束原因:", reason)
    print()

    # 演示如何从网格中提取信息
    snake_body, snake_head, food = grid_to_state(new_grid)
    print("蛇身位置:", snake_body)
    print("蛇头位置:", snake_head)
    print("食物位置:", food)
    print()

    # 演示吃食物的情况
    print("=== 演示吃食物的情况 ===")
    # 创建一个蛇头在食物位置的情况
    eat_food_grid = np.zeros((10, 10), dtype=np.int32)
    eat_food_grid[5, 6] = GameState.SNAKE_HEAD.value  # 蛇头
    eat_food_grid[5, 7] = GameState.FOOD.value        # 食物在蛇头右侧
    print("吃食物前的网格:")
    print(eat_food_grid)

    # 移动到食物位置
    result_grid, game_over, reason = snake_game_step(eat_food_grid, 'right', 'straight')
    print("吃食物后的网格:")
    print(result_grid)
    print("游戏结束:", game_over)
    print("得分增加:", reason is None)  # 如果没结束说明得分增加了
    print()

    # 演示枚举类的使用
    print("=== 枚举类演示 ===")
    print(f"空地: {GameState.EMPTY.name} = {GameState.EMPTY.value}")
    print(f"蛇身: {GameState.SNAKE_BODY.name} = {GameState.SNAKE_BODY.value}")
    print(f"蛇头: {GameState.SNAKE_HEAD.name} = {GameState.SNAKE_HEAD.value}")
    print(f"食物: {GameState.FOOD.name} = {GameState.FOOD.value}")
    print()

    # 验证网格中的值是否正确
    print("=== 网格值验证 ===")
    snake_head_found = False
    snake_body_found = False
    food_found = False

    for y in range(result_grid.shape[0]):
        for x in range(result_grid.shape[1]):
            if result_grid[y, x] == GameState.SNAKE_HEAD.value:
                snake_head_found = True
                print(f"蛇头位置: ({x}, {y})")
            elif result_grid[y, x] == GameState.SNAKE_BODY.value:
                snake_body_found = True
                print(f"蛇身位置: ({x}, {y})")
            elif result_grid[y, x] == GameState.FOOD.value:
                food_found = True
                print(f"食物位置: ({x}, {y})")

    print(f"蛇头找到: {snake_head_found}")
    print(f"蛇身找到: {snake_body_found}")
    print(f"食物找到: {food_found}")
