"""
贪吃蛇游戏核心函数
纯函数实现，支持机器学习训练

数据结构说明:
- GameStateTuple.snake_body: 蛇身坐标列表，从蛇头到蛇尾的顺序，snake_body[0]即为蛇头位置
- GameStateTuple.head: 蛇头位置属性（推荐使用，等于snake_body[0]）
- GameStateTuple.snake_head: 蛇头位置属性（向后兼容，等于snake_body[0]）
- GameStateTuple.food: 食物位置，如果为None表示需要重新生成
- GameStateTuple.walls: 墙体（障碍物）坐标列表，蛇头与任一墙体坐标重合即视为撞墙

重要约定：
- snake_body[0] 即为蛇头位置
- snake_body 从蛇头到蛇尾的顺序包含所有蛇身节点（包括蛇头）
"""

import numpy as np
import random
from typing import Iterable, List, Tuple, Dict, Optional, Union, NamedTuple
from enum import Enum

# 坐标点类
class Point:
    """表示二维坐标点的类

    Attributes:
        x: x坐标
        y: y坐标
    """
    __slots__ = ('x', 'y')

    def __init__(self, x: int, y: int):
        """初始化坐标点

        Args:
            x: x坐标
            y: y坐标
        """
        self.x = x
        self.y = y



    def __add__(self, other: 'Point') -> 'Point':
        """支持与Point对象的加法运算

        Args:
            other: Point对象

        Returns:
            新的Point对象
        """
        if isinstance(other, Point):
            return Point(self.x + other.x, self.y + other.y)
        raise TypeError(f"不支持与类型 {type(other)} 的加法运算")

    def __sub__(self, other: 'Point') -> 'Point':
        """计算两个Point之间的差值

        Args:
            other: 另一个Point对象

        Returns:
            新的Point对象，表示差值
        """
        if isinstance(other, Point):
            return Point(self.x - other.x, self.y - other.y)
        raise TypeError(f"不支持与类型 {type(other)} 的减法运算")

    def __eq__(self, other: 'Point') -> bool:
        """检查两个Point是否相等"""
        if isinstance(other, Point):
            return self.x == other.x and self.y == other.y
        return False

    def __hash__(self) -> int:
        """计算哈希值，用于在集合和字典中使用"""
        return hash((self.x, self.y))

    def __repr__(self) -> str:
        """字符串表示"""
        return f"Point({self.x}, {self.y})"

    def __iter__(self):
        """支持解包操作

        支持将Point对象解包为x和y坐标的元组形式。
        用于在需要同时获取x和y坐标的场景中。

        Yields:
            int: 依次返回x坐标和y坐标
        """
        yield self.x
        yield self.y

# 游戏状态编码定义（保留用于向后兼容）
class GameState(Enum):
    """游戏网格中各个位置的状态枚举"""
    EMPTY = 0      # 空地
    SNAKE_BODY = 1 # 蛇身
    SNAKE_HEAD = 2 # 蛇头
    FOOD = 3       # 食物
    WALL = 4       # 墙（新增）

    def __str__(self) -> str:
        """返回枚举值的字符串表示

        将枚举值转换为小写字符串形式，用于显示和调试。

        Returns:
            str: 枚举值的名称小写形式（如'empty', 'snake_head'）
        """
        return self.name.lower()

    def __int__(self) -> int:
        """返回枚举值的整数表示

        将枚举值转换为对应的整数值，用于网格编码和数值计算。

        Returns:
            int: 枚举值对应的整数（0=EMPTY, 1=SNAKE_BODY, 2=SNAKE_HEAD, 3=FOOD）
        """
        return self.value

# 新的游戏状态数据结构
class GameStateTuple(NamedTuple):
    """游戏状态的命名元组表示

    重要变更 (2024迁移):
    - snake_head字段已移除，统一使用snake_body[0]管理蛇头位置
    - 新增head属性作为推荐的蛇头访问接口
    - 保留snake_head属性以确保向后兼容性

    重要约定：
    - snake_body[0] 即为蛇头位置
    - snake_body 从蛇头到蛇尾的顺序包含所有蛇身节点（包括蛇头）

    Attributes:
        snake_body: 蛇身坐标列表，从蛇头到蛇尾的顺序，snake_body[0]即为蛇头位置
        food: 食物坐标Point对象，如果为None表示需要重新生成
        walls: 墙体（障碍物）坐标序列，蛇头与其中任一元素重合即判定撞墙

    Properties:
        head: 蛇头位置（推荐使用，等于snake_body[0]）
        snake_head: 蛇头位置（向后兼容，等于snake_body[0]）
    """
    snake_body: List[Point]
    food: Optional[Point]
    walls: Tuple[Point, ...] = ()

    @property
    def snake_head(self) -> Point:
        """获取蛇头位置（向后兼容接口）

        Returns:
            蛇头坐标Point对象
        """
        return self.snake_body[0] if self.snake_body else Point(-1, -1)

    @property
    def head(self) -> Point:
        """获取蛇头位置（推荐使用）

        Returns:
            蛇头坐标Point对象
        """
        return self.snake_body[0] if self.snake_body else Point(-1, -1)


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


def get_new_head_position(head: Point, direction: str) -> Point:
    """
    根据当前蛇头位置和朝向计算新的蛇头位置

    Args:
        head: 当前蛇头坐标Point对象
        direction: 朝向 ('up', 'down', 'left', 'right')

    Returns:
        新蛇头坐标Point对象

    Raises:
        ValueError: 当direction无效时抛出
        TypeError: 当参数类型不正确时抛出
    """
    # 验证输入类型
    if not isinstance(head, Point):
        raise TypeError(f"head必须是Point对象，得到{type(head)}")
    if not isinstance(direction, str):
        raise TypeError(f"direction必须是字符串，得到{type(direction)}")

    # 验证direction的有效性
    valid_directions = ['up', 'down', 'left', 'right']
    if direction not in valid_directions:
        raise ValueError(f"无效的direction: {direction}，必须是 {valid_directions} 之一")

    if direction == 'up':
        return Point(head.x, head.y - 1)
    elif direction == 'down':
        return Point(head.x, head.y + 1)
    elif direction == 'left':
        return Point(head.x - 1, head.y)
    elif direction == 'right':
        return Point(head.x + 1, head.y)


def check_collision(head: Point, body: List[Point],
                   width: int, height: int,
                   walls: Optional[Iterable[Union[Point, Tuple[int, int]]]] = None) -> Tuple[bool, Optional[str]]:
    """
    检查蛇头是否发生碰撞

    Args:
        head: 蛇头坐标Point对象
        body: 蛇身坐标列表（Point对象）
        width: 游戏区域宽度
        height: 游戏区域高度
        walls: 额外的墙体坐标序列（Point或(x,y)元组），蛇头与其中任一坐标重合即视为撞墙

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
    if not isinstance(head, Point):
        raise TypeError(f"head必须是Point对象，得到{type(head)}")

    # 验证body参数
    if not isinstance(body, list):
        raise TypeError(f"body必须是列表，得到{type(body)}")

    # 验证body中的每个元素
    for i, segment in enumerate(body):
        if not isinstance(segment, Point):
            raise TypeError(f"body[{i}]必须是Point对象，得到{type(segment)}")

    # 将墙体转换为集合以便快速查找
    wall_set: set[Point] = set()
    if walls is not None:
        for i, wall in enumerate(walls):
            if isinstance(wall, Point):
                wall_set.add(wall)
            elif isinstance(wall, tuple) and len(wall) == 2 and all(isinstance(coord, int) for coord in wall):
                wall_set.add(Point(*wall))
            else:
                raise TypeError(f"walls[{i}]必须是Point对象或(x,y)整型元组，得到{type(wall)}")

    # 检查越界（仍保留）
    if head.x < 0 or head.x >= width or head.y < 0 or head.y >= height:
        return True, 'hit_wall'

    # 检查撞到外圈墙（新增：最外一圈为墙）
    # 可玩的有效区域为 [1, width-2] × [1, height-2]
    if head.x == 0 or head.x == width - 1 or head.y == 0 or head.y == height - 1:
        return True, 'hit_wall'

    # 检查撞到任意墙体
    if head in wall_set:
        return True, 'hit_wall'

    # 检查撞到蛇身
    if head in body:
        return True, 'hit_self'

    return False, None





def snake_game_step(
    state: GameStateTuple,
    width: int,
    height: int,
    direction: str,
    action: str,
    steps: int = 0,
    score: int = 0,
    last_food_steps: int = 0,
    max_starvation_steps: int = 200
) -> Tuple[GameStateTuple, bool, Optional[str]]:
    """
    贪吃蛇游戏的核心函数 - 纯函数，使用坐标序列表示游戏状态

    Args:
        state: 游戏状态元组，包含蛇身、蛇头、食物的坐标
        width: 游戏区域宽度
        height: 游戏区域高度
        direction: 当前朝向 ('up', 'down', 'left', 'right')
        action: 动作 ('left', 'right', 'straight')
        steps: 当前步数
        score: 当前得分
        last_food_steps: 距离上次吃到食物的步数
        max_starvation_steps: 最大允许未进食步数

    Returns:
        (new_state, game_over, reason)
        new_state: 新的游戏状态元组
        game_over: 是否结束游戏
        reason: 结束原因 ('hit_wall', 'hit_self', 'starvation', None)

    Raises:
        ValueError: 当输入参数无效时抛出
        TypeError: 当参数类型不正确时抛出
    """
    # 验证输入参数
    if not isinstance(state, GameStateTuple):
        raise TypeError(f"state必须是GameStateTuple，得到{type(state)}")

    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"无效的width: {width}，必须是正整数")
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"无效的height: {height}，必须是正整数")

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

    # 验证state内容
    snake_body = state.snake_body
    snake_head = state.head
    food = state.food

    # 验证snake_body
    if not isinstance(snake_body, list):
        raise TypeError(f"snake_body必须是列表，得到{type(snake_body)}")
    for i, body_part in enumerate(snake_body):
        if not isinstance(body_part, Point):
            raise TypeError(f"snake_body[{i}]必须是Point对象，得到{type(body_part)}")

    # 验证snake_head（通过snake_body[0]获取）
    # 重要：snake_body[0]即为蛇头位置
    if state.snake_body:
        snake_head = state.snake_body[0]  # snake_body[0]即为蛇头位置
        if not isinstance(snake_head, Point):
            raise TypeError(f"snake_body[0]必须是Point对象，得到{type(snake_head)}")
    else:
        raise ValueError("snake_body不能为空")

    # 验证food
    if food is not None:
        if not isinstance(food, Point):
            raise TypeError(f"food必须是Point对象或None，得到{type(food)}")

    # 1. 计算新朝向
    new_direction = get_new_direction(direction, action)

    # 2. 计算新蛇头位置
    new_head = get_new_head_position(snake_head, new_direction)

    # 3. 检查是否吃到食物
    # 吃食物有两个时机：1) 移动前蛇头就在食物位置 2) 移动后蛇头到达食物位置
    ate_food = (snake_head == food) or (new_head == food)

    # 4. 检查碰撞（注意：吃食物优先于碰撞检查）
    # 若本步未吃到食物，尾巴会移动一格，因此不应把当前尾巴位置计入自撞检测
    body_for_collision = snake_body if ate_food else snake_body[:-1]
    collision, collision_reason = check_collision(new_head, body_for_collision, width, height, state.walls)
    if collision:
        # 返回当前状态，游戏结束
        return state, True, collision_reason

    # 5. 更新蛇身
    new_body = snake_body.copy()
    if ate_food:
        # 吃到食物，蛇身增长，新食物位置需要外部生成
        new_body.insert(0, new_head)
        new_last_food_steps = 0
        # 食物已被吃掉，使用None表示需要重新生成
        new_food = None
    else:
        # 没吃到食物，蛇正常移动
        new_body.insert(0, new_head)
        new_body.pop()  # 移除尾部
        new_last_food_steps = last_food_steps + 1
        new_food = food  # 保持原有食物

    # 6. 检查长时间未进食
    if new_last_food_steps >= max_starvation_steps:
        # 创建新的游戏状态
        new_state = GameStateTuple(snake_body=new_body, food=new_food, walls=state.walls)
        return new_state, True, 'starvation'

    # 7. 返回新的游戏状态
    new_state = GameStateTuple(snake_body=new_body, food=new_food, walls=state.walls)
    return new_state, False, None


def generate_random_food(state: GameStateTuple, width: int, height: int) -> Point:
    """
    生成随机食物位置，避免与蛇身重叠

    Args:
        state: 游戏状态元组，包含蛇身、蛇头、食物的坐标
        width: 游戏区域宽度
        height: 游戏区域高度

    Returns:
        食物坐标Point对象

    Raises:
        TypeError: 当state不是GameStateTuple时抛出
        ValueError: 当width或height无效时抛出
    """
    # 验证输入参数
    if not isinstance(state, GameStateTuple):
        raise TypeError(f"state必须是GameStateTuple，得到{type(state)}")

    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"无效的width: {width}，必须是正整数")
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"无效的height: {height}，必须是正整数")

    # 计算被占用的位置
    occupied = set()
    # 添加蛇身（包含蛇头）
    if state.snake_body:
        occupied.update(state.snake_body)
    # 添加墙壁
    if state.walls:
        occupied.update(state.walls)

    available_positions = []

    # 仅在可玩区域生成食物：避开外圈墙
    # 当 width 或 height <= 2 时，无可玩区域
    if width <= 2 or height <= 2:
        return Point(-1, -1)

    for x in range(1, width - 1):
        for y in range(1, height - 1):
            point = Point(x, y)
            if point not in occupied:
                available_positions.append(point)

    if not available_positions:
        # 游戏区域已满，返回无效位置（实际使用时需要处理）
        return Point(-1, -1)

    return random.choice(available_positions)


def create_initial_state(width: int = 20, height: int = 20,
                        walls: Optional[Iterable[Union[Point, Tuple[int, int]]]] = None) -> GameStateTuple:
    """
    创建初始游戏状态，返回游戏状态元组

    Args:
        width: 游戏区域宽度
        height: 游戏区域高度
        walls: 墙体（障碍物）坐标序列，支持Point或(x,y)整数元组

    Returns:
        初始游戏状态元组，包含蛇身、蛇头、食物的坐标

    Raises:
        ValueError: 当width或height无效时抛出
    """
    # 验证输入参数
    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"无效的width: {width}，必须是正整数")
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"无效的height: {height}，必须是正整数")

    snake_head = Point(width // 2, height // 2)
    snake_body = [snake_head]  # 蛇身包含蛇头作为第一个元素，snake_body[0]即为蛇头位置

    # 默认创建外圈墙壁
    wall_list = []

    # 对于大于1x1的网格，创建外圈墙壁
    if width > 1 and height > 1:
        # 顶部墙壁
        for x in range(width):
            wall_list.append(Point(x, 0))
        # 底部墙壁
        for x in range(width):
            wall_list.append(Point(x, height - 1))
        # 左侧墙壁（排除角，已经在顶部/底部包含）
        for y in range(1, height - 1):
            wall_list.append(Point(0, y))
        # 右侧墙壁（排除角，已经在顶部/底部包含）
        for y in range(1, height - 1):
            wall_list.append(Point(width - 1, y))

    # 添加用户指定的额外墙壁
    if walls is not None:
        for i, wall in enumerate(walls):
            if isinstance(wall, Point):
                wall_list.append(wall)
            elif isinstance(wall, tuple) and len(wall) == 2 and all(isinstance(coord, int) for coord in wall):
                wall_list.append(Point(*wall))
            else:
                raise TypeError(f"walls[{i}]必须是Point对象或(x,y)整型元组，得到{type(wall)}")

    wall_points = tuple(wall_list)

    # 对于1x1网格，食物必须在蛇头位置
    if width == 1 and height == 1:
        food = snake_head
    else:
        # 创建临时状态来生成食物位置
        temp_state = GameStateTuple(snake_body=snake_body, food=Point(0, 0), walls=wall_points)
        food = generate_random_food(temp_state, width, height)

    return GameStateTuple(snake_body=snake_body, food=food, walls=wall_points)


# 使用示例
if __name__ == "__main__":
    # 创建初始状态（游戏状态元组）
    state = create_initial_state(10, 10)
    print("初始游戏状态:")
    print(f"蛇身: {state.snake_body}")
    print(f"蛇头: {state.head}")
    print(f"食物: {state.food}")
    print()

    # 执行一步游戏
    direction = 'right'  # 初始朝向
    new_state, game_over, reason = snake_game_step(state, 10, 10, direction, action='straight')
    print("新游戏状态:")
    print(f"蛇身: {new_state.snake_body}")
    print(f"蛇头: {new_state.snake_head}")
    print(f"食物: {new_state.food}")
    print("游戏结束:", game_over)
    print("结束原因:", reason)
    print()

    # 演示吃食物的情况
    print("=== 演示吃食物的情况 ===")
    # 创建一个蛇头在食物位置的情况
    eat_food_state = GameStateTuple(
        snake_body=[Point(5, 6)],  # 蛇身，第一个元素是蛇头
        food=Point(6, 6)            # 食物在蛇头右侧
    )
    print("吃食物前的状态:")
    print(f"蛇身: {eat_food_state.snake_body}")
    print(f"蛇头: {eat_food_state.snake_head}")
    print(f"食物: {eat_food_state.food}")

    # 移动到食物位置
    result_state, game_over, reason = snake_game_step(eat_food_state, 10, 10, 'right', 'straight')
    print("吃食物后的状态:")
    print(f"蛇身: {result_state.snake_body}")
    print(f"蛇头: {result_state.snake_head}")
    print(f"食物: {result_state.food}")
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

    # 演示生成随机食物
    print("=== 随机食物生成演示 ===")
    test_state = GameStateTuple(
        snake_body=[Point(5, 6), Point(5, 5), Point(4, 5)],  # 从蛇头到蛇尾，snake_body[0]即为蛇头位置
        food=None
    )
    new_food = generate_random_food(test_state, 10, 10)
    print(f"蛇占据位置: {[(p.x, p.y) for p in test_state.snake_body]}")
    print(f"生成的食物位置: {new_food}")
    print()

    # 演示GameStateTuple的使用
    print("=== GameStateTuple演示 ===")
    print(f"GameStateTuple字段: {GameStateTuple._fields}")
    sample_state = GameStateTuple(
        snake_body=[Point(1, 4), Point(1, 2), Point(1, 3)],  # 从蛇头到蛇尾，snake_body[0]即为蛇头位置
        food=Point(5, 5)
    )
    print(f"示例状态: {sample_state}")
    print(f"蛇身长度: {len(sample_state.snake_body)}")
    print(f"蛇头位置: {sample_state.snake_head}")
    print(f"食物位置: {sample_state.food}")

    # 演示Point类的功能
    print("\n=== Point类演示 ===")
    p1 = Point(3, 4)
    p2 = Point(1, 2)
    print(f"Point对象: {p1}")
    print(f"转换为元组: {(p1.x, p1.y)}")
    print(f"加法运算: {p1} + {p2} = {p1 + p2}")
    print(f"减法运算: {p1} - {p2} = {p1 - p2}")
    print(f"相等比较: {p1} == (3, 4) -> {p1 == (3, 4)}")
    print(f"哈希支持: 可以放入集合")


def state_to_grid(width: int, height: int, snake_body: List[Union[Point, Tuple[int, int]]],
                   snake_head: Union[Point, Tuple[int, int]], food: Union[Point, Tuple[int, int], None],
                   walls: Optional[Iterable[Union[Point, Tuple[int, int]]]] = None) -> np.ndarray:
    """
    将游戏状态转换为4通道张量表示

    English: Encode the board into a 4-channel grid.
    中文：将棋盘编码为4通道网格。

    Args:
        width: 游戏区域宽度
        height: 游戏区域高度
        snake_body: 蛇身坐标列表，可以是Point对象或(x,y)元组；snake_body[0]为蛇头。
        snake_head: 蛇头坐标，可以是Point对象或(x,y)元组
        food: 食物坐标，可以是Point对象或(x,y)元组，或None

    Returns:
        4通道numpy数组，形状为(4, height, width)，每个通道表示不同实体类型:
        - 通道0: 空地 (值为1表示空地，0表示非空地)
        - 通道1: 蛇身（不含蛇头），使用 [0,1] 内的有序编码：
          越靠近蛇头的身体段值越接近1，越靠近尾巴的值越接近0。
        - 通道2: 蛇头 (值为1表示蛇头，0表示非蛇头)
        - 通道3: 食物 (值为1表示食物，0表示非食物)

        注意：
        - 墙体不会单独占用通道，而是通过空地通道为0来体现。
        - 返回dtype为float32，范围在[0,1]，便于后续乘以255再转为uint8。

    Raises:
        ValueError: 当width或height无效时抛出
        TypeError: 当参数类型不正确时抛出
    """
    # 验证输入参数
    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"无效的width: {width}，必须是正整数")
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"无效的height: {height}，必须是正整数")

    # 创建4个通道的网格，初始化为0
    # 使用float32以支持 [0,1] 内的有序编码；后续会乘以255并转换为uint8。
    grid = np.zeros((4, height, width), dtype=np.float32)

    # 只有当没有显式传入墙壁时，才自动绘制外圈墙（保持向后兼容性）
    # 1x1网格除外，因为没有边界墙的概念
    walls_coords = set()
    # 归一化墙体为列表，避免多次遍历耗尽迭代器
    walls_list = list(walls) if walls is not None else []
    if (not walls_list) and height > 1 and width > 1:
        # 顶部与底部
        for x in range(width):
            walls_coords.add((x, 0))
            walls_coords.add((x, height - 1))
        # 左右
        for y in range(height):
            walls_coords.add((0, y))
            walls_coords.add((width - 1, y))

    # 辅助函数：将Point或tuple转换为坐标元组（保持向后兼容）
    def to_coords(pos):
        """将位置对象转换为坐标元组格式"""
        if isinstance(pos, Point):
            return (pos.x, pos.y)
        elif isinstance(pos, tuple) and len(pos) == 2:
            return pos
        else:
            raise TypeError(f"位置必须是Point对象或(x,y)元组，得到{type(pos)}")

    # --------- 有序蛇身编码（通道1）---------
    # 思路：按照 snake_body 从头到尾的顺序，对除蛇头外的每一节身体
    # 赋予单调递减的 [0,1] 浮点值：
    #   val_j = 1 - (j + 1) / (L + 1),  j=0..K-1,  L=len(snake_body), K=L-1
    # 在10x10棋盘上 L<=64，步长约为 1/(L+1) >= 1/65，远大于 1/255，
    # 乘以255并量化到uint8后仍能保持严格有序，避免精度丢失。
    body_coords: List[Tuple[int, int]] = []
    if snake_body:
        for bp in snake_body:
            body_coords.append(to_coords(bp))

    L = len(body_coords)
    if L > 1:
        # K = L-1 个“非头部”的身体段，从紧邻头的一节开始递减
        for idx, (x, y) in enumerate(body_coords[1:], start=1):
            # idx=1 对应紧邻头的蛇身，j=0
            j = idx - 1
            # 0 < val < 1，越靠近头越大，靠近尾巴越小
            val = 1.0 - float(j + 1) / float(L + 1)
            # 仅在可玩区域内绘制身体，避免覆盖外圈墙
            if 0 < x < width - 1 and 0 < y < height - 1:
                grid[1, y, x] = val

    # --------- 蛇头（通道2）---------
    if snake_head is not None:
        x, y = to_coords(snake_head)
        # 蛇头只允许在可玩区域，或1x1网格
        if (0 < x < width - 1 and 0 < y < height - 1) or (width == 1 and height == 1):
            # 确保蛇头位置在身体通道中为0，仅在头通道中为1
            grid[1, y, x] = 0.0
            grid[2, y, x] = 1.0

    # --------- 食物（通道3）---------
    if food is not None:
        x, y = to_coords(food)
        # 食物在可玩区域或1x1网格
        if (0 < x < width - 1 and 0 < y < height - 1) or (width == 1 and height == 1):
            # 在1x1网格中，食物优先于蛇头
            if (width == 1 and height == 1) or not (
                snake_head is not None and (x, y) == to_coords(snake_head)
            ):
                grid[3, y, x] = 1.0  # 食物通道

    # --------- 墙体：通过空地通道为0体现 ---------
    if walls_list:
        for wall in walls_list:
            x, y = to_coords(wall)
            if 0 <= x < width and 0 <= y < height:
                walls_coords.add((x, y))

    # 设置空地通道：所有非墙体且未被其他实体占据的位置
    for y in range(height):
        for x in range(width):
            if (x, y) not in walls_coords:
                # 检查是否被其他实体占据（身体/头/食物任一非零即视为占用）
                occupied = bool(grid[1, y, x]) or bool(grid[2, y, x]) or bool(grid[3, y, x])
                if not occupied:
                    grid[0, y, x] = 1.0  # 空地通道

    return grid


def grid_to_state(grid: np.ndarray) -> Tuple[List[Point], Point, Optional[Point]]:
    """
    将二维标签网格转换为游戏状态

    Args:
        grid: 二维numpy数组，形状为(height, width)，使用GameState枚举值编码

    Returns:
        (snake_body, snake_head, food) 元组，其中：
        - snake_body: 蛇身坐标列表 [Point, ...]，从蛇头到蛇尾的顺序，snake_body[0]即为蛇头位置
        - snake_head: 蛇头坐标 Point对象
        - food: 食物坐标 Point对象，或None

    Raises:
        TypeError: 当grid不是numpy数组时抛出
        ValueError: 当grid形状无效时抛出
    """
    # 验证输入参数
    if not isinstance(grid, np.ndarray):
        raise TypeError(f"grid必须是numpy数组，得到{type(grid)}")

    if grid.ndim != 2:
        raise ValueError(f"grid必须是二维数组，得到{grid.ndim}维")

    height, width = grid.shape

    snake_body: List[Point] = []
    snake_head: Optional[Point] = None
    food: Optional[Point] = None

    # 遍历网格查找各个元素
    for y in range(height):
        for x in range(width):
            value = grid[y, x]
            pos_point = Point(x, y)

            if value == GameState.SNAKE_HEAD.value:
                snake_head = pos_point
            elif value == GameState.SNAKE_BODY.value:
                snake_body.append(pos_point)
            elif value == GameState.FOOD.value:
                food = pos_point

    # 如果没有找到蛇头，但在蛇身列表中有元素，将第一个蛇身作为蛇头
    if snake_head is None and snake_body:
        snake_head = snake_body[0]
        snake_body = snake_body[1:]
    # 特殊情况：1x1网格中，如果没有找到蛇头但找到了食物，那么食物位置就是蛇头位置
    elif snake_head is None and food is not None and height == 1 and width == 1:
        snake_head = food

    # 按照GameStateTuple的设计，snake_body应该包含蛇头作为第一个元素
    # 重要：snake_body[0]即为蛇头位置，从蛇头到蛇尾的顺序包含所有蛇身节点
    if snake_head is not None:
        # 如果snake_body不包含snake_head，将其插入到开头
        if snake_head not in snake_body:
            snake_body.insert(0, snake_head)

    # 处理食物重叠：如果蛇头位置覆盖了食物位置，在1x1网格中仍返回食物，否则返回None
    if snake_head is not None and food is not None and snake_head == food and not (height == 1 and width == 1):
        food = None

    return snake_body, snake_head, food
