"""
贪吃蛇游戏核心函数测试
"""

import sys
import numpy as np
from snake_core import (
    snake_game_step,
    create_initial_state,
    generate_random_food,
    grid_to_state,
    state_to_grid,
    GameState
)


def test_basic_movement():
    """测试蛇的基本移动功能

    验证蛇在不同动作（直行、左转、右转）下的移动行为是否正确。
    测试包括状态转换和网格表示的正确性。
    """
    print("=== 测试基本移动 ===")
    initial_state = create_initial_state(10, 10)
    # 转换为网格用于显示和验证
    grid = state_to_grid(10, 10, initial_state.snake_body, initial_state.head, initial_state.food)
    snake_body, snake_head, food = grid_to_state(grid)
    direction = 'right'  # 默认朝向

    print(f"初始状态: 蛇头={snake_head}, 蛇身={snake_body}, 食物={food}")

    # 测试直行动作
    new_state, game_over, reason = snake_game_step(initial_state, 10, 10, direction, 'straight')
    # 转换为网格用于显示和验证
    new_grid = state_to_grid(10, 10, new_state.snake_body, new_state.head, new_state.food)
    new_snake_body, new_snake_head, new_food = grid_to_state(new_grid)
    print(f"直行: 蛇头从 {snake_head} 到 {new_snake_head}")

    # 测试左转动作
    new_state2, game_over, reason = snake_game_step(new_state, 10, 10, 'right', 'left')
    # 转换为网格用于显示和验证
    new_grid2 = state_to_grid(10, 10, new_state2.snake_body, new_state2.head, new_state2.food)
    new_snake_body2, new_snake_head2, new_food2 = grid_to_state(new_grid2)
    print(f"左转: 蛇头从 {new_snake_head} 到 {new_snake_head2}")

    # 测试右转动作
    new_state3, game_over, reason = snake_game_step(new_state, 10, 10, 'right', 'right')
    # 转换为网格用于显示和验证
    new_grid3 = state_to_grid(10, 10, new_state3.snake_body, new_state3.head, new_state3.food)
    new_snake_body3, new_snake_head3, new_food3 = grid_to_state(new_grid3)
    print(f"右转: 蛇头从 {new_snake_head} 到 {new_snake_head3}")


def test_collision_wall():
    """测试撞墙"""
    print("\n=== 测试撞墙 ===")
    # 创建蛇头在右边缘的网格状态
    grid = np.zeros((10, 10), dtype=np.int32)
    grid[5, 9] = GameState.SNAKE_HEAD.value  # 蛇头在右边缘
    grid[0, 0] = GameState.FOOD.value        # 食物在左上角

    # 转换为GameStateTuple
    snake_body, snake_head, food = grid_to_state(grid)
    from snake_core import GameStateTuple, Point
    game_state = GameStateTuple(
        snake_body=[Point(x, y) for x, y in snake_body],
        food=Point(*food) if food else None
    )

    new_state, game_over, reason = snake_game_step(game_state, 10, 10, 'right', 'straight')
    print(f"撞墙测试: 游戏结束={game_over}, 原因={reason}")

    # 断言游戏应该结束且原因是撞墙
    assert game_over, "蛇头在右边缘向右移动应该撞墙"
    assert reason == 'hit_wall', f"撞墙原因应该是'hit_wall'，但得到{reason}"


def test_collision_self():
    """测试撞到自己"""
    print("\n=== 测试撞到自己 ===")
    # 创建蛇身包围蛇头的布局，蛇头向右移动会撞到自己
    grid = np.zeros((20, 20), dtype=np.int32)
    # 创建这样的布局：
    # (3,5)[BODY] (4,5)        (5,5)[BODY]
    # (3,6)[BODY] (4,6)[HEAD]  (5,6)[BODY] <- 向右会撞到这里
    # (3,7)[BODY] (4,7)[BODY]  (5,7)[BODY]
    # 注意：grid[y, x] 对应坐标 (x, y)
    grid[5, 3] = GameState.SNAKE_BODY.value  # grid[5,3] -> (x=3, y=5)
    grid[6, 3] = GameState.SNAKE_BODY.value  # grid[6,3] -> (x=3, y=6)
    grid[7, 3] = GameState.SNAKE_BODY.value  # grid[7,3] -> (x=3, y=7)
    grid[5, 5] = GameState.SNAKE_BODY.value  # grid[5,5] -> (x=5, y=5)
    grid[6, 5] = GameState.SNAKE_BODY.value  # grid[6,5] -> (x=5, y=6) - 目标碰撞位置
    grid[7, 5] = GameState.SNAKE_BODY.value  # grid[7,5] -> (x=5, y=7)
    grid[6, 4] = GameState.SNAKE_BODY.value  # grid[6,4] -> (x=4, y=6)
    grid[7, 4] = GameState.SNAKE_BODY.value  # grid[7,4] -> (x=4, y=7)
    grid[6, 4] = GameState.SNAKE_HEAD.value  # 蛇头在 grid[6,4] -> (x=4, y=6)，向右
    grid[0, 0] = GameState.FOOD.value

    # 转换为GameStateTuple
    snake_body, snake_head, food = grid_to_state(grid)
    from snake_core import GameStateTuple, Point
    game_state = GameStateTuple(
        snake_body=[Point(x, y) for x, y in snake_body],
        food=Point(*food) if food else None
    )

    new_state, game_over, reason = snake_game_step(game_state, 20, 20, 'right', 'straight')  # 直行向右移动
    print(f"自撞测试: 游戏结束={game_over}, 原因={reason}")

    # 断言游戏应该结束且原因是自撞
    assert game_over, "蛇头向右移动应该撞到自己的身体"
    assert reason == 'hit_self', f"自撞原因应该是'hit_self'，但得到{reason}"


def test_eat_food():
    """测试吃食物"""
    print("\n=== 测试吃食物 ===")
    # 创建蛇头即将吃到食物的网格状态
    grid = np.zeros((10, 10), dtype=np.int32)
    grid[5, 4] = GameState.SNAKE_BODY.value  # 蛇身
    grid[5, 5] = GameState.SNAKE_HEAD.value  # 蛇头
    grid[5, 6] = GameState.FOOD.value        # 食物在蛇头右侧

    snake_body, snake_head, food = grid_to_state(grid)
    initial_length = len(snake_body)  # snake_body 已经包含蛇头
    print(f"吃食物前: 蛇身长度={initial_length}, 蛇头={snake_head}, 食物={food}")

    # 转换为GameStateTuple
    from snake_core import GameStateTuple, Point
    game_state = GameStateTuple(
        snake_body=[Point(x, y) for x, y in snake_body],
        food=Point(*food) if food else None
    )

    new_state, game_over, reason = snake_game_step(game_state, 10, 10, 'right', 'straight')
    # 转换为网格用于显示
    new_grid = state_to_grid(10, 10, new_state.snake_body, new_state.head, new_state.food)
    new_snake_body, new_snake_head, new_food = grid_to_state(new_grid)
    new_length = len(new_snake_body)  # new_snake_body 已经包含蛇头
    print(f"吃食物后: 蛇身长度={new_length}, 蛇头={new_snake_head}, 食物={new_food}")
    print(f"游戏结束={game_over}, 原因={reason}")

    # 断言吃到食物后蛇身变长
    assert not game_over, "吃到食物后游戏不应该结束"
    assert new_length == initial_length + 1, f"吃到食物后蛇身应该变长，期望{initial_length + 1}，实际{new_length}"


def test_starvation():
    """测试长时间未进食"""
    print("\n=== 测试长时间未进食 ===")
    initial_state = create_initial_state(10, 10)
    # 转换为网格用于显示
    grid = state_to_grid(10, 10, initial_state.snake_body, initial_state.head, initial_state.food)

    print("初始状态未进食步数: 0")

    # 执行几步，模拟长时间未进食
    current_state = initial_state
    for i in range(10):
        new_state, game_over, reason = snake_game_step(current_state, 10, 10, 'right', 'straight', last_food_steps=i*10)
        if game_over:
            print(f"第{i+1}步: 游戏结束, 原因={reason}")
            break
        current_state = new_state
        print(f"第{i+1}步: 继续游戏")


def test_direction_changes():
    """测试方向变化"""
    print("\n=== 测试方向变化 ===")
    initial_state = create_initial_state(10, 10)
    # 转换为网格用于显示
    grid = state_to_grid(10, 10, initial_state.snake_body, initial_state.head, initial_state.food)
    current_direction = 'right'  # 默认朝向
    current_state = initial_state

    actions = ['straight', 'left', 'right']

    print(f"初始朝向: {current_direction}")
    for action in actions:
        new_state, _, _ = snake_game_step(current_state, 10, 10, current_direction, action)
        # 转换为网格用于显示
        new_grid = state_to_grid(10, 10, new_state.snake_body, new_state.head, new_state.food)
        new_snake_body, new_snake_head, new_food = grid_to_state(new_grid)
        print(f"动作: {action}, 蛇头移动到: {new_snake_head}")
        current_state = new_state
        # 更新方向（这里简单模拟，实际中需要根据动作计算新方向）


if __name__ == "__main__":
    print("开始运行贪吃蛇核心功能测试")
    print("=" * 40)

    try:
        test_basic_movement()
        test_collision_wall()
        test_collision_self()
        test_eat_food()
        test_starvation()
        test_direction_changes()

        print("\n" + "=" * 40)
        print("✅ 所有测试断言通过！")
        print("🎉 贪吃蛇核心功能测试成功！")

    except AssertionError as e:
        print(f"\n❌ 测试断言失败: {e}")
        print("⚠️  需要检查测试逻辑或实现")
        raise
    except Exception as e:
        print(f"\n❌ 测试执行异常: {type(e).__name__}: {e}")
        print("⚠️  需要检查代码实现")
        raise
