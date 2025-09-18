"""
贪吃蛇二维数组功能演示
"""

import numpy as np
from snake_core import (
    create_initial_state,
    snake_game_step,
    state_to_grid,
    grid_to_state,
    GameState,
    GameStateTuple
)


def print_grid(grid, title=""):
    """打印游戏网格的可视化状态

    将数值网格转换为易读的字符表示：
    - 空地: 空格
    - 蛇身: ░░
    - 蛇头: ██
    - 食物: 🍎

    Args:
        grid: 二维numpy数组，表示游戏网格状态
        title: 可选的标题，用于标识当前状态
    """
    if title:
        print(f"\n{title}")
    print("-" * (grid.shape[1] * 2 + 1))
    for row in grid:
        print("|", end="")
        for cell in row:
            if cell == GameState.EMPTY.value:
                print("  ", end="")
            elif cell == GameState.SNAKE_BODY.value:
                print("░░", end="")
            elif cell == GameState.SNAKE_HEAD.value:
                print("██", end="")
            elif cell == GameState.FOOD.value:
                print("🍎", end="")
        print("|")
    print("-" * (grid.shape[1] * 2 + 1))


def demo_basic_grid():
    """演示基本的二维数组功能"""
    print("=== 二维数组功能演示 ===")

    # 创建初始网格状态
    state = create_initial_state(width=8, height=6)

    # 将状态转换为网格用于显示
    grid = state_to_grid(8, 6, state.snake_body, state.head, state.food)
    print_grid(grid, "初始游戏状态")

    # 显示状态信息
    print(f"蛇头位置: {state.head}")
    print(f"蛇身: {state.snake_body}")
    print(f"食物位置: {state.food}")
    print(f"网格形状: {grid.shape}")


def demo_gameplay():
    """演示游戏过程"""
    print("\n=== 游戏过程演示 ===")

    # 创建一个简单的游戏场景
    width, height = 10, 8

    # 手动创建初始状态
    grid = np.zeros((height, width), dtype=np.int32)
    grid[4, 3] = GameState.SNAKE_BODY.value  # 蛇身
    grid[4, 4] = GameState.SNAKE_HEAD.value  # 蛇头
    grid[2, 7] = GameState.FOOD.value        # 食物

    print_grid(grid, "自定义初始状态")

    # 执行几次移动
    actions = ['straight', 'right', 'straight', 'left']
    current_direction = 'right'

    for i, action in enumerate(actions):
        # 将网格转换为游戏状态
        snake_body, snake_head, food = grid_to_state(grid)
        from snake_core import GameStateTuple, Point
        game_state = GameStateTuple(
            snake_body=[Point(x, y) for x, y in snake_body],
            food=Point(*food) if food else None
        )

        # 执行游戏步骤
        new_state, game_over, reason = snake_game_step(
            game_state,
            width,
            height,
            current_direction,
            action,
            steps=i,
            score=0
        )

        # 将新状态转换为网格
        new_grid = state_to_grid(width, height, new_state.snake_body, new_state.head, new_state.food)

        # 更新方向
        from snake_core import get_new_direction
        current_direction = get_new_direction(current_direction, action)

        print_grid(new_grid, f"第{i+1}步 - 动作:{action}")

        if game_over:
            print(f"游戏结束！原因: {reason}")
            break

        grid = new_grid


def demo_encoding():
    """演示编码规则"""
    print("\n=== 编码规则说明 ===")

    grid = np.zeros((4, 6), dtype=np.int32)
    grid[1, 1] = GameState.SNAKE_BODY.value
    grid[1, 2] = GameState.SNAKE_HEAD.value
    grid[2, 4] = GameState.FOOD.value

    print("编码规则:")
    print(f"  {GameState.EMPTY.value}: 空地")
    print(f"  {GameState.SNAKE_BODY.value}: 蛇身")
    print(f"  {GameState.SNAKE_HEAD.value}: 蛇头")
    print(f"  {GameState.FOOD.value}: 食物")

    print_grid(grid, "编码示例")


if __name__ == "__main__":
    demo_basic_grid()
    demo_encoding()
    demo_gameplay()

    print("\n🎉 二维数组功能演示完成！")
    print("\n使用提示:")
    print("- 二维数组格式非常适合神经网络输入")
    print("- 网格是定长的，形状为 (height, width)")
    print("- 编码规则简单明了，便于理解")
    print("- 支持双向转换：字典 ↔ 网格")
