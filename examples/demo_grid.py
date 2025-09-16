"""
贪吃蛇二维数组功能演示
"""

import numpy as np
from snake_core import (
    create_initial_state,
    snake_game_step,
    state_to_grid,
    grid_to_state,
    GameState
)


def print_grid(grid, title=""):
    """打印网格状态"""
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
    grid = create_initial_state(width=8, height=6, return_grid=True)
    print_grid(grid, "初始游戏状态")

    # 显示网格信息
    snake_body, snake_head, food = grid_to_state(grid)
    print(f"蛇头位置: {snake_head}")
    print(f"蛇身: {snake_body}")
    print(f"食物位置: {food}")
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
        # 转换回字典状态执行游戏逻辑
        snake_body, snake_head, food = grid_to_state(grid)

        # 执行游戏步骤
        new_grid, game_over, reason = snake_game_step(
            width=width, height=height,
            steps=i, score=0,
            snake_body=snake_body,
            snake_head=snake_head,
            direction=current_direction,
            food=food,
            action=action,
            return_grid=True
        )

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
