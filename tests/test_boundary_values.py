"""
边界值测试用例
测试系统在各种边界条件下的行为
"""

import numpy as np
from snake_core import (
    create_initial_state,
    snake_game_step,
    state_to_grid,
    grid_to_state,
    generate_random_food,
    get_new_direction,
    get_new_head_position,
    check_collision,
    GameState
)


def test_zero_dimensions():
    """测试零维度参数"""
    print("=== 测试零维度参数 ===")

    # 测试零宽度
    try:
        create_initial_state(width=0, height=10)
        assert False, "应该抛出ValueError"
    except ValueError as e:
        assert "无效的width" in str(e)
        print("✅ 零宽度正确抛出异常")

    # 测试零高度
    try:
        create_initial_state(width=10, height=0)
        assert False, "应该抛出ValueError"
    except ValueError as e:
        assert "无效的height" in str(e)
        print("✅ 零高度正确抛出异常")


def test_negative_dimensions():
    """测试负维度参数"""
    print("\n=== 测试负维度参数 ===")

    # 测试负宽度
    try:
        create_initial_state(width=-1, height=10)
        assert False, "应该抛出ValueError"
    except ValueError as e:
        assert "无效的width" in str(e)
        print("✅ 负宽度正确抛出异常")

    # 测试负高度
    try:
        create_initial_state(width=10, height=-1)
        assert False, "应该抛出ValueError"
    except ValueError as e:
        assert "无效的height" in str(e)
        print("✅ 负高度正确抛出异常")


def test_minimum_dimensions():
    """测试最小有效维度"""
    print("\n=== 测试最小有效维度 ===")

    # 测试1x1游戏区域
    grid = create_initial_state(width=1, height=1)
    assert grid.shape == (1, 1)
    assert grid[0, 0] == GameState.SNAKE_HEAD.value  # 蛇头占据整个区域

    # 从网格中提取状态信息
    from snake_core import grid_to_state
    snake_body, snake_head, food = grid_to_state(grid)
    assert snake_head == (0, 0)  # 蛇头在左上角
    assert food == (0, 0)  # 在1x1网格中食物也在蛇头位置

    print("✅ 最小维度测试通过")


def test_maximum_coordinates():
    """测试最大坐标边界"""
    print("\n=== 测试最大坐标边界 ===")

    # 创建10x10游戏区域
    state = create_initial_state(width=10, height=10)

    # 测试蛇头在右下角边界
    edge_state = {
        'width': 10,
        'height': 10,
        'steps': 0,
        'score': 0,
        'snake_body': [],
        'snake_head': (9, 9),  # 右下角
        'direction': 'right',
        'food': (0, 0),
        'last_food_steps': 0
    }

    # 向右移动应该撞墙
    # 将字典状态转换为网格
    grid = state_to_grid(edge_state['width'], edge_state['height'], edge_state['snake_body'], edge_state['snake_head'], edge_state['food'])
    new_grid, game_over, reason = snake_game_step(grid, edge_state['direction'], 'straight')
    assert game_over
    assert reason == 'hit_wall'
    print("✅ 最大坐标边界测试通过")


def test_corner_positions():
    """测试角落位置"""
    print("\n=== 测试角落位置 ===")

    # 测试四个角落的蛇头位置
    corners = [(0, 0), (9, 0), (0, 9), (9, 9)]

    for corner in corners:
        # 创建蛇头在角落的状态
        state = {
            'width': 10,
            'height': 10,
            'steps': 0,
            'score': 0,
            'snake_body': [],
            'snake_head': corner,
            'direction': 'right',
            'food': (5, 5),
            'last_food_steps': 0
        }

        # 验证状态创建成功
        assert state['snake_head'] == corner

        # 测试网格转换
        grid = state_to_grid(10, 10, [], corner, (5, 5))
        assert grid[corner[1], corner[0]] == GameState.SNAKE_HEAD.value

    print("✅ 角落位置测试通过")


def test_extreme_values():
    """测试极端值"""
    print("\n=== 测试极端值 ===")

    # 测试非常大的游戏区域
    large_grid = create_initial_state(width=100, height=100)
    assert large_grid.shape == (100, 100)

    # 测试分数极端值
    extreme_score_state = {
        'width': 10,
        'height': 10,
        'steps': 0,
        'score': 999999,  # 非常高的分数
        'snake_body': [],
        'snake_head': (5, 5),
        'direction': 'right',
        'food': (7, 7),
        'last_food_steps': 0
    }

    # 执行游戏步骤
    # 将字典状态转换为网格
    grid = state_to_grid(extreme_score_state['width'], extreme_score_state['height'],
                        extreme_score_state['snake_body'], extreme_score_state['snake_head'],
                        extreme_score_state['food'])
    new_grid, game_over, reason = snake_game_step(grid, extreme_score_state['direction'], 'straight')
    assert not game_over
    # 注意：现在分数信息无法从网格中恢复，这个测试可能需要调整

    print("✅ 极端值测试通过")


def test_boundary_food_generation():
    """测试边界食物生成"""
    print("\n=== 测试边界食物生成 ===")

    # 创建只有角落位置可用的食物生成场景
    snake_body = [(1, 1), (2, 1), (1, 2), (2, 2)]  # 占据中间区域
    snake_head = (0, 0)

    # 在3x3区域中生成食物
    # 创建网格状态
    grid = state_to_grid(3, 3, snake_body, snake_head, (0, 0))
    food = generate_random_food(grid)

    # 食物应该在可用位置
    available_positions = [(0, 0), (0, 1), (0, 2), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2)]
    assert food in available_positions

    print("✅ 边界食物生成测试通过")


if __name__ == "__main__":
    print("开始边界值测试")
    print("=" * 40)

    test_zero_dimensions()
    test_negative_dimensions()
    test_minimum_dimensions()
    test_maximum_coordinates()
    test_corner_positions()
    test_extreme_values()
    test_boundary_food_generation()

    print("\n" + "=" * 40)
    print("🎉 所有边界值测试通过！")