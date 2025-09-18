"""
性能基准测试用例
测试系统性能、执行时间和资源使用
"""

import time
import numpy as np
from snake_core import GameState, Point, grid_to_state

# 条件导入 psutil
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    print("⚠️  psutil 未安装，将跳过内存使用测试")
from snake_core import (
    create_initial_state,
    snake_game_step,
    state_to_grid,
    grid_to_state,
    generate_random_food,
    get_new_direction,
    get_new_head_position,
    check_collision
)


def test_game_step_performance():
    """测试游戏步骤执行性能"""
    print("=== 测试游戏步骤执行性能 ===")

    # 创建测试状态
    state = create_initial_state(20, 20)

    # 执行1000次游戏步骤
    iterations = 1000
    start_time = time.time()

    for _ in range(iterations):
        new_state, game_over, reason = snake_game_step(state, 20, 20, 'right', 'straight')
        if game_over:
            break
        state = new_state

    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / iterations

    print(".4f")
    print(".6f")

    # 性能断言：平均每次游戏步骤应该小于0.001秒
    assert avg_time < 0.001, ".6f"

    print("✅ 游戏步骤性能测试通过")


def test_grid_conversion_performance():
    """测试网格转换性能"""
    print("\n=== 测试网格转换性能 ===")

    # 创建测试状态
    snake_head = (10, 5)
    snake_body = [snake_head] + [(i, 5) for i in range(10)]  # 蛇头 + 10节蛇身
    food = (15, 15)

    # 执行1000次转换
    iterations = 1000
    start_time = time.time()

    for _ in range(iterations):
        grid = state_to_grid(20, 20, snake_body, snake_head, food)
        body_back, head_back, food_back = grid_to_state(grid)

    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / iterations

    print(".4f")
    print(".6f")

    # 验证转换正确性
    assert body_back == snake_body
    assert head_back == snake_head
    assert food_back == food

    # 性能断言：平均每次转换应该小于0.001秒
    assert avg_time < 0.001, ".6f"

    print("✅ 网格转换性能测试通过")


def test_food_generation_performance():
    """测试食物生成性能"""
    print("\n=== 测试食物生成性能 ===")

    # 创建密集的蛇身分布的网格
    grid = np.zeros((20, 20), dtype=np.int32)
    for x in range(18):
        for y in range(18):
            if (x + y) % 2 == 0:  # 间隔分布
                grid[y, x] = GameState.SNAKE_BODY.value  # 蛇身
    grid[19, 19] = GameState.SNAKE_HEAD.value  # 蛇头

    # 执行100次食物生成
    iterations = 100
    start_time = time.time()

    # 将grid转换为GameStateTuple
    snake_body, snake_head, food_pos = grid_to_state(grid)
    from snake_core import GameStateTuple
    state = GameStateTuple(
        snake_body=[Point(x, y) for x, y in snake_body],
        food=Point(*food_pos) if food_pos else None
    )

    foods = []
    for _ in range(iterations):
        food = generate_random_food(state, 20, 20)
        foods.append(food)

    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / iterations

    print(".4f")
    print(".6f")

    # 验证食物位置有效性
    for food in foods:
        assert food is not None
        assert 0 <= food.x < 20 and 0 <= food.y < 20
        # 确保食物不在蛇身位置
        assert grid[food.y, food.x] == 0

    # 性能断言：平均每次食物生成应该小于0.01秒
    assert avg_time < 0.01, ".6f"

    print("✅ 食物生成性能测试通过")


def test_collision_detection_performance():
    """测试碰撞检测性能"""
    print("\n=== 测试碰撞检测性能 ===")

    # 创建长蛇身
    snake_body = [Point(i, 5) for i in range(50)]
    snake_head = Point(50, 5)

    # 执行10000次碰撞检测
    iterations = 10000
    start_time = time.time()

    for _ in range(iterations):
        collision, collision_type = check_collision(snake_head, snake_body, 100, 100)

    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / iterations

    print(".4f")
    print(".6f")

    # 验证碰撞检测结果（蛇头在蛇身外，应该没有碰撞）
    assert not collision
    assert collision_type is None

    # 性能断言：平均每次碰撞检测应该小于0.001秒
    assert avg_time < 0.001, ".6f"

    print("✅ 碰撞检测性能测试通过")


def test_memory_usage():
    """测试内存使用情况"""
    print("\n=== 测试内存使用情况 ===")

    if not HAS_PSUTIL:
        print("⏭️  跳过内存使用测试（需要安装 psutil）")
        print("✅ 内存使用测试跳过")
        return

    # 获取初始内存使用
    process = psutil.Process()
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB

    # 创建多个游戏状态
    states = []
    for i in range(100):
        state = create_initial_state(50, 50)
        states.append(state)

    # 创建网格状态
    grids = []
    for state in states[:10]:  # 只转换前10个
        grids.append(state)  # states已经是网格了

    # 获取峰值内存使用
    peak_memory = process.memory_info().rss / 1024 / 1024  # MB
    memory_used = peak_memory - initial_memory

    print(".2f")
    print(".2f")
    print(".2f")

    # 内存断言：内存使用应该合理（小于100MB）
    assert memory_used < 100, ".2f"

    print("✅ 内存使用测试通过")


def test_large_grid_performance():
    """测试大网格性能"""
    print("\n=== 测试大网格性能 ===")

    # 创建100x100的游戏区域
    start_time = time.time()
    state = create_initial_state(100, 100)
    grid = state_to_grid(100, 100, state.snake_body, state.head, state.food)
    end_time = time.time()

    creation_time = end_time - start_time

    print(".4f")
    print(f"网格形状: {grid.shape}")

    # 验证大网格创建
    assert grid.shape == (100, 100)
    assert creation_time < 1.0  # 创建时间应该小于1秒

    print("✅ 大网格性能测试通过")


def test_direction_calculation_performance():
    """测试方向计算性能"""
    print("\n=== 测试方向计算性能 ===")

    directions = ['up', 'down', 'left', 'right']
    actions = ['straight', 'left', 'right']

    # 执行10000次方向计算
    iterations = 10000
    start_time = time.time()

    for _ in range(iterations):
        current_dir = np.random.choice(directions)
        action = np.random.choice(actions)
        new_direction = get_new_direction(current_dir, action)

    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / iterations

    print(".4f")
    print(".6f")

    # 性能断言：平均每次方向计算应该小于0.001秒
    assert avg_time < 0.001, ".6f"

    print("✅ 方向计算性能测试通过")


if __name__ == "__main__":
    print("开始性能基准测试")
    print("=" * 50)

    try:
        test_game_step_performance()
        test_grid_conversion_performance()
        test_food_generation_performance()
        test_collision_detection_performance()
        test_memory_usage()
        test_large_grid_performance()
        test_direction_calculation_performance()

        print("\n" + "=" * 50)
        print("🎉 所有性能测试通过！")

    except Exception as e:
        print(f"\n❌ 性能测试失败: {e}")
        raise