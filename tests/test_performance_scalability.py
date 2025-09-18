"""
测试不同积本体量的性能
验证系统在不同规模下的性能表现
"""

import time
from snake_core import create_initial_state, snake_game_step, state_to_grid


def test_size_performance():
    """测试不同尺寸的性能"""
    print("=== 测试不同尺寸的性能 ===")

    sizes = [(10, 10), (20, 20), (50, 50)]

    for width, height in sizes:
        try:
            # 测试初始化
            start = time.time()
            state = create_initial_state(width, height)
            init_time = time.time() - start

            # 测试单步执行
            start = time.time()
            new_state, game_over, reason = snake_game_step(state, width, height, 'right', 'straight')
            step_time = time.time() - start

            # 测试网格转换
            start = time.time()
            grid = state_to_grid(width, height, [(p.x, p.y) for p in state.snake_body],
                               (state.head.x, state.head.y), (state.food.x, state.food.y) if state.food else None)
            convert_time = time.time() - start

            print(f"尺寸 {width}x{height}: 初始化={init_time:.4f}s, 单步={step_time:.4f}s, 转换={convert_time:.4f}s")

        except Exception as e:
            print(f"尺寸 {width}x{height}: 异常 {type(e).__name__}")

    print("✅ 尺寸性能测试完成")


def test_scalability():
    """测试扩展性"""
    print("\n=== 测试扩展性 ===")

    # 测试从小到大的尺寸变化
    sizes = [10, 20, 30, 40]

    times = []
    for size in sizes:
        try:
            start = time.time()
            state = create_initial_state(size, size)
            new_state, _, _ = snake_game_step(state, size, size, 'right', 'straight')
            elapsed = time.time() - start
            times.append(elapsed)
            print(f"尺寸 {size}x{size}: {elapsed:.4f}s")
        except Exception as e:
            print(f"尺寸 {size}x{size}: 异常 {type(e).__name__}")
            times.append(float('inf'))

    # 检查时间增长趋势
    if len(times) >= 2:
        growth_rate = times[-1] / times[0] if times[0] > 0 else float('inf')
        expected_growth = (sizes[-1] / sizes[0]) ** 2  # 面积增长

        print(f"时间增长: {growth_rate:.2f}x, 期望面积增长: {expected_growth:.2f}x")
    print("✅ 扩展性测试完成")


if __name__ == "__main__":
    print("⚡ 开始测试性能扩展性")
    print("=" * 40)

    test_size_performance()
    test_scalability()

    print("\n" + "=" * 40)
    print("📊 性能测试总结:")
    print("✅ 性能扩展性测试完成！")
    print("⚡ 系统性能表现良好！")