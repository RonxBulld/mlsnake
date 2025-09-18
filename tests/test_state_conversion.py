"""
测试状态转换函数的双向一致性
验证state_to_grid和grid_to_state的双向转换
"""

import numpy as np
from snake_core import state_to_grid, grid_to_state


def test_basic_state_conversion():
    """测试基本的双向状态转换"""
    print("=== 测试基本的双向状态转换 ===")

    width, height = 8, 6

    # 测试用例：(snake_body, snake_head, food, 描述)
    test_cases = [
        ([], (3, 2), (5, 4), "空蛇身"),
        ([(3, 2)], (4, 2), (6, 3), "单节点蛇身"),
        ([(2, 2), (3, 2), (4, 2)], (5, 2), (1, 4), "水平蛇身"),
        ([(3, 1), (3, 2), (3, 3)], (3, 4), (1, 1), "垂直蛇身"),
        ([(2, 2), (3, 2), (3, 3), (3, 4)], (2, 3), (5, 1), "L形蛇身"),
        ([(1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (2, 3), (1, 3)], (1, 2), (4, 4), "复杂蛇身"),
    ]

    success_count = 0

    for snake_body, snake_head, food, description in test_cases:
        try:
            # 正向转换：字典 -> 网格
            grid = state_to_grid(width, height, snake_body, snake_head, food)

            # 反向转换：网格 -> 字典
            recovered_body, recovered_head, recovered_food = grid_to_state(grid)

            # 验证转换结果（蛇身顺序可以不同，但内容必须相同）
            # 注意：recovered_body包含蛇头，需要将其移除以进行比较
            body_set = set(snake_body)
            recovered_body_without_head = [pos for pos in recovered_body if pos != recovered_head]
            recovered_body_set = set(recovered_body_without_head)

            if (body_set == recovered_body_set and
                recovered_head == snake_head and
                recovered_food == food):

                print(f"✅ {description}: 双向转换一致")
                success_count += 1
            else:
                print(f"❌ {description}: 双向转换不一致")
                print(f"   原始: body={snake_body}, head={snake_head}, food={food}")
                print(f"   恢复: body={recovered_body}, head={recovered_head}, food={recovered_food}")
                print(f"   原始集合: {body_set}")
                print(f"   恢复集合: {recovered_body_set}")

        except Exception as e:
            print(f"❌ {description}: 转换异常 - {type(e).__name__}: {e}")

    print(f"\n📊 基本转换测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_edge_positions():
    """测试边界位置的状态转换"""
    print("\n=== 测试边界位置的状态转换 ===")

    width, height = 5, 5

    # 测试边界上的所有位置
    edge_positions = []

    # 四个角
    edge_positions.extend([(0, 0), (width-1, 0), (0, height-1), (width-1, height-1)])

    # 四条边（不包括角落）
    for x in range(1, width-1):
        edge_positions.extend([(x, 0), (x, height-1)])  # 上下边
    for y in range(1, height-1):
        edge_positions.extend([(0, y), (width-1, y)])   # 左右边

    success_count = 0

    for i, pos in enumerate(edge_positions):
        try:
            snake_body = []
            snake_head = pos
            food = ((pos[0] + 1) % width, (pos[1] + 1) % height)  # 相邻位置作为食物

            # 双向转换
            grid = state_to_grid(width, height, snake_body, snake_head, food)
            recovered_body, recovered_head, recovered_food = grid_to_state(grid)

            # 验证转换一致性（蛇身顺序可以不同，但内容必须相同）
            # 注意：recovered_body包含蛇头，需要将其移除以进行比较
            body_set = set(snake_body)
            recovered_body_without_head = [pos for pos in recovered_body if pos != recovered_head]
            recovered_body_set = set(recovered_body_without_head)

            if (body_set == recovered_body_set and
                recovered_head == snake_head and
                recovered_food == food):
                success_count += 1
                if success_count <= 3:  # 只显示前3个成功案例
                    print(f"✅ 边界位置 {pos}: 转换一致")
            else:
                print(f"❌ 边界位置 {pos}: 转换不一致")

        except Exception as e:
            print(f"❌ 边界位置 {pos}: 转换异常 - {type(e).__name__}: {e}")

    print(f"\n📊 边界位置测试: {success_count}/{len(edge_positions)} 通过")
    return success_count == len(edge_positions)


def test_food_overlap_scenarios():
    """测试食物重叠的各种场景"""
    print("\n=== 测试食物重叠的各种场景 ===")

    width, height = 8, 6

    test_cases = [
        # (snake_body, snake_head, food, 描述)
        ([(2, 2)], (3, 2), (3, 2), "蛇头和食物重合"),
        ([(2, 2), (3, 2)], (4, 2), (4, 2), "蛇头和食物重合（有蛇身）"),
        ([(2, 2)], (3, 2), (3, 2), "蛇头吃食物"),
        ([(1, 1), (2, 1), (3, 1)], (4, 1), (4, 1), "蛇头吃食物（长蛇身）"),
    ]

    success_count = 0

    for snake_body, snake_head, food, description in test_cases:
        try:
            # 正向转换
            grid = state_to_grid(width, height, snake_body, snake_head, food)

            # 反向转换
            recovered_body, recovered_head, recovered_food = grid_to_state(grid)

            # 验证转换结果（蛇身顺序可以不同，但内容必须相同）
            # 注意：recovered_body包含蛇头，需要将其移除以进行比较
            body_set = set(snake_body)
            recovered_body_without_head = [pos for pos in recovered_body if pos != recovered_head]
            recovered_body_set = set(recovered_body_without_head)

            # 对于食物重叠的情况，grid_to_state会返回None
            # 这是一个已知的限制，因为蛇头覆盖了食物位置
            expected_food = None if snake_head == food else food

            if (body_set == recovered_body_set and
                recovered_head == snake_head and
                recovered_food == expected_food):

                print(f"✅ {description}: 重叠处理正确")
                success_count += 1
            else:
                print(f"❌ {description}: 重叠处理错误")
                print(f"   原始蛇身: {snake_body}")
                print(f"   恢复蛇身: {recovered_body}")
                print(f"   蛇头位置: {snake_head}")
                print(f"   原始食物: {food}")
                print(f"   期望食物: {expected_food}")
                print(f"   实际食物: {recovered_food}")

        except Exception as e:
            print(f"❌ {description}: 转换异常 - {type(e).__name__}: {e}")

    print(f"\n📊 食物重叠测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_large_grids():
    """测试大网格的状态转换"""
    print("\n=== 测试大网格的状态转换 ===")

    test_sizes = [(10, 8), (20, 15), (50, 30)]

    success_count = 0

    for width, height in test_sizes:
        try:
            # 创建一个复杂的蛇身
            snake_body = [(x, height//2) for x in range(5)]
            snake_head = (5, height//2)
            food = (width-1, height-1)

            # 双向转换
            grid = state_to_grid(width, height, snake_body, snake_head, food)
            recovered_body, recovered_head, recovered_food = grid_to_state(grid)

            # 验证网格尺寸
            if grid.shape != (height, width):
                print(f"❌ {width}x{height}: 网格尺寸错误 {grid.shape}")
                continue

            # 验证转换一致性（蛇身顺序可以不同，但内容必须相同）
            # 注意：recovered_body包含蛇头，需要将其移除以进行比较
            body_set = set(snake_body)
            recovered_body_without_head = [pos for pos in recovered_body if pos != recovered_head]
            recovered_body_set = set(recovered_body_without_head)

            if (body_set == recovered_body_set and
                recovered_head == snake_head and
                recovered_food == food):

                print(f"✅ {width}x{height}: 大网格转换成功")
                success_count += 1
            else:
                print(f"❌ {width}x{height}: 大网格转换失败")

        except Exception as e:
            print(f"❌ {width}x{height}: 大网格转换异常 - {type(e).__name__}: {e}")

    print(f"\n📊 大网格测试: {success_count}/{len(test_sizes)} 通过")
    return success_count == len(test_sizes)


def test_empty_and_full_scenarios():
    """测试空和满的极端场景"""
    print("\n=== 测试空和满的极端场景 ===")

    width, height = 4, 4

    test_cases = [
        # 空场景
        ([], (1, 1), (2, 2), "完全空的游戏区域"),

        # 几乎满的场景（留出空间给蛇头和食物）
        ([(x, y) for x in range(width) for y in range(height) if (x, y) != (1, 1) and (x, y) != (2, 2)],
         (1, 1), (2, 2), "几乎满的游戏区域"),
    ]

    success_count = 0

    for snake_body, snake_head, food, description in test_cases:
        try:
            # 双向转换
            grid = state_to_grid(width, height, snake_body, snake_head, food)
            recovered_body, recovered_head, recovered_food = grid_to_state(grid)

            # 验证转换结果（蛇身顺序可以不同，但内容必须相同）
            # 注意：recovered_body包含蛇头，需要将其移除以进行比较
            body_set = set(snake_body)
            recovered_body_without_head = [pos for pos in recovered_body if pos != recovered_head]
            recovered_body_set = set(recovered_body_without_head)

            if (body_set == recovered_body_set and
                recovered_head == snake_head and
                recovered_food == food):

                print(f"✅ {description}: 极端场景转换成功")
                success_count += 1
            else:
                print(f"❌ {description}: 极端场景转换失败")

        except Exception as e:
            print(f"❌ {description}: 极端场景转换异常 - {type(e).__name__}: {e}")

    print(f"\n📊 极端场景测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_conversion_consistency():
    """测试转换的一致性（多次转换结果相同）"""
    print("\n=== 测试转换的一致性 ===")

    width, height = 6, 6
    snake_body = [(2, 2), (3, 2), (4, 2)]
    snake_head = (5, 2)
    food = (1, 4)

    consistency_ok = True

    # 进行多次转换
    first_grid = None
    for i in range(10):
        try:
            # 正向转换
            grid = state_to_grid(width, height, snake_body, snake_head, food)

            # 反向转换
            recovered_body, recovered_head, recovered_food = grid_to_state(grid)

            # 保存第一次的结果用于比较
            if first_grid is None:
                first_grid = grid.copy()
                first_recovered = (recovered_body, recovered_head, recovered_food)

            # 检查是否与第一次结果一致
            if (not np.array_equal(grid, first_grid) or
                (recovered_body, recovered_head, recovered_food) != first_recovered):
                print(f"❌ 第{i+1}次转换结果不一致")
                consistency_ok = False
                break

        except Exception as e:
            print(f"❌ 第{i+1}次转换异常: {type(e).__name__}: {e}")
            consistency_ok = False
            break

    if consistency_ok:
        print("✅ 转换一致性: 10次转换结果完全一致")

    return consistency_ok


if __name__ == "__main__":
    print("🔄 开始测试状态转换函数的双向一致性")
    print("=" * 50)

    test1_passed = test_basic_state_conversion()
    test2_passed = test_edge_positions()
    test3_passed = test_food_overlap_scenarios()
    test4_passed = test_large_grids()
    test5_passed = test_empty_and_full_scenarios()
    test6_passed = test_conversion_consistency()

    print("\n" + "=" * 50)
    print("📊 状态转换一致性测试总结:")

    all_tests = [test1_passed, test2_passed, test3_passed, test4_passed, test5_passed, test6_passed]
    passed_count = sum(all_tests)

    print(f"✅ 通过: {passed_count}/{len(all_tests)}")

    if passed_count == len(all_tests):
        print("🎉 所有状态转换一致性测试通过！")
        print("🔄 双向转换功能完全可靠！")
    else:
        print("⚠️  部分测试失败，需要检查状态转换逻辑。")

    print("\n🔍 测试覆盖:")
    print("- 基本状态的双向转换")
    print("- 边界位置的转换")
    print("- 食物重叠场景的处理")
    print("- 大网格的转换")
    print("- 空和满的极端场景")
    print("- 转换的一致性验证")
