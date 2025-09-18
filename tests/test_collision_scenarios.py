"""
测试碰撞检测的全部场景
验证check_collision函数在各种情况下的表现
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snake_core import check_collision, Point
try:
    from test_utils import test_fmt, state_builder
except ImportError:
    # 如果相对导入失败，尝试绝对导入
    import test_utils
    test_fmt = test_utils.test_fmt
    state_builder = test_utils.state_builder


def test_wall_collision_all_boundaries():
    """测试墙壁碰撞的所有边界情况"""
    print("=== 测试墙壁碰撞的所有边界情况 ===")

    width, height = 10, 8

    # 测试四个边界的所有点 - 这些位置应该撞墙
    wall_positions = []

    # 上边界外 (y=-1)
    for x in range(width):
        wall_positions.append((x, -1))

    # 下边界外 (y=height)
    for x in range(width):
        wall_positions.append((x, height))

    # 左边界外 (x=-1)
    for y in range(height):
        wall_positions.append((-1, y))

    # 右边界外 (x=width)
    for y in range(height):
        wall_positions.append((width, y))

    success_count = 0

    for pos in wall_positions:
        try:
            head = Point(pos[0], pos[1])
            is_collision, reason = check_collision(head, [], width, height)
            if is_collision and reason == 'hit_wall':
                success_count += 1
                if success_count <= 5:  # 只打印前5个成功案例
                    print(f"✅ 墙壁碰撞: {pos} -> 撞墙")
            elif not is_collision:
                print(f"❌ 墙壁未检测到碰撞: {pos}")
            else:
                print(f"❌ 墙壁碰撞类型错误: {pos} -> {reason}")
        except Exception as e:
            print(f"❌ 墙壁测试异常: {pos} -> {type(e).__name__}: {e}")

    print(f"\n📊 墙壁碰撞测试: {success_count}/{len(wall_positions)} 通过")
    return success_count == len(wall_positions)


def test_wall_collision_edge_cases():
    """测试墙壁碰撞的边界情况"""
    print("\n=== 测试墙壁碰撞的边界情况 ===")

    width, height = 10, 8

    # 测试刚好在边界内的情况（不应该碰撞）
    safe_positions = [
        (0, 0),     # 左上角边界（有效）
        (width-1, 0),    # 右上角边界（有效）
        (0, height-1),   # 左下角边界（有效）
        (width-1, height-1),  # 右下角边界（有效）
        (width//2, height//2),  # 中心位置
    ]

    success_count = 0

    for pos in safe_positions:
        try:
            head = Point(pos[0], pos[1])
            is_collision, reason = check_collision(head, [], width, height)
            if not is_collision:
                success_count += 1
                print(f"✅ 安全位置: {pos} -> 无碰撞")
            else:
                print(f"❌ 安全位置检测到碰撞: {pos} -> {reason}")
        except Exception as e:
            print(f"❌ 安全位置测试异常: {pos} -> {type(e).__name__}: {e}")

    print(f"\n📊 边界安全测试: {success_count}/{len(safe_positions)} 通过")
    return success_count == len(safe_positions)


def test_self_collision_single_segment():
    """测试蛇身只有一个节点时的自撞"""
    print("\n=== 测试蛇身只有一个节点时的自撞 ===")

    # 蛇身只有一个节点
    snake_body = [Point(5, 5)]
    width, height = 10, 8

    # 测试蛇头与蛇身重合
    test_positions = [
        (5, 5),  # 正好在蛇身位置
        (4, 5),  # 相邻但不重合
        (6, 5),  # 相邻但不重合
        (5, 4),  # 相邻但不重合
        (5, 6),  # 相邻但不重合
    ]

    success_count = 0

    for pos in test_positions:
        try:
            head = Point(pos[0], pos[1])
            is_collision, reason = check_collision(head, snake_body, width, height)
            if pos == (5, 5):
                # 应该检测到自撞
                if is_collision and reason == 'hit_self':
                    success_count += 1
                    print(f"✅ 自撞检测: {pos} -> 撞到自己")
                else:
                    print(f"❌ 自撞未检测: {pos} -> 碰撞:{is_collision}, 原因:{reason}")
            else:
                # 不应该检测到自撞
                if not is_collision:
                    success_count += 1
                    print(f"✅ 相邻安全: {pos} -> 无碰撞")
                else:
                    print(f"❌ 误判自撞: {pos} -> 碰撞:{is_collision}, 原因:{reason}")
        except Exception as e:
            print(f"❌ 单节点自撞测试异常: {pos} -> {type(e).__name__}: {e}")

    print(f"\n📊 单节点自撞测试: {success_count}/{len(test_positions)} 通过")
    return success_count == len(test_positions)


def test_self_collision_complex_body():
    """测试复杂蛇身形状的自撞"""
    print("\n=== 测试复杂蛇身形状的自撞 ===")

    # 创建一个L形蛇身
    snake_body = [Point(3, 3), Point(4, 3), Point(5, 3), Point(5, 4), Point(5, 5)]
    width, height = 10, 8

    # 测试各种位置
    test_cases = [
        # 蛇身位置 - 应该碰撞
        ((3, 3), True, 'hit_self'),  # 蛇身起始点
        ((4, 3), True, 'hit_self'),  # 蛇身中间点
        ((5, 3), True, 'hit_self'),  # 蛇身转折点
        ((5, 4), True, 'hit_self'),  # 蛇身末端
        ((5, 5), True, 'hit_self'),  # 蛇身最后一点

        # 蛇身周围安全位置 - 不应该碰撞
        ((2, 3), False, None),  # 蛇身左侧
        ((3, 2), False, None),  # 蛇身上方
        ((3, 4), False, None),  # 蛇身下方
        ((4, 2), False, None),  # 蛇身拐角上方
        ((4, 4), False, None),  # 蛇身拐角下方
        ((6, 3), False, None),  # 蛇身右侧
        ((5, 2), False, None),  # 蛇身末端上方
        ((5, 6), False, None),  # 蛇身末端下方
        ((6, 5), False, None),  # 蛇身末端右侧
    ]

    success_count = 0

    for pos, expected_collision, expected_reason in test_cases:
        try:
            head = Point(pos[0], pos[1])
            is_collision, reason = check_collision(head, snake_body, width, height)
            if is_collision == expected_collision and reason == expected_reason:
                status = "✅" if expected_collision else "✅"
                collision_desc = "撞到自己" if expected_collision else "无碰撞"
                print(f"{status} 复杂蛇身测试: {pos} -> {collision_desc}")
                success_count += 1
            else:
                print(f"❌ 复杂蛇身测试失败: {pos}")
                print(f"   期望: 碰撞={expected_collision}, 原因={expected_reason}")
                print(f"   实际: 碰撞={is_collision}, 原因={reason}")
        except Exception as e:
            print(f"❌ 复杂蛇身测试异常: {pos} -> {type(e).__name__}: {e}")

    print(f"\n📊 复杂蛇身测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_empty_body_collision():
    """测试蛇身为空时的碰撞检测"""
    print("\n=== 测试蛇身为空时的碰撞检测 ===")

    width, height = 10, 8

    # 蛇身为空
    snake_body = []

    # 测试各种位置
    test_positions = [
        (0, 0),        # 左上角（有效边界内）
        (width-1, 0),  # 右上角（有效边界内）
        (0, height-1), # 左下角（有效边界内）
        (width-1, height-1),  # 右下角（有效边界内）
        (width//2, height//2),  # 中心（有效内部）
        (1, 1),        # 内部安全位置
        (-1, 0),       # 左边界外（应该撞墙）
        (width, 0),    # 右边界外（应该撞墙）
        (0, -1),       # 上边界外（应该撞墙）
        (0, height),   # 下边界外（应该撞墙）
    ]

    success_count = 0

    for pos in test_positions:
        try:
            head = Point(pos[0], pos[1])
            is_collision, reason = check_collision(head, snake_body, width, height)

            # 判断是否应该碰撞（是否在边界外）
            should_collide = (pos[0] < 0 or pos[0] >= width or
                            pos[1] < 0 or pos[1] >= height)

            if is_collision == should_collide:
                collision_desc = "撞墙" if should_collide else "无碰撞"
                print(f"✅ 空蛇身测试: {pos} -> {collision_desc}")
                success_count += 1
            else:
                print(f"❌ 空蛇身测试失败: {pos}")
                print(f"   期望碰撞: {should_collide}, 实际碰撞: {is_collision}")
        except Exception as e:
            print(f"❌ 空蛇身测试异常: {pos} -> {type(e).__name__}: {e}")

    print(f"\n📊 空蛇身测试: {success_count}/{len(test_positions)} 通过")
    return success_count == len(test_positions)


def test_combined_collisions():
    """测试同时存在墙壁和蛇身的碰撞情况"""
    print("\n=== 测试同时存在墙壁和蛇身的碰撞情况 ===")

    width, height = 5, 5
    snake_body = [Point(1, 1), Point(2, 1), Point(3, 1)]  # 水平蛇身

    # 测试墙壁和蛇身的组合情况
    test_cases = [
        # 墙壁碰撞优先级
        ((-1, 2), True, 'hit_wall'),    # 左边界外，即使蛇身不在那里
        ((5, 2), True, 'hit_wall'),     # 右边界外
        ((2, -1), True, 'hit_wall'),    # 上边界外
        ((2, 5), True, 'hit_wall'),     # 下边界外

        # 蛇身碰撞
        ((1, 1), True, 'hit_self'),     # 蛇身第一个节点
        ((2, 1), True, 'hit_self'),     # 蛇身中间节点
        ((3, 1), True, 'hit_self'),     # 蛇身最后一个节点

        # 安全区域
        ((1, 2), False, None),          # 蛇身上方安全
        ((0, 2), False, None),          # 左边界（有效）
        ((2, 2), False, None),          # 蛇身右侧安全
    ]

    success_count = 0

    for pos, expected_collision, expected_reason in test_cases:
        try:
            head = Point(pos[0], pos[1])
            is_collision, reason = check_collision(head, snake_body, width, height)
            if is_collision == expected_collision and reason == expected_reason:
                collision_desc = f"{expected_reason}"
                print(f"✅ 组合碰撞测试: {pos} -> {collision_desc}")
                success_count += 1
            else:
                print(f"❌ 组合碰撞测试失败: {pos}")
                print(f"   期望: 碰撞={expected_collision}, 原因={expected_reason}")
                print(f"   实际: 碰撞={is_collision}, 原因={reason}")
        except Exception as e:
            print(f"❌ 组合碰撞测试异常: {pos} -> {type(e).__name__}: {e}")

    print(f"\n📊 组合碰撞测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_collision_detection_consistency():
    """测试碰撞检测的一致性"""
    print("\n=== 测试碰撞检测的一致性 ===")

    width, height = 8, 6
    snake_body = [Point(2, 2), Point(3, 2), Point(4, 2), Point(4, 3), Point(4, 4)]

    # 多次测试同一个位置应该得到相同结果
    test_positions = [(0, 0), (4, 2), (5, 5), (3, 3)]

    consistency_ok = True

    for pos in test_positions:
        results = []
        for _ in range(5):  # 测试5次
            try:
                head = Point(pos[0], pos[1])
                is_collision, reason = check_collision(head, snake_body, width, height)
                results.append((is_collision, reason))
            except Exception as e:
                results.append(f"Exception: {type(e).__name__}")

        # 检查所有结果是否相同
        if len(set(results)) == 1:
            result = results[0]
            if isinstance(result, tuple):
                collision_desc = f"碰撞={result[0]}, 原因={result[1]}"
            else:
                collision_desc = result
            print(f"✅ 一致性测试: {pos} -> {collision_desc}")
        else:
            print(f"❌ 一致性测试失败: {pos} -> 结果不一致")
            print(f"   所有结果: {results}")
            consistency_ok = False

    return consistency_ok


if __name__ == "__main__":
    print(test_fmt.header("碰撞检测场景测试", "💥"))

    test1_passed = test_wall_collision_all_boundaries()
    test2_passed = test_wall_collision_edge_cases()
    test3_passed = test_self_collision_single_segment()
    test4_passed = test_self_collision_complex_body()
    test5_passed = test_empty_body_collision()
    test6_passed = test_combined_collisions()
    test7_passed = test_collision_detection_consistency()

    all_tests = [test1_passed, test2_passed, test3_passed, test4_passed,
                 test5_passed, test6_passed, test7_passed]
    passed_count = sum(all_tests)

    print(test_fmt.summary(passed_count, len(all_tests), "碰撞检测场景"))

    print("\n🔍 测试覆盖:")
    print("- 墙壁碰撞的所有边界情况")
    print("- 墙壁碰撞的边界情况（安全区域）")
    print("- 单节点蛇身的自撞检测")
    print("- 复杂蛇身形状的自撞检测")
    print("- 空蛇身时的碰撞检测")
    print("- 墙壁和蛇身同时存在的碰撞情况")
    print("- 碰撞检测的一致性验证")
