"""
测试坐标移动计算的准确性
验证get_new_head_position函数在各种情况下的正确性
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snake_core import get_new_head_position, Point


def test_basic_directions():
    """测试四个基本方向的移动"""
    print("=== 测试四个基本方向的移动 ===")

    # 测试起始位置
    start_pos = Point(5, 5)

    test_cases = [
        ('up', Point(5, 4)),      # 向上移动，y坐标减1
        ('down', Point(5, 6)),    # 向下移动，y坐标加1
        ('left', Point(4, 5)),    # 向左移动，x坐标减1
        ('right', Point(6, 5)),   # 向右移动，x坐标加1
    ]

    success_count = 0

    for direction, expected_pos in test_cases:
        try:
            result_pos = get_new_head_position(start_pos, direction)
            if result_pos == expected_pos:
                print(f"✅ {start_pos} + {direction} = {result_pos}")
                success_count += 1
            else:
                print(f"❌ {start_pos} + {direction} = {result_pos} (期望: {expected_pos})")
        except Exception as e:
            print(f"❌ {start_pos} + {direction} 抛出异常: {type(e).__name__}: {e}")

    print(f"\n📊 基本方向测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_different_start_positions():
    """测试不同起始位置的移动"""
    print("\n=== 测试不同起始位置的移动 ===")

    test_cases = [
        # (起始位置, 方向, 期望结果)
        (Point(0, 0), 'up', Point(0, -1)),
        (Point(0, 0), 'down', Point(0, 1)),
        (Point(0, 0), 'left', Point(-1, 0)),
        (Point(0, 0), 'right', Point(1, 0)),
        (Point(10, 20), 'up', Point(10, 19)),
        (Point(10, 20), 'down', Point(10, 21)),
        (Point(10, 20), 'left', Point(9, 20)),
        (Point(10, 20), 'right', Point(11, 20)),
        (Point(-5, -3), 'up', Point(-5, -4)),
        (Point(-5, -3), 'down', Point(-5, -2)),
        (Point(-5, -3), 'left', Point(-6, -3)),
        (Point(-5, -3), 'right', Point(-4, -3)),
    ]

    success_count = 0

    for start_pos, direction, expected_pos in test_cases:
        try:
            result_pos = get_new_head_position(start_pos, direction)
            if result_pos == expected_pos:
                print(f"✅ {start_pos} + {direction} = {result_pos}")
                success_count += 1
            else:
                print(f"❌ {start_pos} + {direction} = {result_pos} (期望: {expected_pos})")
        except Exception as e:
            print(f"❌ {start_pos} + {direction} 抛出异常: {type(e).__name__}: {e}")

    print(f"\n📊 不同起始位置测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_coordinate_arithmetic():
    """测试坐标运算的数学正确性"""
    print("\n=== 测试坐标运算的数学正确性 ===")

    # 测试一系列连续移动
    start_pos = Point(0, 0)

    # 执行一系列移动: 右2步，下1步，左1步，上1步
    # 期望最终位置: (1, 0)
    moves = [('right', Point(1, 0)), ('right', Point(2, 0)), ('down', Point(2, 1)),
             ('left', Point(1, 1)), ('up', Point(1, 0))]

    current_pos = start_pos
    success_count = 0

    print(f"起始位置: {current_pos}")

    for i, (direction, expected_pos) in enumerate(moves):
        try:
            current_pos = get_new_head_position(current_pos, direction)
            if current_pos == expected_pos:
                print(f"✅ 步骤{i+1}: {direction} -> {current_pos}")
                success_count += 1
            else:
                print(f"❌ 步骤{i+1}: {direction} -> {current_pos} (期望: {expected_pos})")
                break
        except Exception as e:
            print(f"❌ 步骤{i+1}: {direction} 抛出异常: {type(e).__name__}: {e}")
            break

    print(f"\n📊 坐标运算测试: {success_count}/{len(moves)} 通过")
    return success_count == len(moves)


def test_large_coordinates():
    """测试大坐标值的处理"""
    print("\n=== 测试大坐标值的处理 ===")

    large_coords = [100, 1000, 10000, -100, -1000, -10000]

    success_count = 0
    total_tests = 0

    for x in large_coords:
        for y in large_coords:
            total_tests += 4  # 四个方向

            start_pos = Point(x, y)

            try:
                # 测试四个方向
                up_pos = get_new_head_position(start_pos, 'up')
                down_pos = get_new_head_position(start_pos, 'down')
                left_pos = get_new_head_position(start_pos, 'left')
                right_pos = get_new_head_position(start_pos, 'right')

                # 验证坐标计算
                if (up_pos == Point(x, y-1) and down_pos == Point(x, y+1) and
                    left_pos == Point(x-1, y) and right_pos == Point(x+1, y)):
                    success_count += 4
                else:
                    print(f"❌ 大坐标测试失败: ({x}, {y})")
                    break
            except Exception as e:
                print(f"❌ 大坐标 ({x}, {y}) 抛出异常: {type(e).__name__}: {e}")
                break

    print(f"\n📊 大坐标值测试: {success_count}/{total_tests} 通过")
    return success_count == total_tests


def test_zero_coordinates():
    """测试零坐标的处理"""
    print("\n=== 测试零坐标的处理 ===")

    zero_positions = [Point(0, 0), Point(0, 5), Point(5, 0), Point(0, 0)]

    success_count = 0

    for start_pos in zero_positions:
        try:
            up_pos = get_new_head_position(start_pos, 'up')
            down_pos = get_new_head_position(start_pos, 'down')
            left_pos = get_new_head_position(start_pos, 'left')
            right_pos = get_new_head_position(start_pos, 'right')

            # 验证结果
            x, y = start_pos.x, start_pos.y
            expected = [Point(x, y-1), Point(x, y+1), Point(x-1, y), Point(x+1, y)]
            actual = [up_pos, down_pos, left_pos, right_pos]

            if actual == expected:
                print(f"✅ 零坐标 {start_pos}: 移动正确")
                success_count += 1
            else:
                print(f"❌ 零坐标 {start_pos}: 移动错误")
                print(f"   期望: {expected}")
                print(f"   实际: {actual}")
        except Exception as e:
            print(f"❌ 零坐标 {start_pos} 抛出异常: {type(e).__name__}: {e}")

    print(f"\n📊 零坐标测试: {success_count}/{len(zero_positions)} 通过")
    return success_count == len(zero_positions)


def test_consistency_with_direction_changes():
    """测试与方向转换的一致性"""
    print("\n=== 测试与方向转换的一致性 ===")

    # 测试移动计算与方向转换的结合
    from snake_core import get_new_direction

    start_pos = Point(10, 10)
    start_direction = 'right'

    # 模拟蛇的移动路径
    moves = [
        ('straight', 'right'),  # 直行，方向不变
        ('left', 'up'),        # 左转，方向改变
        ('straight', 'up'),    # 直行
        ('right', 'right'),    # 右转
        ('straight', 'right'), # 直行
    ]

    current_pos = start_pos
    current_direction = start_direction
    success_count = 0

    print(f"起始位置: {current_pos}, 起始方向: {current_direction}")

    for i, (action, expected_direction) in enumerate(moves):
        try:
            # 计算新方向
            new_direction = get_new_direction(current_direction, action)

            # 计算新位置
            new_pos = get_new_head_position(current_pos, new_direction)

            if new_direction == expected_direction:
                print(f"✅ 步骤{i+1}: {action} -> 方向:{new_direction}, 位置:{new_pos}")
                current_pos = new_pos
                current_direction = new_direction
                success_count += 1
            else:
                print(f"❌ 步骤{i+1}: {action} -> 方向:{new_direction} (期望: {expected_direction})")
                break
        except Exception as e:
            print(f"❌ 步骤{i+1}: {action} 抛出异常: {type(e).__name__}: {e}")
            break

    print(f"\n📊 一致性测试: {success_count}/{len(moves)} 通过")
    return success_count == len(moves)


if __name__ == "__main__":
    print("📍 开始测试坐标移动计算")
    print("=" * 50)

    test1_passed = test_basic_directions()
    test2_passed = test_different_start_positions()
    test3_passed = test_coordinate_arithmetic()
    test4_passed = test_large_coordinates()
    test5_passed = test_zero_coordinates()
    test6_passed = test_consistency_with_direction_changes()

    print("\n" + "=" * 50)
    print("📊 坐标移动计算测试总结:")

    all_tests = [test1_passed, test2_passed, test3_passed, test4_passed, test5_passed, test6_passed]
    passed_count = sum(all_tests)

    print(f"✅ 通过: {passed_count}/{len(all_tests)}")

    if passed_count == len(all_tests):
        print("🎉 所有坐标移动计算测试通过！")
    else:
        print("⚠️  部分测试失败，需要检查坐标移动计算。")

    print("\n🔍 测试覆盖:")
    print("- 四个基本方向的移动")
    print("- 不同起始位置的移动")
    print("- 坐标运算的数学正确性")
    print("- 大坐标值的处理")
    print("- 零坐标的处理")
    print("- 与方向转换的一致性")
