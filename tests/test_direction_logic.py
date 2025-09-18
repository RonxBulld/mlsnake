"""
测试方向转换逻辑的正确性
验证get_new_direction函数的所有转换情况
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snake_core import get_new_direction
try:
    from test_utils import test_fmt, state_builder
except ImportError:
    # 如果相对导入失败，尝试绝对导入
    import test_utils
    test_fmt = test_utils.test_fmt
    state_builder = test_utils.state_builder


def test_all_direction_transitions():
    """测试所有方向转换组合"""
    print(test_fmt.section("测试所有方向转换组合"))

    # 定义所有可能的起始方向和动作
    directions = ['up', 'right', 'down', 'left']
    actions = ['straight', 'left', 'right']

    # 预期的转换结果
    expected_results = {
        'up': {'straight': 'up', 'left': 'left', 'right': 'right'},
        'right': {'straight': 'right', 'left': 'up', 'right': 'down'},
        'down': {'straight': 'down', 'left': 'right', 'right': 'left'},
        'left': {'straight': 'left', 'left': 'down', 'right': 'up'}
    }

    success_count = 0
    total_tests = 0

    for current_dir in directions:
        for action in actions:
            total_tests += 1
            expected = expected_results[current_dir][action]

            try:
                result = get_new_direction(current_dir, action)
                assert result == expected, f"{current_dir} + {action} 应该返回 {expected}，但返回了 {result}"
                print(test_fmt.success(f"{current_dir} + {action} = {result}"))
                success_count += 1
            except AssertionError as e:
                print(test_fmt.failure(f"{current_dir} + {action} 断言失败: {e}"))
            except Exception as e:
                print(test_fmt.failure(f"{current_dir} + {action} 抛出异常: {type(e).__name__}: {e}"))
                raise

    print(test_fmt.info(f"测试结果: {success_count}/{total_tests} 通过"))
    return success_count == total_tests


def test_direction_cycle():
    """测试方向循环的正确性"""
    print(test_fmt.section("测试方向循环"))

    # 从某个方向开始，连续左转，应该回到原点
    start_direction = 'up'
    current = start_direction

    print(f"起始方向: {current}")

    # 左转4次应该回到原点
    for i in range(4):
        current = get_new_direction(current, 'left')
        print(f"左转{i+1}次: {current}")

    if current == start_direction:
        print(test_fmt.success("左转4次后回到原点"))
        left_cycle_ok = True
    else:
        print(test_fmt.failure(f"左转4次后未回到原点: {current}"))
        left_cycle_ok = False

    # 右转4次应该回到原点
    current = start_direction
    print(f"\n起始方向: {current}")

    for i in range(4):
        current = get_new_direction(current, 'right')
        print(f"右转{i+1}次: {current}")

    if current == start_direction:
        print(test_fmt.success("右转4次后回到原点"))
        right_cycle_ok = True
    else:
        print(test_fmt.failure(f"右转4次后未回到原点: {current}"))
        right_cycle_ok = False

    return left_cycle_ok and right_cycle_ok


def test_opposite_directions():
    """测试相反方向的转换"""
    print(test_fmt.section("测试相反方向转换"))

    # 测试从一个方向连续转两次是否回到相反方向
    test_cases = [
        ('up', 'right', 'right', 'down'),      # 上 -> 右 -> 右 -> 下
        ('right', 'right', 'right', 'left'),   # 右 -> 右 -> 右 -> 左
        ('down', 'right', 'right', 'up'),      # 下 -> 右 -> 右 -> 上
        ('left', 'right', 'right', 'right'),   # 左 -> 右 -> 右 -> 右
    ]

    success_count = 0

    for start, action1, action2, expected in test_cases:
        try:
            result1 = get_new_direction(start, action1)
            result2 = get_new_direction(result1, action2)

            if result2 == expected:
                print(test_fmt.success(f"{start} -> {action1} -> {action2} = {result2}"))
                success_count += 1
            else:
                print(test_fmt.failure(f"{start} -> {action1} -> {action2} = {result2} (期望: {expected})"))
        except Exception as e:
            print(test_fmt.failure(f"{start} -> {action1} -> {action2} 抛出异常: {type(e).__name__}: {e}"))

    print(test_fmt.info(f"相反方向测试: {success_count}/{len(test_cases)} 通过"))
    return success_count == len(test_cases)


def test_straight_movement():
    """测试直行动作的正确性"""
    print(test_fmt.section("测试直行动作"))

    directions = ['up', 'right', 'down', 'left']
    success_count = 0

    for direction in directions:
        try:
            result = get_new_direction(direction, 'straight')
            if result == direction:
                print(test_fmt.success(f"{direction} + straight = {result}"))
                success_count += 1
            else:
                print(test_fmt.failure(f"{direction} + straight = {result} (期望: {direction})"))
        except Exception as e:
            print(test_fmt.failure(f"{direction} + straight 抛出异常: {type(e).__name__}: {e}"))

    print(test_fmt.info(f"直行测试: {success_count}/{len(directions)} 通过"))
    return success_count == len(directions)


def test_direction_consistency():
    """测试方向转换的一致性"""
    print(test_fmt.section("测试方向转换一致性"))

    # 测试左右转的互逆性
    directions = ['up', 'right', 'down', 'left']

    consistency_ok = True

    for direction in directions:
        try:
            # 左转后右转应该回到原点
            left_then_right = get_new_direction(get_new_direction(direction, 'left'), 'right')
            # 右转后左转应该回到原点
            right_then_left = get_new_direction(get_new_direction(direction, 'right'), 'left')

            if left_then_right == direction and right_then_left == direction:
                print(test_fmt.success(f"{direction}: 左右转互逆性正确"))
            else:
                print(test_fmt.failure(f"{direction}: 左右转互逆性错误"))
                print(f"   左转后右转: {left_then_right} (期望: {direction})")
                print(f"   右转后左转: {right_then_left} (期望: {direction})")
                consistency_ok = False

        except Exception as e:
            print(test_fmt.failure(f"{direction} 一致性测试抛出异常: {type(e).__name__}: {e}"))
            consistency_ok = False

    return consistency_ok


if __name__ == "__main__":
    print(test_fmt.header("方向转换逻辑测试", "🧭"))

    try:
        test1_passed = test_all_direction_transitions()
        test2_passed = test_direction_cycle()
        test3_passed = test_opposite_directions()
        test4_passed = test_straight_movement()
        test5_passed = test_direction_consistency()

        all_tests = [test1_passed, test2_passed, test3_passed, test4_passed, test5_passed]
        passed_count = sum(all_tests)

        print(test_fmt.summary(passed_count, len(all_tests), "方向转换逻辑"))

        # 断言所有测试都通过
        assert passed_count == len(all_tests), f"只有{passed_count}/{len(all_tests)}个测试通过"

    except AssertionError as e:
        print(test_fmt.failure(f"测试断言失败: {e}"))
        print(test_fmt.warning("需要检查方向转换逻辑实现"))
        raise
    except Exception as e:
        print(test_fmt.failure(f"测试执行异常: {type(e).__name__}: {e}"))
        print(test_fmt.warning("需要检查测试代码"))
        raise

    print("\n🔍 测试覆盖:")
    print("- 所有12种方向+动作组合")
    print("- 方向循环的正确性")
    print("- 相反方向的转换")
    print("- 直行动作的正确性")
    print("- 左右转互逆性的一致性")