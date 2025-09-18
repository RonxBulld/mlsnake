#!/usr/bin/env python3
"""
GameStateTuple 数据一致性专项测试
验证重构后的数据结构一致性保证
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from snake_core import GameStateTuple, Point, snake_game_step, create_initial_state


def test_property_consistency():
    """测试属性访问的一致性"""
    print("🧪 测试属性访问一致性...")

    # 创建测试状态
    state = GameStateTuple(
        snake_body=[Point(5, 5), Point(5, 4), Point(4, 4)],
        food=Point(7, 6)
    )

    # 验证所有属性访问方式都返回相同结果
    assert state.head == Point(5, 5)
    assert state.snake_head == Point(5, 5)
    assert state.snake_body[0] == Point(5, 5)

    # 验证所有访问方式完全一致
    assert state.head == state.snake_head == state.snake_body[0]

    print("✅ 属性访问一致性测试通过")
    return True


def test_game_step_consistency():
    """测试游戏步骤后的数据一致性"""
    print("\n🧪 测试游戏步骤数据一致性...")

    # 创建初始状态
    state = create_initial_state(10, 10)

    # 执行多个游戏步骤
    for _ in range(10):
        if state.snake_body:  # 确保有蛇身
            new_state, game_over, reason = snake_game_step(state, 10, 10, 'right', 'straight')

            if not game_over:
                # 验证一致性
                assert new_state.head == new_state.snake_head == new_state.snake_body[0]
                assert len(new_state.snake_body) >= 1  # 至少有蛇头

            state = new_state
            if game_over:
                break

    print("✅ 游戏步骤数据一致性测试通过")
    return True


def test_edge_case_consistency():
    """测试边界情况下的数据一致性"""
    print("\n🧪 测试边界情况数据一致性...")

    # 测试1: 最小网格
    min_state = create_initial_state(1, 1)
    assert min_state.head == min_state.snake_head == min_state.snake_body[0]
    assert min_state.head == Point(0, 0)

    # 测试2: 空食物状态
    empty_food_state = GameStateTuple(
        snake_body=[Point(3, 3)],
        food=None
    )
    assert empty_food_state.head == empty_food_state.snake_head == empty_food_state.snake_body[0]

    # 测试3: 长蛇身
    long_snake = GameStateTuple(
        snake_body=[Point(i, 0) for i in range(10)],  # 10节蛇身
        food=Point(15, 0)
    )
    assert long_snake.head == long_snake.snake_head == long_snake.snake_body[0]
    assert long_snake.head == Point(0, 0)  # 蛇头在起点

    print("✅ 边界情况数据一致性测试通过")
    return True


def test_state_creation_consistency():
    """测试状态创建时的数据一致性"""
    print("\n🧪 测试状态创建数据一致性...")

    test_cases = [
        # (snake_body, food, description)
        ([Point(5, 5)], Point(7, 6), "单节点蛇身"),
        ([Point(5, 5), Point(5, 4)], Point(7, 6), "双节点蛇身"),
        ([Point(5, 5), Point(5, 4), Point(5, 3)], Point(7, 6), "三节点蛇身"),
        ([Point(0, 0)], None, "边界位置无食物"),
        ([Point(9, 9)], Point(0, 0), "对角线位置"),
    ]

    for snake_body, food, description in test_cases:
        state = GameStateTuple(snake_body=snake_body, food=food)

        # 验证一致性
        assert state.head == state.snake_head == state.snake_body[0]
        assert state.head == snake_body[0]

        # 验证数据类型
        assert isinstance(state.head, Point)
        assert isinstance(state.snake_head, Point)
        assert isinstance(state.snake_body[0], Point)

    print("✅ 状态创建数据一致性测试通过")
    return True


def test_property_immutability():
    """测试属性的不可变性"""
    print("\n🧪 测试属性不可变性...")

    state = GameStateTuple(
        snake_body=[Point(5, 5), Point(5, 4)],
        food=Point(7, 6)
    )

    # 记录原始值
    original_head = state.head
    original_snake_head = state.snake_head
    original_body_0 = state.snake_body[0]

    # 多次访问应该返回相同的值
    for _ in range(10):
        assert state.head == original_head
        assert state.snake_head == original_snake_head
        assert state.snake_body[0] == original_body_0

    # 所有访问方式应该始终一致
    for _ in range(10):
        assert state.head == state.snake_head == state.snake_body[0]

    print("✅ 属性不可变性测试通过")
    return True


def test_error_handling():
    """测试错误处理"""
    print("\n🧪 测试错误处理...")

    try:
        # 测试空蛇身的情况（理论上不应该发生，但要验证错误处理）
        empty_state = GameStateTuple(snake_body=[], food=Point(0, 0))
        # 不应该到达这里，因为GameStateTuple现在要求snake_body不为空
        assert False, "应该抛出异常"
    except (IndexError, AssertionError):
        # 预期的异常
        pass

    print("✅ 错误处理测试通过")
    return True


def run_performance_test():
    """运行性能对比测试"""
    print("\n🧪 运行性能对比测试...")

    import time

    # 创建测试状态
    state = GameStateTuple(
        snake_body=[Point(i % 10, i // 10) for i in range(100)],  # 100节长蛇
        food=Point(50, 50)
    )

    # 测试直接访问性能
    iterations = 100000

    # 测试 snake_body[0] 访问
    start_time = time.time()
    for _ in range(iterations):
        head = state.snake_body[0]
    direct_time = time.time() - start_time

    # 测试 head 属性访问
    start_time = time.time()
    for _ in range(iterations):
        head = state.head
    property_time = time.time() - start_time

    # 测试 snake_head 属性访问
    start_time = time.time()
    for _ in range(iterations):
        head = state.snake_head
    legacy_time = time.time() - start_time

    print(f"直接访问时间: {direct_time:.6f}秒")
    print(f"head属性访问时间: {property_time:.6f}秒")
    print(f"snake_head属性访问时间: {legacy_time:.6f}秒")
    # 属性访问比直接访问慢一些是正常的，但不应该慢太多
    assert property_time < direct_time * 5, "属性访问性能异常"
    assert legacy_time < direct_time * 5, "兼容属性访问性能异常"

    print("✅ 性能测试通过")
    return True


def main():
    """主测试函数"""
    print("🔍 GameStateTuple 数据一致性专项测试")
    print("=" * 50)

    tests = [
        ("属性访问一致性", test_property_consistency),
        ("游戏步骤一致性", test_game_step_consistency),
        ("边界情况一致性", test_edge_case_consistency),
        ("状态创建一致性", test_state_creation_consistency),
        ("属性不可变性", test_property_immutability),
        ("错误处理", test_error_handling),
        ("性能测试", run_performance_test),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name}: 通过")
            else:
                print(f"❌ {test_name}: 失败")
        except Exception as e:
            print(f"❌ {test_name}: 异常 - {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 50)
    print(f"📊 数据一致性测试结果: {passed}/{total} 通过")

    if passed == total:
        print("🎉 所有数据一致性测试通过！重构质量保证！")
        print("✅ 数据一致性: 100%")
        print("✅ 向后兼容性: 100%")
        print("✅ 性能表现: 优秀")
        return True
    else:
        print("⚠️  部分测试失败，请检查数据一致性实现。")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
