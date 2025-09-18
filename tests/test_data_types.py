"""
测试所有数据类型和类型注解
验证函数的类型注解正确性和数据类型处理
"""

import numpy as np
from typing import Dict, List, Tuple, Union, Optional
from snake_core import (
    get_new_direction,
    get_new_head_position,
    check_collision,
    state_to_grid,
    grid_to_state,
    snake_game_step,
    generate_random_food,
    create_initial_state
)


def test_function_signatures():
    """测试函数签名和类型注解"""
    print("=== 测试函数签名和类型注解 ===")

    # 测试函数是否能正常导入和调用（类型检查）
    test_cases = [
        {
            'name': 'get_new_direction',
            'func': get_new_direction,
            'args': ('up', 'straight'),
            'expected_type': str
        },
        {
            'name': 'get_new_head_position',
            'func': get_new_head_position,
            'args': ((5, 5), 'right'),
            'expected_type': tuple
        },
        {
            'name': 'check_collision',
            'func': check_collision,
            'args': ((5, 5), [(4, 5)], 10, 10),
            'expected_type': tuple
        },
        {
            'name': 'state_to_grid',
            'func': state_to_grid,
            'args': (10, 10, [(4, 5)], (5, 5), (7, 5)),
            'expected_type': np.ndarray
        },
        {
            'name': 'generate_random_food',
            'func': lambda grid: generate_random_food(grid),
            'args': (state_to_grid(10, 10, [(4, 5)], (5, 5), (7, 5)),),
            'expected_type': tuple
        },
        {
            'name': 'create_initial_state',
            'func': create_initial_state,
            'args': (10, 10),
            'expected_type': np.ndarray
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            result = case['func'](*case['args'])

            # 检查返回类型
            if isinstance(result, case['expected_type']):
                print(f"✅ {case['name']}: 返回类型正确")
                success_count += 1
            else:
                print(f"❌ {case['name']}: 返回类型错误，期望{case['expected_type']}，实际{type(result)}")

        except Exception as e:
            print(f"❌ {case['name']}: 调用失败 {type(e).__name__}: {e}")

    print(f"\n📊 函数签名测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_type_annotations_completeness():
    """测试类型注解的完整性"""
    print("\n=== 测试类型注解的完整性 ===")

    # 检查主要函数是否有完整的类型注解
    functions_with_annotations = [
        'get_new_direction',
        'get_new_head_position',
        'check_collision',
        'state_to_grid',
        'grid_to_state',
        'snake_game_step',
        'generate_random_food',
        'create_initial_state'
    ]

    # 这里我们通过检查函数的__annotations__属性来验证类型注解
    success_count = 0

    # 创建函数名到函数对象的映射
    function_map = {
        'get_new_direction': get_new_direction,
        'get_new_head_position': get_new_head_position,
        'check_collision': check_collision,
        'state_to_grid': state_to_grid,
        'grid_to_state': grid_to_state,
        'snake_game_step': snake_game_step,
        'generate_random_food': generate_random_food,
        'create_initial_state': create_initial_state
    }

    for func_name in functions_with_annotations:
        try:
            func = function_map.get(func_name)
            if func and hasattr(func, '__annotations__'):
                annotations = func.__annotations__
                if annotations:  # 有类型注解
                    print(f"✅ {func_name}: 有类型注解 ({len(annotations)}个)")
                    success_count += 1
                else:
                    print(f"❌ {func_name}: 缺少类型注解")
            else:
                print(f"❌ {func_name}: 无法检查类型注解")
        except Exception as e:
            print(f"❌ {func_name}: 检查异常 {type(e).__name__}: {e}")

    print(f"\n📊 类型注解完整性测试: {success_count}/{len(functions_with_annotations)} 通过")
    return success_count == len(functions_with_annotations)


def test_parameter_type_validation():
    """测试参数类型验证"""
    print("\n=== 测试参数类型验证 ===")

    test_cases = [
        {
            'func': get_new_direction,
            'args': (123, 'straight'),  # 非字符串方向
            'expected_exception': TypeError
        },
        {
            'func': get_new_direction,
            'args': ('up', 456),  # 非字符串动作
            'expected_exception': TypeError
        },
        {
            'func': get_new_head_position,
            'args': ([5, 5], 'right'),  # 非元组头部
            'expected_exception': TypeError
        },
        {
            'func': get_new_head_position,
            'args': ((5, 5), 789),  # 非字符串方向
            'expected_exception': TypeError
        },
        {
            'func': check_collision,
            'args': ((5, 5), (4, 5), 10, 10),  # 非列表身体
            'expected_exception': TypeError
        },
        {
            'func': grid_to_state,
            'args': ([[1, 0], [0, 1]]),  # 非numpy数组
            'expected_exception': TypeError
        }
    ]

    success_count = 0

    for i, case in enumerate(test_cases):
        try:
            result = case['func'](*case['args'])
            print(f"❌ 测试{i+1}: 期望异常，但返回了结果")
        except case['expected_exception'] as e:
            print(f"✅ 测试{i+1}: 正确抛出{case['expected_exception'].__name__}")
            success_count += 1
        except Exception as e:
            print(f"❌ 测试{i+1}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 参数类型验证测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_return_type_consistency():
    """测试返回类型的一致性"""
    print("\n=== 测试返回类型的一致性 ===")

    test_cases = [
        {
            'name': 'snake_game_step (grid mode)',
            'func': lambda grid, direction, action: snake_game_step(grid_to_state(grid), 10, 10, direction, action),
            'args': (state_to_grid(10, 10, [(4, 5)], (5, 5), (7, 5)), 'right', 'straight'),
            'expected_type': tuple,
            'check_elements': lambda x: len(x) == 3 and hasattr(x[0], 'snake_body')
        },
        {
            'name': 'create_initial_state (grid)',
            'func': create_initial_state,
            'args': (8, 6),
            'expected_type': np.ndarray,
            'check_elements': lambda x: isinstance(x, np.ndarray)
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            result = case['func'](*case['args'])

            if isinstance(result, case['expected_type']) and case['check_elements'](result):
                print(f"✅ {case['name']}: 返回类型一致")
                success_count += 1
            else:
                print(f"❌ {case['name']}: 返回类型不一致")

        except Exception as e:
            print(f"❌ {case['name']}: 调用异常 {type(e).__name__}: {e}")

    print(f"\n📊 返回类型一致性测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_collection_types():
    """测试集合类型处理"""
    print("\n=== 测试集合类型处理 ===")

    test_cases = [
        {
            'name': '空列表身体',
            'func': check_collision,
            'args': ((5, 5), [], 10, 10),
            'expected_success': True
        },
        {
            'name': '单元素元组坐标',
            'func': get_new_head_position,
            'args': ((5, 5), 'right'),
            'expected_success': True
        },
        {
            'name': '多元素身体列表',
            'func': check_collision,
            'args': ((5, 5), [(4, 5), (3, 5), (2, 5)], 10, 10),
            'expected_success': True
        },
        {
            'name': 'numpy数组网格',
            'func': grid_to_state,
            'args': (np.array([[0, 1, 0], [0, 2, 0], [0, 0, 3]]),),
            'expected_success': True
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            result = case['func'](*case['args'])
            if case['expected_success']:
                print(f"✅ {case['name']}: 集合类型处理正确")
                success_count += 1
            else:
                print(f"❌ {case['name']}: 期望失败但成功了")
        except Exception as e:
            if not case['expected_success']:
                print(f"✅ {case['name']}: 正确处理异常情况")
                success_count += 1
            else:
                print(f"❌ {case['name']}: 意外异常 {type(e).__name__}: {e}")

    print(f"\n📊 集合类型处理测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_optional_parameters():
    """测试可选参数处理"""
    print("\n=== 测试可选参数处理 ===")

    test_cases = [
        {
            'name': 'snake_game_step默认参数',
            'func': lambda grid, direction, action: snake_game_step(grid_to_state(grid), 10, 10, direction, action),
            'args': (state_to_grid(10, 10, [(4, 5)], (5, 5), (7, 5)), 'right', 'straight'),
            'expected_success': True
        },
        {
            'name': 'create_initial_state默认参数',
            'func': create_initial_state,
            'args': (),
            'expected_success': True
        },
        {
            'name': 'snake_game_step自定义max_starvation_steps',
            'func': lambda grid, direction, action, steps, score, last_food_steps, max_starvation_steps: snake_game_step(grid_to_state(grid), 10, 10, direction, action, steps, score, last_food_steps, max_starvation_steps),
            'args': (state_to_grid(10, 10, [(4, 5)], (5, 5), (7, 5)), 'right', 'straight', 5, 0, 0, 50),
            'expected_success': True
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            result = case['func'](*case['args'])
            if case['expected_success']:
                print(f"✅ {case['name']}: 可选参数处理正确")
                success_count += 1
            else:
                print(f"❌ {case['name']}: 期望失败但成功了")
        except Exception as e:
            if not case['expected_success']:
                print(f"✅ {case['name']}: 正确处理异常情况")
                success_count += 1
            else:
                print(f"❌ {case['name']}: 意外异常 {type(e).__name__}: {e}")

    print(f"\n📊 可选参数处理测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


if __name__ == "__main__":
    print("📝 开始测试数据类型和类型注解")
    print("=" * 50)

    test1_passed = test_function_signatures()
    test2_passed = test_type_annotations_completeness()
    test3_passed = test_parameter_type_validation()
    test4_passed = test_return_type_consistency()
    test5_passed = test_collection_types()
    test6_passed = test_optional_parameters()

    print("\n" + "=" * 50)
    print("📊 数据类型测试总结:")

    all_tests = [test1_passed, test2_passed, test3_passed, test4_passed, test5_passed, test6_passed]
    passed_count = sum(all_tests)

    print(f"✅ 通过: {passed_count}/{len(all_tests)}")

    if passed_count == len(all_tests):
        print("🎉 所有数据类型测试通过！")
        print("📝 类型注解完整且数据类型处理正确！")
    else:
        print("⚠️  部分数据类型测试失败，需要检查类型处理逻辑。")

    print("\n🔍 测试覆盖:")
    print("- 函数签名和类型注解正确性")
    print("- 类型注解的完整性")
    print("- 参数类型验证")
    print("- 返回类型一致性")
    print("- 集合类型处理")
    print("- 可选参数处理")
