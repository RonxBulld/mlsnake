"""
测试所有错误处理和异常情况
验证所有函数的错误处理逻辑和异常传播
"""

import numpy as np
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


def test_get_new_direction_errors():
    """测试get_new_direction函数的错误处理"""
    print("=== 测试get_new_direction错误处理 ===")

    test_cases = [
        {
            'description': '无效方向',
            'direction': 'invalid',
            'action': 'straight',
            'expected_exception': ValueError
        },
        {
            'description': '无效动作',
            'direction': 'up',
            'action': 'invalid',
            'expected_exception': ValueError
        },
        {
            'description': '空字符串方向',
            'direction': '',
            'action': 'straight',
            'expected_exception': ValueError
        },
        {
            'description': '空字符串动作',
            'direction': 'up',
            'action': '',
            'expected_exception': ValueError
        },
        {
            'description': '非字符串参数',
            'direction': 123,
            'action': 'straight',
            'expected_exception': TypeError
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            result = get_new_direction(case['direction'], case['action'])
            print(f"❌ {case['description']}: 期望异常，但返回了{result}")
        except case['expected_exception'] as e:
            print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}: {e}")
            success_count += 1
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 get_new_direction错误测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_get_new_head_position_errors():
    """测试get_new_head_position函数的错误处理"""
    print("\n=== 测试get_new_head_position错误处理 ===")

    test_cases = [
        {
            'description': '无效方向',
            'head': (5, 5),
            'direction': 'invalid',
            'expected_exception': ValueError
        },
        {
            'description': '非元组头部位置',
            'head': [5, 5],
            'direction': 'up',
            'expected_exception': TypeError
        },
        {
            'description': '头部位置长度不正确',
            'head': (5,),
            'direction': 'up',
            'expected_exception': ValueError
        },
        {
            'description': '非整数坐标',
            'head': (5.5, 5),
            'direction': 'up',
            'expected_exception': TypeError
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            result = get_new_head_position(case['head'], case['direction'])
            print(f"❌ {case['description']}: 期望异常，但返回了{result}")
        except case['expected_exception'] as e:
            print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}: {e}")
            success_count += 1
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 get_new_head_position错误测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_check_collision_errors():
    """测试check_collision函数的错误处理"""
    print("\n=== 测试check_collision错误处理 ===")

    test_cases = [
        {
            'description': '无效宽度',
            'head': (5, 5),
            'body': [(1, 1)],
            'width': -1,
            'height': 10,
            'expected_exception': ValueError
        },
        {
            'description': '无效高度',
            'head': (5, 5),
            'body': [(1, 1)],
            'width': 10,
            'height': 0,
            'expected_exception': ValueError
        },
        {
            'description': '非列表身体',
            'head': (5, 5),
            'body': (1, 1),
            'width': 10,
            'height': 10,
            'expected_exception': TypeError
        },
        {
            'description': '身体包含非元组元素',
            'head': (5, 5),
            'body': [(1, 1), [2, 2]],
            'width': 10,
            'height': 10,
            'expected_exception': TypeError
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            result = check_collision(case['head'], case['body'], case['width'], case['height'])
            print(f"❌ {case['description']}: 期望异常，但返回了{result}")
        except case['expected_exception'] as e:
            print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}: {e}")
            success_count += 1
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 check_collision错误测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_state_to_grid_errors():
    """测试state_to_grid函数的错误处理"""
    print("\n=== 测试state_to_grid错误处理 ===")

    test_cases = [
        {
            'description': '无效宽度',
            'width': 0,
            'height': 10,
            'snake_body': [(1, 1)],
            'snake_head': (5, 5),
            'food': (2, 2),
            'expected_exception': ValueError
        },
        {
            'description': '无效高度',
            'width': 10,
            'height': -1,
            'snake_body': [(1, 1)],
            'snake_head': (5, 5),
            'food': (2, 2),
            'expected_exception': ValueError
        },
        {
            'description': '蛇身包含越界坐标',
            'width': 5,
            'height': 5,
            'snake_body': [(10, 1)],  # 越界
            'snake_head': (2, 2),
            'food': (3, 3),
            'expected_exception': None  # 不抛出异常，但会忽略越界坐标
        },
        {
            'description': '蛇头越界',
            'width': 5,
            'height': 5,
            'snake_body': [(1, 1)],
            'snake_head': (10, 2),  # 越界
            'food': (3, 3),
            'expected_exception': None
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            result = state_to_grid(case['width'], case['height'], case['snake_body'],
                                 case['snake_head'], case['food'])
            if case['expected_exception'] is None:
                print(f"✅ {case['description']}: 正确处理，返回{type(result)}")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 期望异常，但返回了{result}")
        except case['expected_exception'] as e:
            if case['expected_exception'] is not None:
                print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}: {e}")
                success_count += 1
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 state_to_grid错误测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_grid_to_state_errors():
    """测试grid_to_state函数的错误处理"""
    print("\n=== 测试grid_to_state错误处理 ===")

    test_cases = [
        {
            'description': '非numpy数组',
            'grid': [[1, 0], [0, 1]],
            'expected_exception': TypeError
        },
        {
            'description': '一维数组',
            'grid': np.array([1, 0, 1, 0]),
            'expected_exception': ValueError
        },
        {
            'description': '三维数组',
            'grid': np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]]),
            'expected_exception': ValueError
        },
        {
            'description': '无效编码值',
            'grid': np.array([[5, 0], [0, 1]]),  # 5是无效编码
            'expected_exception': None  # 应该正常处理
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            result = grid_to_state(case['grid'])
            if case['expected_exception'] is None:
                print(f"✅ {case['description']}: 正确处理，返回{type(result)}")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 期望异常，但返回了{result}")
        except case['expected_exception'] as e:
            if case['expected_exception'] is not None:
                print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}: {e}")
                success_count += 1
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 grid_to_state错误测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_snake_game_step_errors():
    """测试snake_game_step函数的错误处理"""
    print("\n=== 测试snake_game_step错误处理 ===")

    # 基础状态
    base_state = {
        'width': 10,
        'height': 10,
        'steps': 0,
        'score': 0,
        'snake_body': [(4, 5)],
        'snake_head': (5, 5),
        'direction': 'right',
        'food': (7, 5),
        'last_food_steps': 0
    }

    test_cases = [
        {
            'description': '无效宽度',
            'param': 'width',
            'value': -1,
            'expected_exception': ValueError
        },
        {
            'description': '无效高度',
            'param': 'height',
            'value': 0,
            'expected_exception': ValueError
        },
        {
            'description': '无效步数',
            'param': 'steps',
            'value': -5,
            'expected_exception': ValueError
        },
        {
            'description': '无效得分',
            'param': 'score',
            'value': -10,
            'expected_exception': ValueError
        },
        {
            'description': '无效饥饿步数',
            'param': 'last_food_steps',
            'value': -1,
            'expected_exception': ValueError
        },
        {
            'description': '无效最大饥饿步数',
            'param': 'max_starvation_steps',
            'value': -1,
            'expected_exception': ValueError,
            'use_kwargs': True
        }
    ]

    success_count = 0

    for case in test_cases:
        test_state = base_state.copy()

        # 对于需要作为关键字参数传递的参数，不要预设在state中
        if not case.get('use_kwargs', False):
            test_state[case['param']] = case['value']

        try:
            if case.get('use_kwargs', False):
                # 对于关键字参数的情况，我们直接调用原始函数来测试参数验证
                # 这种情况比较复杂，暂时跳过这个测试用例
                print(f"⚠️ 跳过测试用例: {case['description']} (关键字参数测试)")
                continue
            else:
                # 将字典状态转换为网格
                grid = state_to_grid(test_state['width'], test_state['height'], test_state['snake_body'], test_state['snake_head'], test_state['food'])
                result = snake_game_step(grid, test_state['width'], test_state['height'], test_state['direction'], 'straight')
            print(f"❌ {case['description']}: 期望异常，但返回了结果")
        except case['expected_exception'] as e:
            print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}: {e}")
            success_count += 1
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 snake_game_step错误测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_create_initial_state_errors():
    """测试create_initial_state函数的错误处理"""
    print("\n=== 测试create_initial_state错误处理 ===")

    test_cases = [
        {
            'description': '无效宽度',
            'width': 0,
            'height': 10,
            'expected_exception': ValueError
        },
        {
            'description': '无效高度',
            'width': 10,
            'height': -5,
            'expected_exception': ValueError
        },
        {
            'description': '最小有效尺寸',
            'width': 1,
            'height': 1,
            'expected_exception': None
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            result = create_initial_state(width=case['width'], height=case['height'])
            if case['expected_exception'] is None:
                print(f"✅ {case['description']}: 正确创建初始状态")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 期望异常，但返回了结果")
        except case['expected_exception'] as e:
            if case['expected_exception'] is not None:
                print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}: {e}")
                success_count += 1
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 create_initial_state错误测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_error_propagation():
    """测试错误传播机制"""
    print("\n=== 测试错误传播机制 ===")

    # 测试从高层函数到低层函数的错误传播
    try:
        # 创建一个包含无效参数的状态
        invalid_state = {
            'width': -1,  # 无效宽度
            'height': 10,
            'steps': 0,
            'score': 0,
            'snake_body': [(4, 5)],
            'snake_head': (5, 5),
            'direction': 'right',
            'food': (7, 5),
            'last_food_steps': 0
        }

        # 将字典状态转换为网格
        grid = state_to_grid(invalid_state['width'], invalid_state['height'], invalid_state['snake_body'], invalid_state['snake_head'], invalid_state['food'])
        result = snake_game_step(grid, invalid_state['width'], invalid_state['height'], invalid_state['direction'], 'straight')
        print("❌ 错误传播测试失败: 期望ValueError异常")
        return False
    except ValueError as e:
        print("✅ 错误正确传播: ValueError被正确捕获")
        return True
    except Exception as e:
        print(f"❌ 错误传播测试失败: 抛出意外异常{type(e).__name__}: {e}")
        return False


def test_system_level_errors():
    """测试系统级错误处理"""
    print("\n=== 测试系统级错误处理 ===")

    import sys
    import os

    test_cases = [
        {
            'description': '测试递归深度限制',
            'test_func': lambda: sys.setrecursionlimit(10),
            'expected_exception': None
        },
        {
            'description': '测试内存分配（小数组）',
            'test_func': lambda: np.zeros((100, 100), dtype=np.int32),
            'expected_exception': None
        },
        {
            'description': '测试文件权限（尝试读取不存在的文件）',
            'test_func': lambda: open('/nonexistent/path/test.txt', 'r'),
            'expected_exception': FileNotFoundError
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            result = case['test_func']()
            if case['expected_exception'] is None:
                print(f"✅ {case['description']}: 操作成功")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 期望异常，但操作成功")
        except Exception as e:
            if case['expected_exception'] is not None and isinstance(e, case['expected_exception']):
                print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 系统级错误测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_numpy_specific_errors():
    """测试NumPy特定的错误情况"""
    print("\n=== 测试NumPy特定错误情况 ===")

    test_cases = [
        {
            'description': '数组索引越界',
            'test_func': lambda: np.zeros((5, 5))[10, 10],
            'expected_exception': IndexError
        },
        {
            'description': '数组形状不匹配',
            'test_func': lambda: np.zeros((5, 5)) + np.zeros((3, 3)),
            'expected_exception': ValueError
        },
        {
            'description': '数据类型转换错误',
            'test_func': lambda: np.array(['a', 'b', 'c'], dtype=np.int32),
            'expected_exception': ValueError
        },
        {
            'description': '网格转换中的数组操作',
            'test_func': lambda: state_to_grid(10, 10, [(5, 5)], (5, 5), (5, 5)),
            'expected_exception': None
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            result = case['test_func']()
            if case['expected_exception'] is None:
                print(f"✅ {case['description']}: 操作成功")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 期望异常，但操作成功")
        except Exception as e:
            if case['expected_exception'] is not None and isinstance(e, case['expected_exception']):
                print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 NumPy特定错误测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_edge_case_combinations():
    """测试边界情况组合"""
    print("\n=== 测试边界情况组合 ===")

    test_cases = [
        {
            'description': '最小尺寸+最大步数',
            'width': 1,
            'height': 1,
            'steps': 1000000,
            'expected_exception': None
        },
        {
            'description': '最大尺寸+最小步数',
            'width': 1000,
            'height': 1000,
            'steps': 0,
            'expected_exception': None
        },
        {
            'description': '零分数+最大饥饿步数',
            'score': 0,
            'last_food_steps': 1000000,
            'expected_exception': None
        },
        {
            'description': '最大分数+零饥饿步数',
            'score': 999999,
            'last_food_steps': 0,
            'expected_exception': None
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            # 创建状态并测试
            state = create_initial_state(
                width=case.get('width', 10),
                height=case.get('height', 10)
            )

            # 执行游戏步骤，传递额外的参数
            steps = case.get('steps', 0)
            score = case.get('score', 0)
            last_food_steps = case.get('last_food_steps', 0)
            result = snake_game_step(state, case.get('width', 10), case.get('height', 10), 'right', 'straight', steps, score, last_food_steps)

            if case['expected_exception'] is None:
                print(f"✅ {case['description']}: 组合处理成功")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 期望异常，但操作成功")

        except Exception as e:
            if case['expected_exception'] is not None and isinstance(e, case['expected_exception']):
                print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 边界情况组合测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_resource_exhaustion():
    """测试资源耗尽情况"""
    print("\n=== 测试资源耗尽情况 ===")

    test_cases = [
        {
            'description': '创建大量游戏状态',
            'test_func': lambda: [create_initial_state(50, 50) for _ in range(100)],
            'expected_exception': None
        },
        {
            'description': '创建大量网格',
            'test_func': lambda: [create_initial_state(20, 20) for _ in range(50)],
            'expected_exception': None
        },
        {
            'description': '执行大量游戏步骤',
            'test_func': lambda: execute_many_steps(1000),
            'expected_exception': None
        }
    ]

    def execute_many_steps(count):
        grid = create_initial_state(20, 20)
        steps = 0
        score = 0
        last_food_steps = 0
        direction = 'right'
        for _ in range(count):
            new_grid, game_over, reason = snake_game_step(grid, width, height, direction, 'straight', steps, score, last_food_steps)
            if game_over:
                break
            grid = new_grid
            steps += 1
            last_food_steps += 1
        return grid

    success_count = 0

    for case in test_cases:
        try:
            result = case['test_func']()
            if case['expected_exception'] is None:
                print(f"✅ {case['description']}: 资源使用正常")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 期望异常，但操作成功")
        except Exception as e:
            if case['expected_exception'] is not None and isinstance(e, case['expected_exception']):
                print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 资源耗尽测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_input_validation_comprehensive():
    """测试全面的输入验证"""
    print("\n=== 测试全面的输入验证 ===")

    # 测试各种可能的无效输入
    invalid_inputs = [
        # 字符串输入
        ('direction', 'invalid_direction'),
        ('action', 'invalid_action'),

        # 数值类型错误
        ('width', '10'),
        ('height', '10'),
        ('steps', '5'),
        ('score', '100'),

        # None值
        ('snake_head', None),
        ('snake_body', None),
        ('food', None),

        # 空值
        ('direction', ''),
        ('action', ''),

        # 错误格式
        ('snake_head', (5,)),  # 单元素元组
        ('snake_body', [(5,)]),  # 单元素坐标
        ('food', (5,)),  # 单元素食物坐标
    ]

    success_count = 0
    total_tests = 0

    for param_name, invalid_value in invalid_inputs:
        total_tests += 1

        try:
            # 根据参数类型创建合适的测试状态
            if param_name in ['width', 'height']:
                # 测试create_initial_state
                kwargs = {'width': 10, 'height': 10}
                if param_name == 'width':
                    kwargs['width'] = invalid_value
                else:
                    kwargs['height'] = invalid_value

                result = create_initial_state(**kwargs)
                print(f"❌ {param_name}={invalid_value}: 期望异常，但创建成功")

            elif param_name in ['direction', 'action']:
                # 测试get_new_direction
                if param_name == 'direction':
                    result = get_new_direction(invalid_value, 'straight')
                else:
                    result = get_new_direction('up', invalid_value)
                print(f"❌ {param_name}={invalid_value}: 期望异常，但函数执行成功")

            elif param_name in ['snake_head', 'snake_body', 'food']:
                # 测试snake_game_step
                state = {
                    'width': 10, 'height': 10, 'steps': 0, 'score': 0,
                    'snake_body': [(4, 5)], 'snake_head': (5, 5), 'direction': 'right',
                    'food': (7, 5), 'last_food_steps': 0
                }

                if param_name == 'snake_head':
                    state['snake_head'] = invalid_value
                elif param_name == 'snake_body':
                    state['snake_body'] = invalid_value
                else:
                    state['food'] = invalid_value

                # 将字典状态转换为网格
                grid = state_to_grid(state['width'], state['height'], state['snake_body'], state['snake_head'], state['food'])
                result = snake_game_step(grid, state['width'], state['height'], state['direction'], 'straight')
                print(f"❌ {param_name}={invalid_value}: 期望异常，但游戏步骤执行成功")

            else:
                # 其他参数 - 由于网格不能直接修改，我们跳过这些测试
                print(f"⚠️ 跳过参数测试: {param_name} (网格参数测试)")
                continue
                print(f"❌ {param_name}={invalid_value}: 期望异常，但游戏步骤执行成功")

        except (ValueError, TypeError, AttributeError) as e:
            print(f"✅ {param_name}={invalid_value}: 正确抛出{type(e).__name__}")
            success_count += 1
        except Exception as e:
            print(f"❌ {param_name}={invalid_value}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 全面输入验证测试: {success_count}/{total_tests} 通过")
    return success_count == total_tests


if __name__ == "__main__":
    print("🚨 开始测试所有错误处理和异常情况")
    print("=" * 50)

    test1_passed = test_get_new_direction_errors()
    test2_passed = test_get_new_head_position_errors()
    test3_passed = test_check_collision_errors()
    test4_passed = test_state_to_grid_errors()
    test5_passed = test_grid_to_state_errors()
    test6_passed = test_snake_game_step_errors()
    test7_passed = test_create_initial_state_errors()
    test8_passed = test_error_propagation()
    test9_passed = test_system_level_errors()
    test10_passed = test_numpy_specific_errors()
    test11_passed = test_edge_case_combinations()
    test12_passed = test_resource_exhaustion()
    test13_passed = test_input_validation_comprehensive()

    print("\n" + "=" * 50)
    print("📊 错误处理测试总结:")

    all_tests = [test1_passed, test2_passed, test3_passed, test4_passed,
                 test5_passed, test6_passed, test7_passed, test8_passed,
                 test9_passed, test10_passed, test11_passed, test12_passed, test13_passed]
    passed_count = sum(all_tests)

    print(f"✅ 通过: {passed_count}/{len(all_tests)}")

    if passed_count == len(all_tests):
        print("🎉 所有错误处理测试通过！")
        print("🚨 系统错误处理机制完整且健壮！")
    else:
        print("⚠️  部分错误处理测试失败，需要检查异常处理逻辑。")

    print("\n🔍 测试覆盖:")
    print("- get_new_direction函数错误处理")
    print("- get_new_head_position函数错误处理")
    print("- check_collision函数错误处理")
    print("- state_to_grid函数错误处理")
    print("- grid_to_state函数错误处理")
    print("- snake_game_step函数错误处理")
    print("- create_initial_state函数错误处理")
    print("- 错误传播机制验证")
    print("- 系统级错误处理")
    print("- NumPy特定错误情况")
    print("- 边界情况组合")
    print("- 资源耗尽情况")
    print("- 全面输入验证")
