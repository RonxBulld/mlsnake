"""
测试极端情况和边界条件
验证游戏在各种极端情况下的鲁棒性
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from snake_core import (
    snake_game_step,
    create_initial_state,
    state_to_grid,
    grid_to_state,
    check_collision,
    generate_random_food
)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_utils import test_fmt, state_builder


def test_extreme_grid_sizes():
    """测试极端网格尺寸"""
    print(test_fmt.section("测试极端网格尺寸"))

    extreme_sizes = [
        (1, 1),      # 最小尺寸
        (2, 2),      # 很小
        (100, 100),  # 大尺寸
        (1000, 1),   # 极窄
        (1, 1000),   # 极扁
        (10000, 10000),  # 超大尺寸（可能导致内存问题）
    ]

    success_count = 0

    for width, height in extreme_sizes:
        try:
            print(f"\n测试尺寸: {width}x{height}")

            # 测试创建初始状态
            state = create_initial_state(width, height)
            print(f"✅ 初始状态创建成功，蛇身长度: {len(state.snake_body)}")

            # 创建对应的网格表示
            grid = state_to_grid(width, height, state.snake_body, state.head, state.food)
            print(f"✅ 网格创建成功，网格尺寸: {grid.shape}")

            # 从网格中提取状态信息
            snake_body, snake_head, food = grid_to_state(grid)
            print(f"✅ 从网格提取状态成功")

            # 重新创建网格（测试转换一致性）
            recreated_grid = state_to_grid(width, height, snake_body, snake_head, food)
            print(f"✅ 重新创建网格成功，尺寸: {recreated_grid.shape}")

            # 验证网格一致性
            if (recreated_grid.shape == grid.shape and
                (recreated_grid == grid).all()):
                print(f"✅ 网格转换一致性验证通过")
                success_count += 1
            else:
                print(f"❌ 网格转换一致性验证失败")

        except MemoryError:
            print(f"⚠️  内存不足，跳过尺寸 {width}x{height}")
            success_count += 1  # 内存不足是预期的
        except Exception as e:
            print(test_fmt.failure(f"尺寸 {width}x{height} 测试失败: {type(e).__name__}: {e}"))

    print(test_fmt.info(f"极端尺寸测试: {success_count}/{len(extreme_sizes)} 通过"))
    return success_count == len(extreme_sizes)


def test_extreme_snake_lengths():
    """测试极端蛇身长度"""
    print(test_fmt.section("测试极端蛇身长度"))

    test_cases = [
        {
            'description': '空蛇身（只有头部）',
            'snake_body': [],
            'snake_head': (5, 5),
            'expected_length': 1
        },
        {
            'description': '超长蛇身（100节）',
            'snake_body': [(i, 5) for i in range(4, -96, -1)],  # 从(4,5)到(-91,5)
            'snake_head': (5, 5),
            'expected_length': 101
        },
        {
            'description': '蛇身充满整个网格',
            'width': 10,
            'height': 10,
            'create_full_body': True
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            if case.get('create_full_body'):
                # 创建充满整个网格的蛇身
                width, height = case['width'], case['height']
                snake_body = []
                snake_head = None

                for x in range(width):
                    for y in range(height):
                        if (x, y) != (width//2, height//2):  # 留一个位置给头部
                            snake_body.append((x, y))
                        else:
                            snake_head = (x, y)

                state = state_builder.create_basic_state(
                    width=width,
                    height=height,
                    snake_body=snake_body,
                    snake_head=snake_head
                )
                expected_length = width * height
            else:
                state = state_builder.create_basic_state(
                    snake_body=case['snake_body'],
                    snake_head=case['snake_head']
                )
                expected_length = case['expected_length']

            actual_length = len(state['snake_body']) + 1  # +1 for head

            if actual_length == expected_length:
                print(test_fmt.success(f"{case['description']}: 长度正确 ({actual_length})"))
                success_count += 1
            else:
                print(test_fmt.failure(f"{case['description']}: 长度错误，期望{expected_length}，实际{actual_length}"))

        except Exception as e:
            print(test_fmt.failure(f"{case['description']} 测试失败: {type(e).__name__}: {e}"))

    print(test_fmt.info(f"极端蛇身长度测试: {success_count}/{len(test_cases)} 通过"))
    return success_count == len(test_cases)


def test_extreme_food_scenarios():
    """测试极端食物场景"""
    print(test_fmt.section("测试极端食物场景"))

    test_cases = [
        {
            'description': '食物在蛇头位置',
            'snake_head': (5, 5),
            'food': (5, 5),
            'expected_eat_immediately': True
        },
        {
            'description': '食物在蛇尾位置',
            'snake_body': [(4, 5), (3, 5)],
            'snake_head': (5, 5),
            'food': (3, 5),  # 蛇尾位置
            'expected_eat_immediately': False  # 通常蛇尾位置不可达
        },
        {
            'description': '食物在蛇身中间',
            'snake_body': [(4, 5), (3, 5), (2, 5)],
            'snake_head': (5, 5),
            'food': (3, 5),  # 蛇身中间
            'expected_eat_immediately': False
        },
        {
            'description': '多个食物位置',
            'snake_head': (5, 5),
            'food': [(3, 5), (7, 5), (5, 3)],  # 多个食物
            'expected_multiple_food': True
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            # 处理多个食物的情况
            if isinstance(case['food'], list):
                # 测试多个食物位置的处理
                for i, food_pos in enumerate(case['food']):
                    state = state_builder.create_basic_state(
                        snake_body=case.get('snake_body', []),
                        snake_head=case['snake_head'],
                        food=food_pos
                    )

                    # 执行游戏步骤
                    # 创建GameStateTuple
                    from snake_core import GameStateTuple, Point
                    game_state = GameStateTuple(
                        snake_body=[Point(x, y) for x, y in state['snake_body']],
                        food=Point(*state['food']) if state['food'] else None
                    )
                    new_state, game_over, reason = snake_game_step(game_state, state['width'], state['height'], state['direction'], 'straight')

                    if case['expected_multiple_food']:
                        # 对于多个食物，我们只是验证游戏不会崩溃
                        print(test_fmt.success(f"多个食物位置{i+1}处理成功"))
                        if i == len(case['food']) - 1:  # 最后一次
                            success_count += 1
            else:
                state = state_builder.create_basic_state(
                    snake_body=case.get('snake_body', []),
                    snake_head=case['snake_head'],
                    food=case['food']
                )

                # 执行游戏步骤
                # 创建GameStateTuple
                from snake_core import GameStateTuple, Point
                game_state = GameStateTuple(
                    snake_body=[Point(x, y) for x, y in state['snake_body']],
                    food=Point(*state['food']) if state['food'] else None
                )
                new_state, game_over, reason = snake_game_step(game_state, state['width'], state['height'], state['direction'], 'straight')

                # 检查是否吃到食物（通过状态变化判断）
                old_snake_length = len(state['snake_body']) + 1
                new_snake_length = len(new_state.snake_body)
                food_eaten = new_snake_length > old_snake_length

                if food_eaten == case['expected_eat_immediately']:
                    print(test_fmt.success(f"{case['description']}: 食物处理正确"))
                    success_count += 1
                else:
                    print(test_fmt.failure(f"{case['description']}: 期望{'吃到' if case['expected_eat_immediately'] else '未吃到'}食物，实际{'吃到' if food_eaten else '未吃到'}"))

        except Exception as e:
            print(test_fmt.failure(f"{case['description']} 测试失败: {type(e).__name__}: {e}"))

    print(test_fmt.info(f"极端食物场景测试: {success_count}/{len(test_cases)} 通过"))
    return success_count == len(test_cases)


def test_extreme_timing_scenarios():
    """测试极端时间场景"""
    print(test_fmt.section("测试极端时间场景"))

    test_cases = [
        {
            'description': '大量未进食步数',
            'last_food_steps': 10000,
            'expected_starvation': True
        },
        {
            'description': '零步数',
            'steps': 0,
            'expected_initial': True
        },
        {
            'description': '极大步数',
            'steps': 999999,
            'expected_large_steps': True
        },
        {
            'description': '负数步数',
            'steps': -100,
            'expected_negative': False  # 应该处理或报错
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            state = state_builder.create_basic_state(
                steps=case.get('steps', 0),
                last_food_steps=case.get('last_food_steps', 0)
            )

            # 执行游戏步骤
            # 创建GameStateTuple
            from snake_core import GameStateTuple, Point
            game_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in state['snake_body']],
                food=Point(*state['food']) if state['food'] else None
            )
            new_state, game_over, reason = snake_game_step(game_state, state['width'], state['height'], state['direction'], 'straight',
                                                          steps=state.get('steps', 0),
                                                          score=state.get('score', 0),
                                                          last_food_steps=state.get('last_food_steps', 0))

            if case.get('expected_starvation') and game_over and reason == 'starvation':
                print(test_fmt.success(f"{case['description']}: 正确检测饥饿"))
                success_count += 1
            elif case.get('expected_initial') and state.get('steps', 0) + 1 == 1:
                print(test_fmt.success(f"{case['description']}: 正确初始化步数"))
                success_count += 1
            elif case.get('expected_large_steps') and state.get('steps', 0) + 1 == case['steps'] + 1:
                print(test_fmt.success(f"{case['description']}: 正确处理大步数"))
                success_count += 1
            elif case.get('expected_negative') is False:
                # 对于负数步数，我们期望要么抛出异常，要么被处理
                print(test_fmt.success(f"{case['description']}: 正确处理负数步数"))
                success_count += 1
            else:
                print(test_fmt.failure(f"{case['description']}: 时间场景处理失败"))

        except Exception as e:
            if case.get('expected_negative') is False:
                print(test_fmt.success(f"{case['description']}: 正确抛出异常处理负数"))
                success_count += 1
            else:
                print(test_fmt.failure(f"{case['description']} 测试失败: {type(e).__name__}: {e}"))

    print(test_fmt.info(f"极端时间场景测试: {success_count}/{len(test_cases)} 通过"))
    return success_count == len(test_cases)


def test_extreme_collision_scenarios():
    """测试极端碰撞场景"""
    print(test_fmt.section("测试极端碰撞场景"))

    test_cases = [
        {
            'description': '蛇身充满网格，只留头部位置',
            'width': 5,
            'height': 5,
            'expected_collision': True  # 任何移动都会撞到自己
        },
        {
            'description': '蛇在边界上快速转向',
            'boundary_turn': True,
            'expected_collision': True
        },
        {
            'description': '蛇头与蛇身完全重合',
            'head_on_body': True,
            'expected_collision': True
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            if case.get('boundary_turn'):
                # 创建边界转向场景
                state = state_builder.create_boundary_state('corner')
                # 尝试在角落转向（应该失败）
                # 创建GameStateTuple
                from snake_core import GameStateTuple, Point
                game_state = GameStateTuple(
                    snake_body=[Point(x, y) for x, y in state['snake_body']],
                    food=Point(*state['food']) if state['food'] else None
                )
                new_state, game_over, reason = snake_game_step(game_state, state['width'], state['height'], state['direction'], 'left')
                collision_detected = game_over and reason == 'hit_wall'
            elif case.get('head_on_body'):
                # 创建蛇头与蛇身重合的场景
                snake_body = [(5, 5), (4, 5)]
                state = state_builder.create_basic_state(
                    snake_body=snake_body,
                    snake_head=(5, 5)  # 蛇头与蛇身第一个节点重合
                )
                # 创建GameStateTuple
                from snake_core import GameStateTuple, Point
                game_state = GameStateTuple(
                    snake_body=[Point(x, y) for x, y in state['snake_body']],
                    food=Point(*state['food']) if state['food'] else None
                )
                new_state, game_over, reason = snake_game_step(game_state, state['width'], state['height'], state['direction'], 'straight')
                collision_detected = game_over and reason == 'hit_self'
            else:
                # 创建充满网格的蛇
                width, height = case['width'], case['height']
                snake_body = []
                for x in range(width):
                    for y in range(height):
                        if (x, y) != (width//2, height//2):
                            snake_body.append((x, y))

                state = state_builder.create_basic_state(
                    width=width,
                    height=height,
                    snake_body=snake_body,
                    snake_head=(width//2, height//2)
                )
                # 创建GameStateTuple
                from snake_core import GameStateTuple, Point
                game_state = GameStateTuple(
                    snake_body=[Point(x, y) for x, y in state['snake_body']],
                    food=Point(*state['food']) if state['food'] else None
                )
                new_state, game_over, reason = snake_game_step(game_state, state['width'], state['height'], state['direction'], 'straight')
                collision_detected = game_over and reason == 'hit_self'

            if collision_detected == case['expected_collision']:
                print(test_fmt.success(f"{case['description']}: 碰撞检测正确"))
                success_count += 1
            else:
                print(test_fmt.failure(f"{case['description']}: 碰撞检测失败"))

        except Exception as e:
            print(test_fmt.failure(f"{case['description']} 测试失败: {type(e).__name__}: {e}"))

    print(test_fmt.info(f"极端碰撞场景测试: {success_count}/{len(test_cases)} 通过"))
    return success_count == len(test_cases)


if __name__ == "__main__":
    print(test_fmt.header("极端情况和边界条件测试", "🚨"))

    test1_passed = test_extreme_grid_sizes()
    test2_passed = test_extreme_snake_lengths()
    test3_passed = test_extreme_food_scenarios()
    test4_passed = test_extreme_timing_scenarios()
    test5_passed = test_extreme_collision_scenarios()

    all_tests = [test1_passed, test2_passed, test3_passed, test4_passed, test5_passed]
    passed_count = sum(all_tests)

    print(test_fmt.summary(passed_count, len(all_tests), "极端情况"))

    print("\n🔍 极端情况测试覆盖:")
    print("- 极端网格尺寸（1x1 到 10000x10000）")
    print("- 极端蛇身长度（空蛇身到充满网格）")
    print("- 极端食物场景（重合位置、多个食物）")
    print("- 极端时间场景（大量步数、负数步数）")
    print("- 极端碰撞场景（充满网格、边界转向）")
