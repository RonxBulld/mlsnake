"""
测试边界条件和越界处理
验证游戏在各种边界情况下的正确行为
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from snake_core import (
    snake_game_step,
    create_initial_state,
    state_to_grid,
    grid_to_state,
    check_collision
)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_utils import test_fmt, state_builder


def test_minimum_game_area():
    """测试最小游戏区域（1x1）"""
    print(test_fmt.section("测试最小游戏区域（1x1）"))

    # 测试1x1游戏区域
    state = state_builder.create_basic_state(
        width=1,
        height=1,
        snake_body=[(0, 0)],  # 1x1网格中蛇头就是蛇身
        snake_head=(0, 0),
        direction='right',  # 任何方向都会撞墙
        food=(0, 0)
    )

    print("1x1游戏区域初始状态:")
    print(f"蛇头位置: {state['snake_head']}")
    print(f"食物位置: {state['food']}")

    # 尝试移动，应该立即撞墙
    # 创建GameStateTuple
    from snake_core import GameStateTuple, Point
    game_state = GameStateTuple(
        snake_body=[Point(x, y) for x, y in state['snake_body']],
        food=Point(*state['food']) if state['food'] else None
    )
    new_state, game_over, reason = snake_game_step(game_state, state['width'], state['height'], state['direction'], 'straight')

    if game_over and reason == 'hit_wall':
        print(test_fmt.success("1x1区域正确检测撞墙"))
        return True
    else:
        print(test_fmt.failure(f"1x1区域检测失败: 游戏结束={game_over}, 原因={reason}"))
        return False


def test_maximum_coordinates():
    """测试最大坐标值"""
    print("\n=== 测试最大坐标值 ===")

    width, height = 20, 15

    # 测试边界上的所有位置
    boundary_positions = []

    # 四个角
    boundary_positions.extend([(0, 0), (width-1, 0), (0, height-1), (width-1, height-1)])

    # 边框上的位置（不包括角落）
    for x in range(1, width-1):
        boundary_positions.extend([(x, 0), (x, height-1)])
    for y in range(1, height-1):
        boundary_positions.extend([(0, y), (width-1, y)])

    success_count = 0

    for pos in boundary_positions[:10]:  # 只测试前10个位置作为样本
        try:
            # 测试边界位置上的碰撞检测
            from snake_core import Point
            is_collision, reason = check_collision(Point(*pos), [], width, height)

            if not is_collision:
                success_count += 1
                if success_count <= 3:
                    print(f"✅ 边界位置 {pos} 无碰撞")
            else:
                print(f"❌ 边界位置 {pos} 错误检测到碰撞: {reason}")

        except Exception as e:
            print(f"❌ 边界位置 {pos} 异常: {type(e).__name__}: {e}")

    print(f"\n📊 最大坐标测试: {success_count}/{10} 通过")
    return success_count == 10


def test_out_of_bounds_coordinates():
    """测试越界坐标的处理"""
    print("\n=== 测试越界坐标的处理 ===")

    width, height = 10, 8

    # 测试各种越界坐标
    out_of_bounds_positions = [
        (-1, 0),      # 左边界外
        (0, -1),      # 上边界外
        (width, 0),   # 右边界外
        (0, height),  # 下边界外
        (-5, -3),     # 多个方向越界
        (width+5, height+3),  # 大幅越界
    ]

    success_count = 0

    for pos in out_of_bounds_positions:
        try:
            # 测试越界位置的碰撞检测
            is_collision, reason = check_collision(Point(*pos), [], width, height)

            if is_collision and reason == 'hit_wall':
                success_count += 1
                print(f"✅ 越界位置 {pos} 正确检测到撞墙")
            else:
                print(f"❌ 越界位置 {pos} 检测失败: 碰撞={is_collision}, 原因={reason}")

        except Exception as e:
            print(f"❌ 越界位置 {pos} 异常: {type(e).__name__}: {e}")

    print(f"\n📊 越界坐标测试: {success_count}/{len(out_of_bounds_positions)} 通过")
    return success_count == len(out_of_bounds_positions)


def test_extreme_game_sizes():
    """测试极端游戏尺寸"""
    print("\n=== 测试极端游戏尺寸 ===")

    test_sizes = [
        (1, 1),      # 最小尺寸
        (2, 2),      # 很小
        (100, 100),  # 很大
        (1, 10),     # 极窄
        (10, 1),     # 极扁
    ]

    success_count = 0

    for width, height in test_sizes:
        try:
            # 测试创建初始状态
            state = create_initial_state(width, height)
            grid = state_to_grid(width, height, state.snake_body, state.head, state.food)
            recovered_body, recovered_head, recovered_food = grid_to_state(grid)

            # 验证网格尺寸
            if grid.shape == (height, width):
                success_count += 1
                print(f"✅ 尺寸 {width}x{height} 处理正确")
            else:
                print(f"❌ 尺寸 {width}x{height} 网格尺寸错误: {grid.shape}")

        except Exception as e:
            print(f"❌ 尺寸 {width}x{height} 异常: {type(e).__name__}: {e}")

    print(f"\n📊 极端尺寸测试: {success_count}/{len(test_sizes)} 通过")
    return success_count == len(test_sizes)


def test_boundary_movement_scenarios():
    """测试边界移动场景"""
    print("\n=== 测试边界移动场景 ===")

    width, height = 5, 5

    test_cases = [
        {
            'description': '蛇头在左边界，右移',
            'snake_body': [(2, 2)],  # 蛇身在其他位置，不阻碍移动
            'snake_head': (0, 2),
            'direction': 'right',
            'action': 'straight',
            'expected_collision': False
        },
        {
            'description': '蛇头在右边界，右移（应该撞墙）',
            'snake_body': [(2, 2)],  # 蛇身在其他位置
            'snake_head': (4, 2),
            'direction': 'right',
            'action': 'straight',
            'expected_collision': True
        },
        {
            'description': '蛇头在右边界，左移',
            'snake_body': [(2, 2)],  # 蛇身在其他位置，不阻碍移动
            'snake_head': (4, 2),
            'direction': 'left',
            'action': 'straight',
            'expected_collision': False
        },
        {
            'description': '蛇头在左边界，左移（应该撞墙）',
            'snake_body': [(2, 2)],  # 蛇身在其他位置
            'snake_head': (0, 2),
            'direction': 'left',
            'action': 'straight',
            'expected_collision': True
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            state = state_builder.create_basic_state(
                width=width,
                height=height,
                snake_body=case['snake_body'],
                snake_head=case['snake_head'],
                direction=case['direction'],
                food=(2, 2)  # 食物在中心
            )

            # 创建GameStateTuple
            from snake_core import GameStateTuple, Point
            game_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in state['snake_body']],
                food=Point(*state['food']) if state['food'] else None
            )
            new_state, game_over, reason = snake_game_step(game_state, state['width'], state['height'], state['direction'], case['action'])

            if game_over == case['expected_collision']:
                collision_desc = "撞墙" if game_over else "无碰撞"
                print(f"✅ {case['description']}: {collision_desc}")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 期望{'撞墙' if case['expected_collision'] else '无碰撞'}, 实际{'撞墙' if game_over else '无碰撞'}")

        except Exception as e:
            print(f"❌ {case['description']}: 异常 {type(e).__name__}: {e}")

    print(f"\n📊 边界移动测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_zero_and_negative_dimensions():
    """测试零和负数尺寸的处理"""
    print("\n=== 测试零和负数尺寸的处理 ===")

    invalid_sizes = [
        (0, 5),      # 宽度为0
        (5, 0),      # 高度为0
        (-1, 5),     # 负宽度
        (5, -1),     # 负高度
        (-5, -3),    # 两个都负数
    ]

    success_count = 0

    for width, height in invalid_sizes:
        try:
            # 尝试创建初始状态，应该抛出异常
            state = create_initial_state(width, height)
            print(f"❌ 尺寸 {width}x{height} 应该抛出异常，但创建成功")
        except ValueError as e:
            success_count += 1
            print(f"✅ 尺寸 {width}x{height} 正确抛出ValueError")
        except Exception as e:
            print(f"❌ 尺寸 {width}x{height} 抛出意外异常: {type(e).__name__}: {e}")

    print(f"\n📊 无效尺寸测试: {success_count}/{len(invalid_sizes)} 通过")
    return success_count == len(invalid_sizes)


def test_boundary_food_placement():
    """测试边界食物的放置和检测"""
    print("\n=== 测试边界食物的放置和检测 ===")

    width, height = 8, 6

    # 测试食物在边界上的情况
    boundary_food_positions = [
        (0, 0),        # 左上角
        (width-1, 0),  # 右上角
        (0, height-1), # 左下角
        (width-1, height-1),  # 右下角
        (width//2, 0), # 上边界中点
        (0, height//2), # 左边界中点
    ]

    success_count = 0

    for food_pos in boundary_food_positions:
        try:
            # 创建蛇头靠近食物但不重合的状态
            snake_head = (food_pos[0] + 1 if food_pos[0] + 1 < width else food_pos[0] - 1,
                         food_pos[1] + 1 if food_pos[1] + 1 < height else food_pos[1] - 1)

            state = state_builder.create_basic_state(
                width=width,
                height=height,
                snake_body=[],
                snake_head=snake_head,
                direction='up',
                food=food_pos
            )

            # 转换为网格并检查食物位置
            grid = state_to_grid(width, height, state['snake_body'],
                               state['snake_head'], state['food'])

            # 从网格恢复状态
            recovered_body, recovered_head, recovered_food = grid_to_state(grid)

            if (recovered_head == snake_head and
                recovered_food == food_pos and
                grid[food_pos[1], food_pos[0]] == 3):  # 食物编码为3
                success_count += 1
                print(f"✅ 边界食物 {food_pos} 处理正确")
            else:
                print(f"❌ 边界食物 {food_pos} 处理失败")
                print(f"   网格中食物值: {grid[food_pos[1], food_pos[0]]}")

        except Exception as e:
            print(f"❌ 边界食物 {food_pos} 异常: {type(e).__name__}: {e}")

    print(f"\n📊 边界食物测试: {success_count}/{len(boundary_food_positions)} 通过")
    return success_count == len(boundary_food_positions)


def test_none_and_empty_values():
    """测试None值和空值的处理"""
    print("\n=== 测试None值和空值的处理 ===")

    test_cases = [
        {
            'description': '空蛇身列表',
            'snake_body': [],
            'snake_head': (5, 5),
            'food': (7, 5),
            'expected_success': True
        },
        {
            'description': 'None作为蛇身',
            'snake_body': None,
            'expected_success': False
        },
        {
            'description': 'None作为蛇头',
            'snake_head': None,
            'expected_success': False
        },
        {
            'description': 'None作为食物',
            'food': None,
            'expected_success': False
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            # 直接传递None值，而不是使用默认值
            snake_body = case.get('snake_body')
            snake_head = case.get('snake_head')
            food = case.get('food')

            # 尝试转换为网格，直接传递可能为None的参数
            grid = state_to_grid(10, 10, snake_body, snake_head, food)

            if case['expected_success']:
                success_count += 1
                print(f"✅ {case['description']}: 处理成功")
            else:
                print(f"❌ {case['description']}: 期望失败但成功")

        except Exception as e:
            if not case['expected_success']:
                success_count += 1
                print(f"✅ {case['description']}: 正确抛出异常")
            else:
                print(f"❌ {case['description']}: 意外异常 {type(e).__name__}: {e}")

    print(f"\n📊 None值测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_type_mismatch_boundary():
    """测试类型不匹配的边界情况"""
    print("\n=== 测试类型不匹配的边界情况 ===")

    test_cases = [
        {
            'description': '字符串坐标',
            'snake_head': ('5', '5'),
            'expected_success': False
        },
        {
            'description': '浮点数坐标',
            'snake_head': (5.0, 5.0),
            'expected_success': False
        },
        {
            'description': '列表作为坐标',
            'snake_head': [5, 5],
            'expected_success': False
        },
        {
            'description': '字符串方向',
            'direction': 123,
            'expected_success': False
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            state = state_builder.create_basic_state(
                width=10,
                height=10,
                snake_body=[(4, 5)],
                snake_head=case.get('snake_head', (5, 5)),
                direction=case.get('direction', 'right'),
                food=(7, 5)
            )

            # 尝试游戏步骤
            # 创建GameStateTuple
            from snake_core import GameStateTuple, Point
            game_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in state['snake_body']],
                food=Point(*state['food']) if state['food'] else None
            )
            new_state, game_over, reason = snake_game_step(game_state, state['width'], state['height'], state['direction'], 'straight')

            if case['expected_success']:
                success_count += 1
                print(f"✅ {case['description']}: 处理成功")
            else:
                print(f"❌ {case['description']}: 期望失败但成功")

        except Exception as e:
            if not case['expected_success']:
                success_count += 1
                print(f"✅ {case['description']}: 正确抛出异常")
            else:
                print(f"❌ {case['description']}: 意外异常 {type(e).__name__}: {e}")

    print(f"\n📊 类型不匹配测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_grid_overflow_scenarios():
    """测试网格溢出场景"""
    print("\n=== 测试网格溢出场景 ===")

    # 测试非常大的网格
    large_sizes = [(1000, 1000), (5000, 1), (1, 5000)]

    success_count = 0

    for width, height in large_sizes:
        try:
            # 测试创建大网格
            state = create_initial_state(width, height)
            grid = state_to_grid(width, height, state.snake_body, state.head, state.food)

            # 验证网格尺寸
            if grid.shape == (height, width):
                success_count += 1
                print(f"✅ 大网格 {width}x{height} 创建成功")
            else:
                print(f"❌ 大网格 {width}x{height} 尺寸错误: {grid.shape}")

        except Exception as e:
            print(f"❌ 大网格 {width}x{height} 异常: {type(e).__name__}: {e}")

    print(f"\n📊 网格溢出测试: {success_count}/{len(large_sizes)} 通过")
    return success_count == len(large_sizes)


def test_boundary_state_transitions():
    """测试边界状态转换"""
    print("\n=== 测试边界状态转换 ===")

    # 测试状态在边界时的各种转换
    test_cases = [
        {
            'description': '蛇头在角落的转向',
            'initial_state': {
                'width': 5, 'height': 5, 'steps': 0, 'score': 0,
                'snake_body': [(2, 2)], 'snake_head': (0, 0), 'direction': 'right',
                'food': (3, 3), 'last_food_steps': 0
            },
            'actions': ['left', 'right'],  # 在角落尝试转向
            'expected_results': ['hit_wall', None]  # 左转撞墙，右转成功
        },
        {
            'description': '边界上的连续移动',
            'initial_state': {
                'width': 5, 'height': 5, 'steps': 0, 'score': 0,
                'snake_body': [(3, 2)], 'snake_head': (1, 0), 'direction': 'up',
                'food': (3, 3), 'last_food_steps': 0
            },
            'actions': ['left', 'straight'],  # 在上边界移动，只测试到撞墙为止
            'expected_results': [None, 'hit_wall']  # 左移成功，直行撞墙
        }
    ]

    success_count = 0

    for case in test_cases:
        case_success = True
        current_state = case['initial_state'].copy()

        for i, action in enumerate(case['actions']):
            try:
                # 创建GameStateTuple
                from snake_core import GameStateTuple, Point
                game_state = GameStateTuple(
                    snake_body=[Point(x, y) for x, y in current_state['snake_body']],
                    food=Point(*current_state['food']) if current_state['food'] else None
                )
                new_state, game_over, reason = snake_game_step(game_state, current_state['width'], current_state['height'], current_state['direction'], action)

                expected_reason = case['expected_results'][i]

                if expected_reason is None:
                    if not game_over:
                        # 更新状态：从新状态中提取信息
                        snake_body = [(p.x, p.y) for p in new_state.snake_body]
                        snake_head = (new_state.head.x, new_state.head.y) if new_state.head else None
                        food = (new_state.food.x, new_state.food.y) if new_state.food else None
                        current_state.update({
                            'snake_body': snake_body,
                            'snake_head': snake_head,
                            'food': food,
                            'steps': current_state['steps'] + 1
                        })
                    else:
                        print(f"❌ {case['description']} 步骤{i+1}: 期望继续但游戏结束 (原因: {reason})")
                        case_success = False
                else:
                    if game_over and reason == expected_reason:
                        pass  # 正确结束
                    else:
                        print(f"❌ {case['description']} 步骤{i+1}: 期望{expected_reason}, 实际{reason}")
                        case_success = False
                        break

            except Exception as e:
                print(f"❌ {case['description']} 步骤{i+1}: 异常 {type(e).__name__}: {e}")
                case_success = False
                break

        if case_success:
            success_count += 1
            print(f"✅ {case['description']}: 状态转换正确")

    print(f"\n📊 边界状态转换测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


if __name__ == "__main__":
    print("📐 开始测试边界条件和越界处理")
    print("=" * 50)

    test1_passed = test_minimum_game_area()
    test2_passed = test_maximum_coordinates()
    test3_passed = test_out_of_bounds_coordinates()
    test4_passed = test_extreme_game_sizes()
    test5_passed = test_boundary_movement_scenarios()
    test6_passed = test_zero_and_negative_dimensions()
    test7_passed = test_boundary_food_placement()
    test8_passed = test_none_and_empty_values()
    test9_passed = test_type_mismatch_boundary()
    test10_passed = test_grid_overflow_scenarios()
    test11_passed = test_boundary_state_transitions()

    print("\n" + "=" * 50)
    print("📊 边界条件测试总结:")

    all_tests = [test1_passed, test2_passed, test3_passed, test4_passed,
                 test5_passed, test6_passed, test7_passed, test8_passed,
                 test9_passed, test10_passed, test11_passed]
    passed_count = sum(all_tests)

    print(f"✅ 通过: {passed_count}/{len(all_tests)}")

    if passed_count == len(all_tests):
        print("🎉 所有边界条件测试通过！")
        print("📐 边界处理逻辑完整且正确！")
    else:
        print("⚠️  部分测试失败，需要检查边界处理逻辑。")

    print("\n🔍 测试覆盖:")
    print("- 最小游戏区域（1x1）的处理")
    print("- 最大坐标值的处理")
    print("- 越界坐标的检测")
    print("- 极端游戏尺寸的处理")
    print("- 边界移动场景的处理")
    print("- 零和负数尺寸的验证")
    print("- 边界食物的放置和检测")
    print("- None值和空值的处理")
    print("- 类型不匹配的边界情况")
    print("- 网格溢出场景")
    print("- 边界状态转换")
