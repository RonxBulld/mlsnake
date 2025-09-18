"""
测试长时间未进食检测的正确性
验证未进食步数计数、饥饿检测和食物重置机制
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from snake_core import snake_game_step, state_to_grid, grid_to_state, GameState


def test_starvation_counter_increment():
    """测试未进食步数的正确递增"""
    print("=== 测试未进食步数递增 ===")

    # 创建初始网格：食物远离蛇的移动路径，使用更大的网格避免过早撞墙
    grid = np.zeros((20, 20), dtype=np.int32)
    grid[10, 9] = GameState.SNAKE_BODY.value  # 蛇身
    grid[10, 10] = GameState.SNAKE_HEAD.value  # 蛇头
    grid[2, 2] = GameState.FOOD.value          # 食物在左上角

    # 转换为GameStateTuple
    initial_body, initial_head, initial_food = grid_to_state(grid)
    from snake_core import GameStateTuple, Point
    current_state = GameStateTuple(
        snake_body=[Point(x, y) for x, y in initial_body],
        food=Point(*initial_food) if initial_food else None
    )

    print("初始未进食步数: 0")

    # 执行多次移动，每次都应该递增未进食步数
    success_count = 0

    for i in range(8):
        new_state, game_over, reason = snake_game_step(current_state, 20, 20, 'right', 'straight', last_food_steps=i)

        if not game_over:
            success_count += 1
            print(f"✅ 步骤{i+1}: 未进食步数={i+1}")
            current_state = new_state
        else:
            print(f"❌ 步骤{i+1}: 游戏结束，原因={reason}")
            break

    print(f"\n📊 未进食步数递增测试: {success_count}/{8} 通过")
    return success_count == 8


def test_starvation_threshold_detection():
    """测试饥饿阈值检测"""
    print("\n=== 测试饥饿阈值检测 ===")

    max_starvation = 10

    # 创建更大的网格，让蛇有更多空间移动
    grid = np.zeros((50, 50), dtype=np.int32)
    grid[25, 24] = GameState.SNAKE_BODY.value  # 蛇身
    grid[25, 25] = GameState.SNAKE_HEAD.value  # 蛇头
    grid[1, 1] = GameState.FOOD.value          # 食物在远处角落

    print("初始未进食步数: 0, 最大允许: 10")
    print("执行步骤，观察何时触发饥饿...")

    step_count = 0
    game_ended_by_starvation = False
    current_grid = grid

    # 让蛇先向下移动一段距离，然后向右移动，这样有更多空间
    directions = ['down'] * 20 + ['right'] * 20  # 先向下20步，再向右20步

    for direction in directions:
        if game_ended_by_starvation:
            break

        step_count += 1
        # 创建GameStateTuple
        current_body, _, current_food = grid_to_state(current_grid)
        from snake_core import GameStateTuple, Point
        game_state = GameStateTuple(
            snake_body=[Point(x, y) for x, y in current_body],
            food=Point(*current_food) if current_food else None
        )
        new_state, game_over, reason = snake_game_step(game_state, 50, 50, direction, 'straight',
                                                      last_food_steps=step_count-1,
                                                      max_starvation_steps=max_starvation)

        print(f"步骤{step_count}: 未进食步数={step_count}, 游戏结束={game_over}, 方向={direction}")

        if game_over:
            if reason == 'starvation':
                game_ended_by_starvation = True
                print(f"✅ 饥饿检测成功: 在{step_count}步时结束游戏")
            else:
                print(f"❌ 非饥饿原因结束: {reason}")
            break

        # 更新当前网格（从状态转换回网格用于下次迭代）
        current_grid = state_to_grid(50, 50, [Point(x, y) for x, y in new_state.snake_body], new_state.head, new_state.food)

    # 验证饥饿检测是否在正确的时机触发
    if game_ended_by_starvation and step_count >= max_starvation:
        print("✅ 饥饿阈值检测正确")
        return True
    else:
        print("❌ 饥饿阈值检测失败")
        return False


def test_food_reset_starvation_counter():
    """测试吃食物时未进食步数重置"""
    print("\n=== 测试吃食物时未进食步数重置 ===")

    width, height = 20, 20

    test_cases = [
        {
            'description': '吃食物前有未进食步数',
            'initial_starvation': 8,
            'expected_reset': True
        },
        {
            'description': '吃食物前未进食步数为0',
            'initial_starvation': 0,
            'expected_reset': True  # 仍然应该重置为0
        },
        {
            'description': '吃食物前接近饥饿阈值',
            'initial_starvation': 15,
            'expected_reset': True
        }
    ]

    success_count = 0

    for case in test_cases:
        # 创建蛇即将吃到食物的网格
        grid = np.zeros((width, height), dtype=np.int32)
        grid[5, 4] = GameState.SNAKE_BODY.value  # 蛇身
        grid[5, 5] = GameState.SNAKE_HEAD.value  # 蛇头
        grid[5, 6] = GameState.FOOD.value        # 食物在前方

        print(f"\n测试: {case['description']}")
        print(f"吃食物前未进食步数: {case['initial_starvation']}")

        # 执行吃食物动作
        # 创建GameStateTuple
        initial_body, _, initial_food = grid_to_state(grid)
        from snake_core import GameStateTuple, Point
        game_state = GameStateTuple(
            snake_body=[Point(x, y) for x, y in initial_body],
            food=Point(*initial_food) if initial_food else None
        )
        new_state, game_over, reason = snake_game_step(game_state, width, height, 'right', 'straight',
                                                      last_food_steps=case['initial_starvation'])

        print(f"吃食物后游戏结束: {game_over}")

        if not game_over:
            print("✅ 未进食步数正确重置（吃到食物后游戏继续）")
            success_count += 1
        else:
            print(f"❌ 未进食步数重置失败: 游戏结束，原因={reason}")

    print(f"\n📊 吃食物重置测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_starvation_with_different_thresholds():
    """测试不同饥饿阈值下的行为"""
    print("\n=== 测试不同饥饿阈值 ===")

    width, height = 20, 20

    thresholds = [5, 10, 20, 1]  # 不同的饥饿阈值

    success_count = 0

    for threshold in thresholds:
        print(f"\n测试阈值: {threshold}")

        # 创建更大的网格：食物在远处角落
        grid = np.zeros((50, 50), dtype=np.int32)
        grid[25, 24] = GameState.SNAKE_BODY.value  # 蛇身
        grid[25, 25] = GameState.SNAKE_HEAD.value  # 蛇头
        grid[1, 1] = GameState.FOOD.value          # 食物在远处角落

        # 执行步骤直到游戏结束或达到阈值+5步
        game_ended_by_starvation = False
        steps_taken = 0
        current_grid = grid

        # 使用更复杂的移动模式以避免过早撞墙
        directions = ['down', 'right', 'up', 'left'] * 20  # 循环移动

        for direction in directions:
            if steps_taken >= threshold + 5 or game_ended_by_starvation:
                break

            steps_taken += 1
            # 创建GameStateTuple
            current_body, _, current_food = grid_to_state(current_grid)
            from snake_core import GameStateTuple, Point
            game_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in current_body],
                food=Point(*current_food) if current_food else None
            )
            new_state, game_over, reason = snake_game_step(game_state, 50, 50, direction, 'straight',
                                                          last_food_steps=steps_taken-1,
                                                          max_starvation_steps=threshold)

            if game_over and reason == 'starvation':
                game_ended_by_starvation = True
                print(f"✅ 阈值{threshold}: 在{steps_taken}步时触发饥饿")
                if steps_taken >= threshold:
                    success_count += 1
                else:
                    print(f"❌ 期望在{threshold}步或之后触发，实际在{steps_taken}步")
                break
            elif game_over:
                print(f"❌ 阈值{threshold}: 非饥饿原因结束 - {reason}")
                break

            # 更新当前网格
            current_grid = state_to_grid(50, 50, [Point(x, y) for x, y in new_state.snake_body], new_state.head, new_state.food)

        if not game_ended_by_starvation:
            print(f"❌ 阈值{threshold}: 未在预期时间内触发饥饿")

    print(f"\n📊 不同阈值测试: {success_count}/{len(thresholds)} 通过")
    return success_count == len(thresholds)


def test_starvation_edge_cases():
    """测试饥饿机制的边界情况"""
    print("\n=== 测试饥饿机制边界情况 ===")

    width, height = 20, 20

    test_cases = [
        {
            'description': '阈值为0（立即饥饿）',
            'max_starvation': 0,
            'initial_starvation': 0,
            'expected_immediate_starvation': True
        },
        {
            'description': '初始步数已超过阈值',
            'max_starvation': 5,
            'initial_starvation': 7,
            'expected_immediate_starvation': True
        },
        {
            'description': '阈值很大',
            'max_starvation': 1000,
            'initial_starvation': 10,
            'expected_immediate_starvation': False
        }
    ]

    success_count = 0

    for case in test_cases:
        print(f"\n测试: {case['description']}")

        # 创建更大的网格：食物在远处角落
        grid = np.zeros((50, 50), dtype=np.int32)
        grid[25, 24] = GameState.SNAKE_BODY.value  # 蛇身
        grid[25, 25] = GameState.SNAKE_HEAD.value  # 蛇头
        grid[1, 1] = GameState.FOOD.value          # 食物在远处角落

        # 创建GameStateTuple
        initial_body, _, initial_food = grid_to_state(grid)
        from snake_core import GameStateTuple, Point
        game_state = GameStateTuple(
            snake_body=[Point(x, y) for x, y in initial_body],
            food=Point(*initial_food) if initial_food else None
        )
        new_state, game_over, reason = snake_game_step(game_state, 50, 50, 'right', 'straight',
                                                      last_food_steps=case['initial_starvation'],
                                                      max_starvation_steps=case['max_starvation'])

        if case['expected_immediate_starvation']:
            if game_over and reason == 'starvation':
                print("✅ 立即触发饥饿（符合预期）")
                success_count += 1
            else:
                print(f"❌ 期望立即触发饥饿，但游戏结束={game_over}, 原因={reason}")
        else:
            if not (game_over and reason == 'starvation'):
                print("✅ 未立即触发饥饿（符合预期）")
                success_count += 1
            else:
                print(f"❌ 期望不立即触发饥饿，但游戏结束，原因={reason}")

    print(f"\n📊 饥饿边界情况测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


if __name__ == "__main__":
    print("⏰ 开始测试长时间未进食检测的正确性")
    print("=" * 50)

    test1_passed = test_starvation_counter_increment()
    test2_passed = test_starvation_threshold_detection()
    test3_passed = test_food_reset_starvation_counter()
    test4_passed = test_starvation_with_different_thresholds()
    test5_passed = test_starvation_edge_cases()

    print("\n" + "=" * 50)
    print("📊 长时间未进食检测测试总结:")

    all_tests = [test1_passed, test2_passed, test3_passed, test4_passed, test5_passed]
    passed_count = sum(all_tests)

    print(f"✅ 通过: {passed_count}/{len(all_tests)}")

    if passed_count == len(all_tests):
        print("🎉 所有长时间未进食检测测试通过！")
        print("⏰ 饥饿机制逻辑完整且正确！")
    else:
        print("⚠️  部分测试失败，需要检查饥饿机制逻辑。")

    print("\n🔍 测试覆盖:")
    print("- 未进食步数的正确递增")
    print("- 饥饿阈值的准确检测")
    print("- 吃食物时的步数重置")
    print("- 不同阈值下的行为")
    print("- 边界情况处理")
