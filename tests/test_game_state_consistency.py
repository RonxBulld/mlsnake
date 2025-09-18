"""
测试游戏状态的一致性
验证游戏状态在各种操作下的前后一致性和逻辑完整性
"""

import numpy as np
from snake_core import (
    snake_game_step,
    create_initial_state,
    state_to_grid,
    grid_to_state,
    generate_random_food
)


def test_state_transition_consistency():
    """测试状态转换的一致性"""
    print("=== 测试状态转换的一致性 ===")

    # 创建初始状态
    initial_state = create_initial_state(10, 10)
    # 转换为网格进行测试
    initial_grid = state_to_grid(10, 10, initial_state.snake_body, initial_state.head, initial_state.food)
    initial_body, initial_head, initial_food = grid_to_state(initial_grid)

    test_cases = [
        {
            'description': '正常移动',
            'action': 'straight',
            'expected_consistent': True
        },
        {
            'description': '左转移动',
            'action': 'left',
            'expected_consistent': True
        },
        {
            'description': '右转移动',
            'action': 'right',
            'expected_consistent': True
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            # 执行游戏步骤
            # 创建GameStateTuple
            from snake_core import GameStateTuple, Point
            game_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in initial_body],
                food=Point(*initial_food) if initial_food else None
            )
            new_state, game_over, reason = snake_game_step(game_state, 10, 10, 'right', case['action'])

            if not game_over:
                # 验证状态转换的一致性
                consistent = True
                issues = []

                new_body, new_head, new_food = grid_to_state(new_grid)

                # 检查蛇身和蛇头的一致性
                if new_head in new_body:
                    issues.append("蛇头与蛇身重叠")
                    consistent = False

                # 检查蛇头位置有效性
                if not (0 <= new_head[0] < 10 and 0 <= new_head[1] < 10):
                    issues.append("蛇头位置超出边界")
                    consistent = False

                # 检查蛇身位置有效性
                for segment in new_body:
                    if not (0 <= segment[0] < 10 and 0 <= segment[1] < 10):
                        issues.append("蛇身位置超出边界")
                        consistent = False
                        break

                if consistent == case['expected_consistent']:
                    print(f"✅ {case['description']}: 状态转换一致")
                    success_count += 1
                else:
                    print(f"❌ {case['description']}: 状态转换不一致")
                    if issues:
                        print(f"   问题: {', '.join(issues)}")
            else:
                if case['expected_consistent']:
                    print(f"❌ {case['description']}: 游戏意外结束，原因: {reason}")
                else:
                    print(f"✅ {case['description']}: 游戏按预期结束")
                    success_count += 1

        except Exception as e:
            print(f"❌ {case['description']}: 异常 {type(e).__name__}: {e}")

    print(f"\n📊 状态转换一致性测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_grid_dict_conversion_consistency():
    """测试网格-字典转换的双向一致性"""
    print("\n=== 测试网格-字典转换的双向一致性 ===")

    test_states = [
        {
            'description': '简单状态',
            'width': 8,
            'height': 6,
            'snake_body': [(2, 3)],
            'snake_head': (3, 3),
            'food': (5, 2)
        },
        {
            'description': '复杂状态',
            'width': 10,
            'height': 8,
            'snake_body': [(3, 4), (4, 4), (5, 4)],
            'snake_head': (6, 4),
            'food': (1, 1)
        },
        {
            'description': '边界状态',
            'width': 6,
            'height': 6,
            'snake_body': [(0, 1), (1, 1)],
            'snake_head': (2, 1),
            'food': (5, 5)
        }
    ]

    success_count = 0

    for case in test_states:
        try:
            # 字典 -> 网格
            grid = state_to_grid(case['width'], case['height'], case['snake_body'],
                               case['snake_head'], case['food'])

            # 网格 -> 字典
            recovered_body, recovered_head, recovered_food = grid_to_state(grid)

            # 验证转换一致性
            consistent = True
            issues = []

            if set(recovered_body) != set(case['snake_body']):
                issues.append("蛇身不一致")
                consistent = False

            if recovered_head != case['snake_head']:
                issues.append("蛇头不一致")
                consistent = False

            # 注意：由于网格中蛇头覆盖食物，食物可能无法完全恢复
            # 这里只检查基本的一致性
            if recovered_food is not None and recovered_food != case['food']:
                # 如果食物位置没有被蛇头覆盖，应该保持一致
                if case['food'] != case['snake_head']:
                    issues.append("食物不一致")
                    consistent = False

            if consistent:
                print(f"✅ {case['description']}: 双向转换一致")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 双向转换不一致")
                if issues:
                    print(f"   问题: {', '.join(issues)}")

        except Exception as e:
            print(f"❌ {case['description']}: 异常 {type(e).__name__}: {e}")

    print(f"\n📊 网格-字典转换一致性测试: {success_count}/{len(test_states)} 通过")
    return success_count == len(test_states)


def test_game_logic_internal_consistency():
    """测试游戏逻辑的内部一致性"""
    print("\n=== 测试游戏逻辑的内部一致性 ===")

    # 创建一个可控的游戏场景：蛇头向食物移动
    grid = np.zeros((12, 10), dtype=np.int32)
    # 蛇身：(5,5) -> (5,6) -> (5,7)
    grid[5, 5] = 1  # 蛇身
    grid[6, 5] = 1  # 蛇身
    grid[7, 5] = 1  # 蛇身
    grid[8, 5] = 2  # 蛇头向下
    grid[9, 5] = 3  # 食物在蛇前进路径上

    initial_body, initial_head, initial_food = grid_to_state(grid)
    initial_length = len(initial_body) + 1

    # 创建GameStateTuple对象
    from snake_core import GameStateTuple, Point
    game_state = GameStateTuple(
        snake_body=[Point(x, y) for x, y in initial_body],
        food=Point(*initial_food) if initial_food else None
    )

    try:
        # 执行一步：应该吃到食物
        step1_state, game_over1, reason1 = snake_game_step(game_state, width, height, 'down', 'straight')

        consistent = True
        issues = []

        step1_body = [(p.x, p.y) for p in step1_state.snake_body]
        step1_head = (step1_state.head.x, step1_state.head.y) if step1_state.head else None
        step1_food = (step1_state.food.x, step1_state.food.y) if step1_state.food else None
        step1_length = len(step1_body) + 1

        # 检查蛇身增长
        if step1_length != initial_length + 1:
            issues.append(f"蛇身长度不正确，期望{initial_length + 1}，实际{step1_length}")
            consistent = False

        # 检查蛇头位置到达食物位置
        if step1_head != initial_food:
            issues.append(f"蛇头位置不正确，期望{initial_food}，实际{step1_head}")
            consistent = False

        # 检查游戏没有结束
        if game_over1:
            issues.append(f"吃食物后游戏不应该结束，但结束了，原因: {reason1}")
            consistent = False

        if consistent:
            print("✅ 游戏逻辑内部一致性验证通过")
            return True
        else:
            print("❌ 游戏逻辑内部不一致")
            for issue in issues:
                print(f"   {issue}")
            return False

    except Exception as e:
        print(f"❌ 游戏逻辑一致性测试异常: {type(e).__name__}: {e}")
        return False


def test_state_preservation_in_edge_cases():
    """测试边界情况下的状态保持"""
    print("\n=== 测试边界情况下的状态保持 ===")

    test_cases = [
        {
            'description': '撞墙后的状态保持',
            'grid_setup': lambda: create_wall_collision_grid(),
            'direction': 'right',
            'action': 'straight',
            'expected_game_over': True,
            'expected_reason': 'hit_wall'
        },
        {
            'description': '吃食物后的状态更新',
            'grid_setup': lambda: create_food_eating_grid(),
            'direction': 'right',
            'action': 'straight',
            'expected_game_over': False,
            'expected_length_increase': 1
        }
    ]

    def create_wall_collision_grid():
        """创建撞墙场景的网格"""
        grid = np.zeros((8, 8), dtype=np.int32)
        grid[4, 3] = 1  # 蛇身
        grid[4, 4] = 2  # 蛇头在右边缘
        grid[1, 1] = 3  # 食物
        return grid

    def create_food_eating_grid():
        """创建吃食物场景的网格"""
        grid = np.zeros((10, 10), dtype=np.int32)
        grid[5, 4] = 1  # 蛇身
        grid[5, 5] = 2  # 蛇头
        grid[5, 6] = 3  # 食物在前方
        return grid

    success_count = 0

    for case in test_cases:
        try:
            grid = case['grid_setup']()
            initial_body, initial_head, initial_food = grid_to_state(grid)
            initial_length = len(initial_body) + 1

            # 创建GameStateTuple对象
            from snake_core import GameStateTuple, Point
            game_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in initial_body],
                food=Point(*initial_food) if initial_food else None
            )

            new_state, game_over, reason = snake_game_step(game_state, width, height, case['direction'], case['action'])

            consistent = True
            issues = []

            # 检查游戏结束状态
            if game_over != case['expected_game_over']:
                issues.append(f"游戏结束状态不正确，期望{case['expected_game_over']}，实际{game_over}")
                consistent = False

            # 检查结束原因
            if game_over and 'expected_reason' in case:
                if reason != case['expected_reason']:
                    issues.append(f"结束原因不正确，期望{case['expected_reason']}，实际{reason}")
                    consistent = False

            # 检查蛇身长度变化
            if 'expected_length_increase' in case and not game_over:
                new_grid = state_to_grid(width, height, [(p.x, p.y) for p in new_state.snake_body],
                                       (new_state.head.x, new_state.head.y) if new_state.head else None,
                                       (new_state.food.x, new_state.food.y) if new_state.food else None)
                new_body, new_head, new_food = grid_to_state(new_grid)
                new_length = len(new_body) + 1
                length_increase = new_length - initial_length
                if length_increase != case['expected_length_increase']:
                    issues.append(f"蛇身长度变化不正确，期望增加{case['expected_length_increase']}，实际增加{length_increase}")
                    consistent = False

            if consistent:
                print(f"✅ {case['description']}: 边界情况状态保持一致")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 边界情况状态不一致")
                for issue in issues:
                    print(f"   {issue}")

        except Exception as e:
            print(f"❌ {case['description']}: 异常 {type(e).__name__}: {e}")

    print(f"\n📊 边界情况状态保持测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_multi_step_consistency():
    """测试多步骤操作的一致性"""
    print("\n=== 测试多步骤操作的一致性 ===")

    # 创建初始状态
    initial_state = create_initial_state(15, 12)
    initial_grid = state_to_grid(15, 12, initial_state.snake_body,
                                (initial_state.head.x, initial_state.head.y),
                                (initial_state.food.x, initial_state.food.y) if initial_state.food else None)

    try:
        current_grid = initial_grid
        steps_taken = 0
        max_steps = 20

        consistent = True
        issues = []

        while steps_taken < max_steps:
            steps_taken += 1

            # 执行一步
            current_body, current_head, current_food = grid_to_state(current_grid)
            from snake_core import GameStateTuple, Point
            current_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in current_body],
                food=Point(*current_food) if current_food else None
            )
            new_state, game_over, reason = snake_game_step(current_state, 10, 10, 'right', 'straight')

            if game_over:
                if reason in ['hit_wall', 'hit_self', 'starvation']:
                    print(f"游戏在第{steps_taken}步结束，原因: {reason}")
                    break
                else:
                    issues.append(f"意外的游戏结束原因: {reason}")
                    consistent = False
                    break

            # 验证状态一致性
            new_body = [(p.x, p.y) for p in new_state.snake_body]
            new_head = (new_state.head.x, new_state.head.y) if new_state.head else None
            new_food = (new_state.food.x, new_state.food.y) if new_state.food else None

            # 验证蛇身和蛇头不重叠
            if new_head in new_body:
                issues.append(f"步骤{steps_taken}: 蛇头与蛇身重叠")
                consistent = False

            # 验证坐标在有效范围内
            if not (0 <= new_head[0] < 15 and 0 <= new_head[1] < 12):
                issues.append(f"步骤{steps_taken}: 蛇头坐标超出边界 {new_head}")
                consistent = False

            # 验证所有蛇身坐标都在有效范围内
            for segment in new_body:
                if not (0 <= segment[0] < 15 and 0 <= segment[1] < 12):
                    issues.append(f"步骤{steps_taken}: 蛇身坐标超出边界 {segment}")
                    consistent = False
                    break

            # 更新current_grid
            current_grid = state_to_grid(10, 10, [Point(x, y) for x, y in new_body], Point(*new_head) if new_head else None, Point(*new_food) if new_food else None)

        if consistent:
            print(f"✅ 多步骤操作一致性验证通过，共执行{steps_taken}步")
            return True
        else:
            print("❌ 多步骤操作不一致")
            for issue in issues:
                print(f"   {issue}")
            return False

    except Exception as e:
        print(f"❌ 多步骤一致性测试异常: {type(e).__name__}: {e}")
        return False


def test_state_invariants():
    """测试状态不变量"""
    print("\n=== 测试状态不变量 ===")

    # 状态不变量：在正常游戏过程中应该保持不变的属性
    invariants = [
        {
            'description': '蛇头不在蛇身中',
            'check': lambda old_body, old_head, new_body, new_head: new_head not in new_body
        },
        {
            'description': '蛇头坐标在有效范围内',
            'check': lambda old_body, old_head, new_body, new_head: (0 <= new_head[0] < 10 and 0 <= new_head[1] < 10)
        },
        {
            'description': '蛇身坐标都在有效范围内',
            'check': lambda old_body, old_head, new_body, new_head: all(0 <= seg[0] < 10 and 0 <= seg[1] < 10 for seg in new_body)
        }
    ]

    # 执行几次游戏步骤来测试不变量
    initial_state = create_initial_state(10, 10)
    initial_grid = state_to_grid(10, 10, initial_state.snake_body,
                                (initial_state.head.x, initial_state.head.y),
                                (initial_state.food.x, initial_state.food.y) if initial_state.food else None)
    current_grid = initial_grid

    success_count = 0
    steps_tested = 0

    try:
        for step in range(10):
            current_body, current_head, current_food = grid_to_state(current_grid)
            from snake_core import GameStateTuple, Point
            current_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in current_body],
                food=Point(*current_food) if current_food else None
            )
            new_state, game_over, reason = snake_game_step(current_state, 10, 10, 'right', 'straight')

            if game_over:
                print(f"游戏在第{step+1}步结束，不变量测试提前结束")
                break

            # 检查每个不变量
            current_body, current_head, current_food = grid_to_state(current_grid)
            new_body = [(p.x, p.y) for p in new_state.snake_body]
            new_head = (new_state.head.x, new_state.head.y) if new_state.head else None
            new_food = (new_state.food.x, new_state.food.y) if new_state.food else None

            step_consistent = True
            for invariant in invariants:
                if not invariant['check'](current_body, current_head, new_body, new_head):
                    print(f"❌ 第{step+1}步: {invariant['description']} 不成立")
                    step_consistent = False

            if step_consistent:
                success_count += 1

            steps_tested += 1
            # 更新current_grid
            current_grid = state_to_grid(10, 10, [Point(x, y) for x, y in new_body], Point(*new_head) if new_head else None, Point(*new_food) if new_food else None)

        print(f"📊 状态不变量测试: {success_count}/{steps_tested} 步通过")
        return success_count == steps_tested

    except Exception as e:
        print(f"❌ 状态不变量测试异常: {type(e).__name__}: {e}")
        return False


if __name__ == "__main__":
    print("🔄 开始测试游戏状态的一致性")
    print("=" * 50)

    test1_passed = test_state_transition_consistency()
    test2_passed = test_grid_dict_conversion_consistency()
    test3_passed = test_game_logic_internal_consistency()
    test4_passed = test_state_preservation_in_edge_cases()
    test5_passed = test_multi_step_consistency()
    test6_passed = test_state_invariants()

    print("\n" + "=" * 50)
    print("📊 游戏状态一致性测试总结:")

    all_tests = [test1_passed, test2_passed, test3_passed, test4_passed, test5_passed, test6_passed]
    passed_count = sum(all_tests)

    print(f"✅ 通过: {passed_count}/{len(all_tests)}")

    if passed_count == len(all_tests):
        print("🎉 所有游戏状态一致性测试通过！")
        print("🔄 游戏状态转换和逻辑完全一致！")
    else:
        print("⚠️  部分状态一致性测试失败，需要检查状态管理逻辑。")

    print("\n🔍 测试覆盖:")
    print("- 状态转换的一致性")
    print("- 网格-字典转换的双向一致性")
    print("- 游戏逻辑的内部一致性")
    print("- 边界情况下的状态保持")
    print("- 多步骤操作的一致性")
    print("- 状态不变量的保持")
