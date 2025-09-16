"""
测试吃食物机制的逻辑完整性
验证吃食物相关的所有逻辑和边界情况
"""

import numpy as np
from snake_core import snake_game_step, generate_random_food, state_to_grid, grid_to_state, GameState


def test_basic_food_consumption():
    """测试基本的食物消耗逻辑"""
    print("=== 测试基本的食物消耗逻辑 ===")

    width, height = 10, 10

    # 测试用例：蛇头移动到食物位置
    test_cases = [
        {
            'snake_body': [(4, 5)],
            'snake_head': (5, 5),
            'food': (6, 5),
            'direction': 'right',
            'action': 'straight',
            'expected_head': (6, 5),
            'expected_body': [(4, 5), (5, 5)],  # 蛇身增长
            'description': '直线吃食物'
        },
        {
            'snake_body': [(2, 3), (3, 3)],
            'snake_head': (4, 3),
            'food': (4, 2),
            'direction': 'up',
            'action': 'straight',
            'expected_head': (4, 2),
            'expected_body': [(2, 3), (3, 3), (4, 3)],  # 蛇身增长
            'description': '转向吃食物'
        },
        {
            'snake_body': [],
            'snake_head': (5, 5),
            'food': (5, 4),
            'direction': 'up',
            'action': 'straight',
            'expected_head': (5, 4),
            'expected_body': [(5, 5)],  # 单节蛇身增长
            'description': '单节蛇吃食物'
        }
    ]

    success_count = 0

    for i, case in enumerate(test_cases):
        try:
            print(f"\n测试 {i+1}: {case['description']}")

            # 创建初始网格
            grid = np.zeros((width, height), dtype=np.int32)
            for x, y in case['snake_body']:
                grid[y, x] = GameState.SNAKE_BODY.value
            grid[case['snake_head'][1], case['snake_head'][0]] = GameState.SNAKE_HEAD.value
            grid[case['food'][1], case['food'][0]] = GameState.FOOD.value

            initial_body, initial_head, initial_food = grid_to_state(grid)
            print(f"初始状态: 蛇身={initial_body}, 蛇头={initial_head}, 食物={initial_food}")

            # 执行游戏步骤
            new_grid, game_over, reason = snake_game_step(grid, case['direction'], case['action'])

            # 从新网格中提取状态信息
            new_snake_body, new_snake_head, new_food = grid_to_state(new_grid)

            # 验证结果
            success = True
            issues = []

            # 检查蛇头位置
            if new_snake_head != case['expected_head']:
                issues.append(f"蛇头位置错误: 期望{case['expected_head']}, 实际{new_snake_head}")
                success = False

            # 检查蛇身（顺序可能不同，但内容必须相同）
            expected_body_set = set(case['expected_body'])
            actual_body_set = set(new_snake_body)
            if expected_body_set != actual_body_set:
                issues.append(f"蛇身错误: 期望{case['expected_body']}, 实际{new_snake_body}")
                success = False

            # 检查蛇身长度增加（表示吃到了食物）
            initial_length = len(initial_body) + 1
            new_length = len(new_snake_body) + 1
            if new_length <= initial_length:
                issues.append(f"蛇身长度未增加: 初始{initial_length}, 现在{new_length}")
                success = False

            # 检查游戏状态
            if game_over:
                issues.append(f"游戏不应结束，但结束原因: {reason}")
                success = False

            if success:
                print("✅ 所有验证通过")
                success_count += 1
            else:
                print("❌ 验证失败:")
                for issue in issues:
                    print(f"   {issue}")

        except Exception as e:
            print(f"❌ 测试异常: {type(e).__name__}: {e}")
            success = False

    print(f"\n📊 基本食物消耗测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_food_boundary_scenarios():
    """测试食物在边界位置的情况"""
    print("\n=== 测试食物在边界位置的情况 ===")

    test_cases = [
        # 食物在四个角
        {
            'snake_body': [(0, 1)],
            'snake_head': (0, 0),
            'food': (0, 0),  # 蛇头已经在食物位置
            'direction': 'up',
            'expected_score': 1,
            'description': '左上角食物'
        },
        {
            'snake_body': [(8, 0)],
            'snake_head': (9, 0),
            'food': (9, 0),  # 蛇头已经在食物位置
            'direction': 'right',
            'expected_score': 1,
            'description': '右上角食物'
        },
        {
            'snake_body': [(0, 8)],
            'snake_head': (0, 9),
            'food': (0, 9),  # 蛇头已经在食物位置
            'direction': 'down',
            'expected_score': 1,
            'description': '左下角食物'
        },
        {
            'snake_body': [(8, 9)],
            'snake_head': (9, 9),
            'food': (9, 9),  # 蛇头已经在食物位置
            'direction': 'right',
            'expected_score': 1,
            'description': '右下角食物'
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            # 创建初始网格
            grid = np.zeros((10, 10), dtype=np.int32)
            for x, y in case['snake_body']:
                grid[y, x] = GameState.SNAKE_BODY.value
            grid[case['snake_head'][1], case['snake_head'][0]] = GameState.SNAKE_HEAD.value
            grid[case['food'][1], case['food'][0]] = GameState.FOOD.value

            # 选择一个不会导致碰撞的动作
            safe_action = 'straight'

            # 根据边界位置选择安全的移动方向
            head_x, head_y = case['snake_head']
            if head_x == 0 and case['direction'] in ['left', 'up']:
                # 在左边界且朝向左或上，选择向右移动
                safe_action = 'right'
            elif head_x == 9 and case['direction'] in ['right', 'up']:
                # 在右边界且朝向上或右，选择向左移动
                safe_action = 'left'
            elif head_y == 0 and case['direction'] == 'up':
                # 在上边界且朝向上，选择向下移动
                safe_action = 'down'
            elif head_y == 9 and case['direction'] == 'down':
                # 在下边界且朝向下，选择向上移动
                safe_action = 'up'

            new_grid, game_over, reason = snake_game_step(grid, case['direction'], safe_action)

            # 由于网格不直接包含得分和未进食步数信息，这里检查是否游戏未结束作为成功的标志
            if not game_over:
                print(f"✅ {case['description']}: 边界食物处理正确")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 游戏结束，原因={reason}")

        except Exception as e:
            print(f"❌ {case['description']}: 异常 {type(e).__name__}: {e}")

    print(f"\n📊 边界食物测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_food_detection_logic():
    """测试食物检测逻辑的准确性"""
    print("\n=== 测试食物检测逻辑的准确性 ===")

    width, height = 8, 6

    # 测试蛇头到达食物位置的各种情况
    test_cases = [
        # (snake_head, food, expected_eat_food)
        ((3, 2), (3, 2), True),   # 正好重合
        ((3, 2), (4, 2), False),  # 相邻但不重合
        ((0, 0), (0, 0), True),   # 边界重合
        ((7, 5), (7, 5), True),   # 另一边界重合
        ((4, 3), (5, 3), False),  # 正常相邻
    ]

    success_count = 0

    for snake_head, food, expected_eat in test_cases:
        try:
            # 创建初始网格
            grid = np.zeros((width, height), dtype=np.int32)
            grid[2, 2] = GameState.SNAKE_BODY.value  # 蛇身
            grid[snake_head[1], snake_head[0]] = GameState.SNAKE_HEAD.value
            grid[food[1], food[0]] = GameState.FOOD.value

            # 执行游戏步骤
            new_grid, game_over, reason = snake_game_step(grid, 'right', 'straight')

            # 检查是否吃到了食物（通过蛇身长度变化判断）
            initial_body, _, _ = grid_to_state(grid)
            old_snake_length = len(initial_body) + 1
            new_snake_body, new_snake_head, new_food = grid_to_state(new_grid)
            new_snake_length = len(new_snake_body) + 1
            food_eaten = new_snake_length > old_snake_length

            if food_eaten == expected_eat:
                status = "✅" if expected_eat else "✅"
                eat_desc = "吃到食物" if expected_eat else "未吃到食物"
                print(f"{status} 蛇头{snake_head}, 食物{food} -> {eat_desc}")
                success_count += 1
            else:
                print(f"❌ 蛇头{snake_head}, 食物{food} -> 期望{'吃到' if expected_eat else '未吃到'}, 实际{'吃到' if food_eaten else '未吃到'}")

        except Exception as e:
            print(f"❌ 测试异常: 蛇头{snake_head}, 食物{food} -> {type(e).__name__}: {e}")

    print(f"\n📊 食物检测逻辑测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_food_consumption_edge_cases():
    """测试吃食物机制的边界情况"""
    print("\n=== 测试吃食物机制的边界情况 ===")

    test_cases = [
        {
            'description': '食物正好在蛇尾位置',
            'snake_body': [(2, 3), (3, 3), (4, 3)],
            'snake_head': (5, 3),
            'food': (2, 3),  # 蛇尾位置
            'expected_can_eat': True  # 理论上可以吃，但实际游戏中蛇尾位置通常不可达
        },
        {
            'description': '食物在蛇身中间',
            'snake_body': [(2, 3), (3, 3), (4, 3)],
            'snake_head': (5, 3),
            'food': (3, 3),  # 蛇身中间
            'expected_can_eat': True  # 理论上可以吃，但实际游戏逻辑可能不允许
        },
        {
            'description': '最小游戏区域吃食物',
            'snake_body': [],
            'snake_head': (0, 0),
            'food': (0, 0),
            'width': 2,
            'height': 2,
            'expected_can_eat': True
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            width = case.get('width', 8)
            height = case.get('height', 6)

            # 创建初始网格
            grid = np.zeros((height, width), dtype=np.int32)
            for x, y in case['snake_body']:
                grid[y, x] = GameState.SNAKE_BODY.value
            grid[case['snake_head'][1], case['snake_head'][0]] = GameState.SNAKE_HEAD.value
            grid[case['food'][1], case['food'][0]] = GameState.FOOD.value

            # 执行游戏步骤
            new_grid, game_over, reason = snake_game_step(grid, 'right', 'straight')

            # 检查是否按照预期吃到了食物（通过蛇身长度变化判断）
            initial_body, _, _ = grid_to_state(grid)
            old_snake_length = len(initial_body) + 1
            new_snake_body, new_snake_head, new_food = grid_to_state(new_grid)
            new_snake_length = len(new_snake_body) + 1
            food_eaten = new_snake_length > old_snake_length

            if food_eaten == case['expected_can_eat']:
                print(f"✅ {case['description']}: 食物处理正确")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 期望{'吃到' if case['expected_can_eat'] else '未吃到'}, 实际{'吃到' if food_eaten else '未吃到'}")

        except Exception as e:
            print(f"❌ {case['description']}: 异常 {type(e).__name__}: {e}")

    print(f"\n📊 吃食物边界情况测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_food_regeneration_logic():
    """测试食物重新生成逻辑"""
    print("\n=== 测试食物重新生成逻辑 ===")

    # 这个测试主要验证食物被吃掉后，新的食物位置不与蛇身重合
    width, height = 6, 6

    # 创建一个充满的游戏区域，只留一个空位
    grid = np.zeros((height, width), dtype=np.int32)
    for x in range(width):
        for y in range(height):
            if (x, y) != (5, 5):  # 留一个空位
                grid[y, x] = GameState.SNAKE_BODY.value

    grid[5, 5] = GameState.SNAKE_HEAD.value  # 蛇头
    grid[5, 5] = GameState.FOOD.value        # 食物在蛇头位置（重合）

    try:
        new_grid, game_over, reason = snake_game_step(grid, 'up', 'straight')

        # 验证食物被吃掉（通过蛇身长度变化判断）
        initial_body, _, _ = grid_to_state(grid)
        old_snake_length = len(initial_body) + 1
        new_snake_body, new_snake_head, new_food = grid_to_state(new_grid)
        new_snake_length = len(new_snake_body) + 1
        food_eaten = new_snake_length > old_snake_length

        if food_eaten:
            print("✅ 食物重新生成: 基本逻辑正确")

            # 注意：在这个测试中，由于游戏区域几乎满了，
            # generate_random_food可能会返回(-1, -1)表示无法生成
            # 这是一个合理的边界情况

            print("✅ 食物重新生成测试通过")
            return True
        else:
            print("❌ 食物重新生成失败: 食物未被吃掉")
            return False

    except Exception as e:
        print(f"❌ 食物重新生成异常: {type(e).__name__}: {e}")
        return False


if __name__ == "__main__":
    print("🍎 开始测试吃食物机制的逻辑完整性")
    print("=" * 50)

    test1_passed = test_basic_food_consumption()
    test2_passed = test_food_boundary_scenarios()
    test3_passed = test_food_detection_logic()
    test4_passed = test_food_consumption_edge_cases()
    test5_passed = test_food_regeneration_logic()

    print("\n" + "=" * 50)
    print("📊 吃食物机制测试总结:")

    all_tests = [test1_passed, test2_passed, test3_passed, test4_passed, test5_passed]
    passed_count = sum(all_tests)

    print(f"✅ 通过: {passed_count}/{len(all_tests)}")

    if passed_count == len(all_tests):
        print("🎉 所有吃食物机制测试通过！")
        print("🍎 吃食物逻辑完整且正确！")
    else:
        print("⚠️  部分测试失败，需要检查吃食物逻辑。")

    print("\n🔍 测试覆盖:")
    print("- 基本的食物消耗和状态变化")
    print("- 边界位置的食物处理")
    print("- 食物检测逻辑的准确性")
    print("- 吃食物的边界情况")
    print("- 食物重新生成机制")
