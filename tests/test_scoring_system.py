"""
测试积分系统的正确性
验证得分累积、吃食物得分和边界情况处理
"""

import numpy as np
from snake_core import snake_game_step, grid_to_state, GameState


def test_basic_scoring_mechanism():
    """测试基本的得分机制（通过蛇身长度验证）"""
    print("=== 测试基本的得分机制 ===")

    test_cases = [
        {
            'description': '吃到食物时蛇身变长',
            'snake_body': [(4, 5)],
            'snake_head': (5, 5),
            'food': (6, 5),  # 食物在前方
            'direction': 'right',
            'action': 'straight',
            'should_eat_food': True
        },
        {
            'description': '没吃到食物时蛇身不变',
            'snake_body': [(4, 5)],
            'snake_head': (5, 5),
            'food': (2, 2),  # 食物在远处
            'direction': 'right',
            'action': 'straight',
            'should_eat_food': False
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            # 创建初始网格
            grid = np.zeros((10, 8), dtype=np.int32)
            for x, y in case['snake_body']:
                grid[y, x] = GameState.SNAKE_BODY.value
            grid[case['snake_head'][1], case['snake_head'][0]] = GameState.SNAKE_HEAD.value
            grid[case['food'][1], case['food'][0]] = GameState.FOOD.value

            initial_body, initial_head, initial_food = grid_to_state(grid)
            initial_length = len(initial_body) + 1

            # 创建GameStateTuple
            from snake_core import GameStateTuple, Point
            game_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in initial_body],
                food=Point(*initial_food) if initial_food else None
            )
            new_state, game_over, reason = snake_game_step(game_state, 10, 8, case['direction'], case['action'])

            new_length = len(new_state.snake_body)

            if case['should_eat_food']:
                if new_length > initial_length:
                    print(f"✅ {case['description']}: 蛇身长度 {initial_length} -> {new_length}")
                    success_count += 1
                else:
                    print(f"❌ {case['description']}: 期望蛇身变长，但长度不变")
            else:
                if new_length == initial_length:
                    print(f"✅ {case['description']}: 蛇身长度保持 {new_length}")
                    success_count += 1
                else:
                    print(f"❌ {case['description']}: 期望蛇身不变，但长度改变 {initial_length} -> {new_length}")

        except Exception as e:
            print(f"❌ {case['description']}: 异常 {type(e).__name__}: {e}")

    print(f"\n📊 基本得分机制测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_score_accumulation():
    """测试得分累积机制（通过蛇身长度增长验证）"""
    print("\n=== 测试得分累积机制 ===")

    # 创建初始网格：蛇头在食物位置
    grid = np.zeros((20, 15), dtype=np.int32)
    grid[8, 5] = GameState.SNAKE_BODY.value  # 蛇身
    grid[8, 6] = GameState.SNAKE_HEAD.value  # 蛇头
    grid[8, 7] = GameState.FOOD.value        # 食物在蛇头右侧

    initial_body, initial_head, initial_food = grid_to_state(grid)
    initial_length = len(initial_body) + 1
    print(f"初始蛇身长度: {initial_length}")

    # 创建GameStateTuple
    from snake_core import GameStateTuple, Point
    current_state = GameStateTuple(
        snake_body=[Point(x, y) for x, y in initial_body],
        food=Point(*initial_food) if initial_food else None
    )

    success_count = 0

    # 模拟连续吃食物
    for i in range(3):  # 吃3次食物
        new_state, game_over, reason = snake_game_step(current_state, 15, 20, 'right', 'straight')

        new_length = len(new_state.snake_body)

        if new_length > initial_length + i:
            success_count += 1
            print(f"✅ 第{i+1}次吃食物: 蛇身长度 {initial_length + i} -> {new_length}")
            # 更新状态用于下一次迭代
            if not game_over:
                current_state = new_state
        else:
            print(f"❌ 第{i+1}次吃食物: 蛇身长度未增长")
            break

    print(f"\n📊 得分累积测试: {success_count}/3 通过")
    return success_count == 3


def test_score_boundary_values():
    """测试边界情况下的吃食物"""
    print("\n=== 测试边界情况下的吃食物 ===")

    test_cases = [
        {
            'description': '蛇头在边界吃食物',
            'snake_body': [(0, 3)],
            'snake_head': (1, 3),
            'food': (2, 3),
            'direction': 'right'
        },
        {
            'description': '蛇头在角落吃食物',
            'snake_body': [(0, 0)],
            'snake_head': (1, 0),
            'food': (2, 0),
            'direction': 'right'
        },
        {
            'description': '长蛇吃食物',
            'snake_body': [(0, 3), (1, 3), (2, 3)],
            'snake_head': (3, 3),
            'food': (4, 3),
            'direction': 'right'
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            # 创建网格
            grid = np.zeros((6, 6), dtype=np.int32)
            for x, y in case['snake_body']:
                grid[y, x] = GameState.SNAKE_BODY.value
            grid[case['snake_head'][1], case['snake_head'][0]] = GameState.SNAKE_HEAD.value
            grid[case['food'][1], case['food'][0]] = GameState.FOOD.value

            initial_body, _, _ = grid_to_state(grid)
            initial_length = len(initial_body) + 1

            # 创建GameStateTuple
            initial_body, _, initial_food = grid_to_state(grid)
            from snake_core import GameStateTuple, Point
            game_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in initial_body],
                food=Point(*initial_food) if initial_food else None
            )
            new_state, game_over, reason = snake_game_step(game_state, 6, 6, case['direction'], 'straight')

            new_length = len(new_state.snake_body)

            if new_length > initial_length:
                print(f"✅ {case['description']}: 蛇身长度 {initial_length} -> {new_length}")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 吃食物失败")

        except Exception as e:
            print(f"❌ {case['description']}: 异常 {type(e).__name__}: {e}")

    print(f"\n📊 边界情况吃食物测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_score_with_game_over():
    """测试游戏结束时的状态处理"""
    print("\n=== 测试游戏结束时的状态处理 ===")

    test_cases = [
        {
            'description': '撞墙时游戏结束',
            'snake_head': (4, 2),  # 在右边界
            'direction': 'right',  # 向右移动会撞墙
            'expected_game_over': True,
            'expected_reason': 'hit_wall'
        },
        {
            'description': '撞自己时游戏结束',
            'snake_body': [(2, 2), (2, 3), (3, 3), (3, 2)],  # 形成一个方形
            'snake_head': (2, 1),  # 在方形上方
            'direction': 'down',  # 向下移动会撞到蛇身
            'expected_game_over': True,
            'expected_reason': 'hit_self'
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            # 创建网格
            grid = np.zeros((5, 5), dtype=np.int32)
            if 'snake_body' in case:
                for x, y in case['snake_body']:
                    grid[y, x] = GameState.SNAKE_BODY.value
            grid[case['snake_head'][1], case['snake_head'][0]] = GameState.SNAKE_HEAD.value
            grid[0, 0] = GameState.FOOD.value  # 食物在左上角

            # 创建GameStateTuple
            initial_body, _, initial_food = grid_to_state(grid)
            from snake_core import GameStateTuple, Point
            game_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in initial_body],
                food=Point(*initial_food) if initial_food else None
            )
            _, game_over, reason = snake_game_step(game_state, 5, 5, case['direction'], 'straight')

            game_over_correct = game_over == case['expected_game_over']
            reason_correct = reason == case['expected_reason'] if game_over else True

            if game_over_correct and reason_correct:
                print(f"✅ {case['description']}: 游戏结束={game_over}, 原因={reason}")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 游戏结束正确={game_over_correct}, 原因正确={reason_correct}")

        except Exception as e:
            print(f"❌ {case['description']}: 异常 {type(e).__name__}: {e}")

    print(f"\n📊 游戏结束状态测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_score_validation():
    """测试游戏状态验证逻辑"""
    print("\n=== 测试游戏状态验证逻辑 ===")

    test_cases = [
        {
            'description': '无效方向参数',
            'grid': np.zeros((6, 6), dtype=np.int32),
            'direction': 'invalid',
            'expected_exception': ValueError
        },
        {
            'description': '无效动作参数',
            'grid': np.zeros((6, 6), dtype=np.int32),
            'direction': 'right',
            'action': 'invalid',
            'expected_exception': ValueError
        }
    ]

    # 初始化网格
    for case in test_cases:
        case['grid'][2, 1] = GameState.SNAKE_BODY.value
        case['grid'][2, 2] = GameState.SNAKE_HEAD.value
        case['grid'][2, 3] = GameState.FOOD.value

    success_count = 0

    for case in test_cases:
        try:
            snake_game_step(case['grid'], case.get('width', 10), case.get('height', 10), case['direction'], action=case.get('action', 'straight'))
            print(f"❌ {case['description']}: 期望抛出异常，但没有")

        except case['expected_exception'] as e:
            print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}")
            success_count += 1
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 参数验证测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_score_data_types():
    """测试网格数据类型处理"""
    print("\n=== 测试网格数据类型处理 ===")

    test_cases = [
        {
            'description': '非numpy数组网格（应抛异常）',
            'grid': [[0, 0], [0, 0]],  # 列表而不是numpy数组
            'expected_exception': TypeError
        },
        {
            'description': '一维数组网格（应抛异常）',
            'grid': np.array([0, 0, 0, 0]),  # 一维数组
            'expected_exception': ValueError
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            snake_game_step(case['grid'], case.get('width', 10), case.get('height', 10), 'right', action='straight')
            print(f"❌ {case['description']}: 期望抛出异常，但没有")

        except case['expected_exception'] as e:
            print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}")
            success_count += 1
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常{type(e).__name__}: {e}")

    print(f"\n📊 网格数据类型测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


if __name__ == "__main__":
    print("🏆 开始测试积分系统的正确性")
    print("=" * 50)

    test1_passed = test_basic_scoring_mechanism()
    test2_passed = test_score_accumulation()
    test3_passed = test_score_boundary_values()
    test4_passed = test_score_with_game_over()
    test5_passed = test_score_validation()
    test6_passed = test_score_data_types()

    print("\n" + "=" * 50)
    print("📊 积分系统测试总结:")

    all_tests = [test1_passed, test2_passed, test3_passed, test4_passed, test5_passed, test6_passed]
    passed_count = sum(all_tests)

    print(f"✅ 通过: {passed_count}/{len(all_tests)}")

    if passed_count == len(all_tests):
        print("🎉 所有积分系统测试通过！")
        print("🏆 得分机制完整且正确！")
    else:
        print("⚠️  部分积分系统测试失败，需要检查得分逻辑。")

    print("\n🔍 测试覆盖:")
    print("- 基本的得分累积机制")
    print("- 连续吃食物时的得分累积")
    print("- 得分边界值处理")
    print("- 游戏结束时的得分保持")
    print("- 得分参数验证")
    print("- 得分数据类型检查")
