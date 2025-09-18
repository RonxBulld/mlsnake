"""
测试随机食物生成的逻辑完整性
验证食物生成算法的正确性、随机性和边界情况处理
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
import numpy as np
from collections import Counter
from snake_core import generate_random_food, state_to_grid, grid_to_state, GameState, Point, GameStateTuple


def test_basic_food_generation():
    """测试基本的食物生成逻辑"""
    print("=== 测试基本的食物生成逻辑 ===")

    width, height = 10, 8

    # 先导入需要的函数
    from snake_core import Point, grid_to_state, state_to_grid

    test_cases = [
        {
            'description': '空蛇身',
            'snake_body': [],
            'snake_head': Point(5, 4),
            'expected_available': width * height - 1  # 除蛇头外的所有位置
        },
        {
            'description': '单节蛇身',
            'snake_body': [Point(2, 3)],
            'snake_head': Point(5, 4),
            'expected_available': width * height - 2  # 除蛇头和蛇身外的所有位置
        },
        {
            'description': '多节蛇身',
            'snake_body': [Point(2, 3), Point(3, 3), Point(4, 3)],
            'snake_head': Point(5, 4),
            'expected_available': width * height - 4
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            # 生成多个食物位置，验证它们都不与蛇身重叠
            generated_positions = []
            valid_count = 0

            for _ in range(min(50, case['expected_available'] * 2)):  # 生成足够多的样本
                # 创建网格状态
                grid = state_to_grid(width, height, case['snake_body'], case['snake_head'], (0, 0))  # 食物位置暂时设为(0,0)
                # 转换为GameStateTuple
                body, head, food = grid_to_state(grid)
                from snake_core import GameStateTuple, Point
                game_state = GameStateTuple(
                    snake_body=[Point(x, y) for x, y in body],
                    food=Point(*food) if food else None
                )
                food_pos = generate_random_food(game_state, width, height)

                if food_pos != (-1, -1):
                    generated_positions.append(food_pos)

                    # 验证食物不与蛇身重叠
                    occupied = set(case['snake_body'] + [case['snake_head']])
                    if food_pos not in occupied:
                        valid_count += 1

            if valid_count == len(generated_positions) and len(generated_positions) > 0:
                print(f"✅ {case['description']}: 生成了{len(generated_positions)}个有效位置")
                success_count += 1
            else:
                print(f"❌ {case['description']}: 发现{len(generated_positions) - valid_count}个无效位置")

        except Exception as e:
            print(f"❌ {case['description']}: 异常 {type(e).__name__}: {e}")

    print(f"\n📊 基本食物生成测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_food_randomness():
    """测试食物的随机性分布"""
    print("\n=== 测试食物的随机性分布 ===")

    width, height = 6, 6
    from snake_core import Point
    snake_body = [Point(0, 0), Point(1, 0)]  # 只占用左上角的两个位置
    snake_head = Point(5, 5)  # 蛇头在右下角

    # 生成大量食物位置
    sample_size = 1000
    positions = []

    try:
        for _ in range(sample_size):
            # 创建网格状态，确保临时食物位置不与蛇身重叠
            occupied = set(snake_body + [snake_head])
            temp_food = None
            for x in range(width):
                for y in range(height):
                    if (x, y) not in occupied:
                        temp_food = (x, y)
                        break
                if temp_food:
                    break

            if temp_food is None:
                # 如果找不到空位置，说明区域已满
                temp_food = (0, 0)  # 即使重叠也没关系，因为我们要测试满的情况

            grid = state_to_grid(width, height, snake_body, snake_head, temp_food)
            # 转换为GameStateTuple
            body, head, food = grid_to_state(grid)
            from snake_core import GameStateTuple, Point
            game_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in body],
                food=Point(*food) if food else None
            )
            food_pos = generate_random_food(game_state, width, height)
            if food_pos != (-1, -1):
                positions.append(food_pos)

        if len(positions) == 0:
            print("❌ 无法生成食物位置")
            return False

        # 统计每个位置出现的频率
        position_counts = Counter(positions)
        total_positions = len(position_counts)

        print(f"生成了{len(positions)}个食物位置，覆盖了{total_positions}个不同位置")

        # 计算期望的可用位置数量（需要考虑临时食物位置也被占用）
        occupied = set(snake_body + [snake_head])
        # 临时食物位置也被占用，所以需要额外减去1
        expected_available = width * height - len(occupied) - 1

        if total_positions == expected_available:
            print("✅ 覆盖了所有可用位置")

            # 检查分布是否相对均匀
            avg_count = len(positions) / total_positions
            max_count = max(position_counts.values())
            min_count = min(position_counts.values())

            # 允许的最大不均匀度（最大值不应该超过平均值的3倍）
            if max_count <= avg_count * 3:
                print(f"分布均匀: 平均{avg_count:.1f}次")
            else:
                print(f"分布不均匀: 平均{avg_count:.1f}次")
                print(f"   最大:{max_count}, 最小:{min_count}")
            return max_count <= avg_count * 3
        else:
            print(f"❌ 期望{expected_available}个可用位置，实际覆盖了{total_positions}个")
            return False

    except Exception as e:
        print(f"❌ 随机性测试异常: {type(e).__name__}: {e}")
        return False


def test_full_occupied_area():
    """测试游戏区域完全被占满的情况"""
    print("\n=== 测试游戏区域完全被占满的情况 ===")

    width, height = 4, 4

    # 创建完全占满的游戏区域
    snake_body = []
    for x in range(width):
        for y in range(height):
            if (x, y) != (3, 3):  # 蛇头位置
                snake_body.append((x, y))

    snake_head = (3, 3)  # 蛇头在最后一个位置

    try:
        # 创建网格状态
        grid = state_to_grid(width, height, snake_body, snake_head, (0, 0))
        # 转换为GameStateTuple
        body, head, food = grid_to_state(grid)
        from snake_core import GameStateTuple, Point
        game_state = GameStateTuple(
            snake_body=[Point(x, y) for x, y in body],
            food=Point(*food) if food else None
        )
        food_pos = generate_random_food(game_state, width, height)

        if food_pos == (-1, -1):
            print("✅ 完全占满区域正确返回(-1, -1)")
            return True
        else:
            print(f"❌ 完全占满区域错误返回: {food_pos}")
            return False

    except Exception as e:
        print(f"❌ 完全占满测试异常: {type(e).__name__}: {e}")
        return False


def test_boundary_scenarios():
    """测试边界情况下的食物生成"""
    print("\n=== 测试边界情况下的食物生成 ===")

    test_cases = [
        {
            'description': '最小游戏区域（2x2）',
            'width': 2,
            'height': 2,
            'snake_body': [(0, 0)],
            'snake_head': (1, 0),
            'expected_possible': True
        },
        {
            'description': '最小游戏区域（1x1）',
            'width': 1,
            'height': 1,
            'snake_body': [],
            'snake_head': (0, 0),
            'expected_possible': False  # 蛇头占满了整个区域
        },
        {
            'description': '极端长条形区域（1x10）',
            'width': 1,
            'height': 10,
            'snake_body': [(0, 1), (0, 2), (0, 3)],
            'snake_head': (0, 0),
            'expected_possible': True
        },
        {
            'description': '极端扁平区域（10x1）',
            'width': 10,
            'height': 1,
            'snake_body': [(1, 0), (2, 0)],
            'snake_head': (0, 0),
            'expected_possible': True
        }
    ]

    success_count = 0

    for case in test_cases:
        try:
            # 创建网格状态
            grid = state_to_grid(case['width'], case['height'], case['snake_body'], case['snake_head'], (0, 0))
            # 转换为GameStateTuple
            body, head, food = grid_to_state(grid)
            from snake_core import GameStateTuple, Point
            game_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in body],
                food=Point(*food) if food else None
            )
            food_pos = generate_random_food(game_state, case['width'], case['height'])

            if case['expected_possible']:
                if food_pos != (-1, -1):
                    # 验证生成的食物位置是有效的
                    occupied = set(case['snake_body'] + [case['snake_head']])
                    if food_pos not in occupied and 0 <= food_pos[0] < case['width'] and 0 <= food_pos[1] < case['height']:
                        print(f"✅ {case['description']}: 成功生成食物 {food_pos}")
                        success_count += 1
                    else:
                        print(f"❌ {case['description']}: 生成无效食物位置 {food_pos}")
                else:
                    print(f"❌ {case['description']}: 期望能生成食物，但返回{-1, -1}")
            else:
                if food_pos == (-1, -1):
                    print(f"✅ {case['description']}: 正确返回(-1, -1)")
                    success_count += 1
                else:
                    print(f"❌ {case['description']}: 期望返回(-1, -1)，但生成 {food_pos}")

        except Exception as e:
            print(f"❌ {case['description']}: 异常 {type(e).__name__}: {e}")

    print(f"\n📊 边界情况测试: {success_count}/{len(test_cases)} 通过")
    return success_count == len(test_cases)


def test_input_validation():
    """测试输入参数验证"""
    print("\n=== 测试输入参数验证 ===")

    width, height = 5, 5
    snake_body = [(1, 1)]
    snake_head = (2, 2)

    invalid_inputs = [
        {
            'description': '无效width（负数）',
            'width': -1,
            'height': height,
            'expected_exception': ValueError
        },
        {
            'description': '无效width（零）',
            'width': 0,
            'height': height,
            'expected_exception': ValueError
        },
        {
            'description': '无效height（负数）',
            'width': width,
            'height': -1,
            'expected_exception': ValueError
        },
        {
            'description': '无效height（零）',
            'width': width,
            'height': 0,
            'expected_exception': ValueError
        }
    ]

    success_count = 0

    for case in invalid_inputs:
        try:
            # 创建网格状态
            grid = state_to_grid(case['width'], case['height'], snake_body, snake_head, (0, 0))
            generate_random_food(grid)
            print(f"❌ {case['description']}: 期望抛出异常，但没有")
        except case['expected_exception']:
            print(f"✅ {case['description']}: 正确抛出{case['expected_exception'].__name__}")
            success_count += 1
        except Exception as e:
            print(f"❌ {case['description']}: 抛出意外异常 {type(e).__name__}: {e}")

    print(f"\n📊 输入验证测试: {success_count}/{len(invalid_inputs)} 通过")
    return success_count == len(invalid_inputs)


def test_food_generation_consistency():
    """测试食物生成的一致性（使用固定随机种子）"""
    print("\n=== 测试食物生成的一致性 ===")

    width, height = 8, 6
    snake_body = [(2, 2), (3, 2)]
    snake_head = (4, 2)

    # 使用固定种子测试一致性
    test_results = []

    for seed in [42, 123, 999]:
        random.seed(seed)
        positions = []

        # 生成多个位置
        for _ in range(10):
            # 创建网格状态，确保临时食物位置不与蛇身重叠
            occupied = set(snake_body + [snake_head])
            temp_food = None
            for x in range(width):
                for y in range(height):
                    if (x, y) not in occupied:
                        temp_food = (x, y)
                        break
                if temp_food:
                    break

            if temp_food is None:
                # 如果找不到空位置，说明区域已满
                temp_food = (0, 0)  # 即使重叠也没关系，因为我们要测试满的情况

            grid = state_to_grid(width, height, snake_body, snake_head, temp_food)
            # 转换为GameStateTuple
            body, head, food = grid_to_state(grid)
            from snake_core import GameStateTuple, Point
            game_state = GameStateTuple(
                snake_body=[Point(x, y) for x, y in body],
                food=Point(*food) if food else None
            )
            food_pos = generate_random_food(game_state, width, height)
            if food_pos != (-1, -1):
                positions.append(food_pos)

        test_results.append(positions)
        print(f"种子{seed}: 生成{len(positions)}个位置")

    # 验证不同种子产生的结果不同（一致性）
    if len(set(tuple(positions) for positions in test_results)) == len(test_results):
        print("✅ 不同种子产生的结果不同")
        return True
    else:
        print("❌ 不同种子产生的结果相同（随机性不足）")
        return False


if __name__ == "__main__":
    print("🍎 开始测试随机食物生成的逻辑完整性")
    print("=" * 50)

    test1_passed = test_basic_food_generation()
    test2_passed = test_food_randomness()
    test3_passed = test_full_occupied_area()
    test4_passed = test_boundary_scenarios()
    test5_passed = test_input_validation()
    test6_passed = test_food_generation_consistency()

    print("\n" + "=" * 50)
    print("📊 随机食物生成测试总结:")

    all_tests = [test1_passed, test2_passed, test3_passed, test4_passed, test5_passed, test6_passed]
    passed_count = sum(all_tests)

    print(f"✅ 通过: {passed_count}/{len(all_tests)}")

    if passed_count == len(all_tests):
        print("🎉 所有随机食物生成测试通过！")
        print("🍎 食物生成逻辑完整且正确！")
    else:
        print("⚠️  部分测试失败，需要检查食物生成逻辑。")

    print("\n🔍 测试覆盖:")
    print("- 基本食物生成逻辑")
    print("- 食物随机性分布")
    print("- 完全占满区域处理")
    print("- 边界情况处理")
    print("- 输入参数验证")
    print("- 生成一致性验证")