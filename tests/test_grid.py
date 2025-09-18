"""
贪吃蛇游戏状态功能测试（使用GameStateTuple接口）
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from snake_core import (
    snake_game_step,
    create_initial_state,
    GameState,
    GameStateTuple,
    Point
)



def test_state_creation():
    """测试GameStateTuple的创建"""
    print("=== 测试GameStateTuple创建 ===")
    
    # 创建测试状态
    snake_body = [Point(5, 4), Point(4, 4), Point(3, 4)]  # 从蛇头到蛇尾
    snake_head = Point(5, 4)
    food = Point(7, 6)

    state = GameStateTuple(snake_body=snake_body, food=food)
    
    print("创建的状态:")
    print(f"  蛇身: {state.snake_body}")
    print(f"  蛇头: {state.head}")
    print(f"  食物: {state.food}")
    
    # 验证结果
    assert state.snake_body == snake_body
    assert state.head == snake_head  # 蛇头应该是snake_body[0]
    assert state.snake_head == snake_head  # 兼容性接口
    assert state.food == food
    print("✓ GameStateTuple创建测试通过")


def test_game_step_integration():
    """测试与游戏步骤的集成"""
    print("\n=== 测试与游戏步骤的集成 ===")
    
    # 创建初始状态
    state = create_initial_state(10, 10)
    
    print("初始状态:")
    print(f"  蛇身: {state.snake_body}")
    print(f"  蛇头: {state.head}")
    print(f"  食物: {state.food}")
    
    # 执行一步游戏
    new_state, game_over, reason = snake_game_step(state, 10, 10, 'right', 'straight')
    
    print("执行动作后的状态:")
    print(f"  蛇身: {new_state.snake_body}")
    print(f"  蛇头: {new_state.head}")  # 使用推荐的新接口
    print(f"  食物: {new_state.food}")
    print(f"  游戏结束: {game_over}, 原因: {reason}")
    
    # 验证基本逻辑
    assert not game_over  # 初始状态下不应该结束游戏
    assert isinstance(new_state, GameStateTuple)
    print("✓ 游戏步骤集成测试通过")


def test_food_eating():
    """测试吃食物逻辑"""
    print("\n=== 测试吃食物逻辑 ===")
    
    # 创建蛇头在食物位置的状态
    state = GameStateTuple(
        snake_body=[Point(5, 5)],  # 蛇身包含蛇头
        food=Point(5, 5)  # 蛇头正好在食物位置
    )
    
    print("吃食物前的状态:")
    print(f"  蛇身: {state.snake_body}")
    print(f"  蛇头: {state.head}")
    print(f"  食物: {state.food}")
    
    # 执行移动（应该吃到食物）
    new_state, game_over, reason = snake_game_step(state, 10, 10, 'right', 'straight')
    
    print("吃食物后的状态:")
    print(f"  蛇身: {new_state.snake_body}")
    print(f"  蛇头: {new_state.head}")  # 使用推荐的新接口
    print(f"  食物: {new_state.food}")
    
    # 验证吃食物逻辑
    assert len(new_state.snake_body) > len(state.snake_body)  # 蛇身应该增长
    assert new_state.food is None  # 食物应该被吃掉
    assert not game_over
    print("✓ 吃食物逻辑测试通过")


def test_collision_detection():
    """测试碰撞检测"""
    print("\n=== 测试碰撞检测 ===")
    
    # 创建蛇即将撞墙的状态
    state = GameStateTuple(
        snake_body=[Point(0, 0), Point(0, 1)],  # 从蛇头到蛇尾
        food=Point(5, 5)
    )
    
    print("撞墙前的状态:")
    print(f"  蛇身: {state.snake_body}")
    print(f"  蛇头: {state.head}")
    
    # 尝试向左移动（应该撞墙）
    new_state, game_over, reason = snake_game_step(state, 10, 10, 'left', 'straight')
    
    print("撞墙后的状态:")
    print(f"  游戏结束: {game_over}, 原因: {reason}")
    
    # 验证碰撞检测
    assert game_over
    assert reason == 'hit_wall'
    print("✓ 碰撞检测测试通过")


if __name__ == "__main__":
    try:
        test_state_creation()
        test_game_step_integration()
        test_food_eating()
        test_collision_detection()
        
        print("\n🎉 所有状态功能测试通过！")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
