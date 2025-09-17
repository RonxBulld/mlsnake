#!/usr/bin/env python3
"""
简单测试train.py新算法集成

验证基本功能是否正常工作
"""

import sys
import os

def test_imports():
    """测试导入是否正常"""
    print("📦 测试导入...")
    try:
        from ai_agent.advanced_training_manager import AdvancedTrainingManager
        print("✅ AdvancedTrainingManager 导入成功")
    except ImportError as e:
        print(f"❌ AdvancedTrainingManager 导入失败: {e}")
        return False

    try:
        from ai_agent.rainbow_dqn_agent import RainbowDQNAgent
        print("✅ RainbowDQNAgent 导入成功")
    except ImportError as e:
        print(f"❌ RainbowDQNAgent 导入失败: {e}")
        return False

    try:
        from ai_agent.ppo_agent import PPOAgent
        print("✅ PPOAgent 导入成功")
    except ImportError as e:
        print(f"❌ PPOAgent 导入失败: {e}")
        return False

    return True

def test_config():
    """测试配置系统"""
    print("\n⚙️ 测试配置系统...")
    try:
        from configs.training_configs import get_config

        # 测试基础配置
        config = get_config('quick_train')
        if 'algorithm' in config:
            print("✅ 配置系统支持算法选择")
        else:
            print("❌ 配置系统缺少算法字段")
            return False

        # 测试新算法配置
        rainbow_config = get_config('rainbow_quick')
        if rainbow_config.get('algorithm') == 'rainbow_dqn':
            print("✅ Rainbow DQN配置正确")
        else:
            print("❌ Rainbow DQN配置错误")
            return False

        ppo_config = get_config('ppo_quick')
        if ppo_config.get('algorithm') == 'ppo':
            print("✅ PPO配置正确")
        else:
            print("❌ PPO配置错误")
            return False

        return True
    except Exception as e:
        print(f"❌ 配置测试失败: {e}")
        return False

def test_manager_creation():
    """测试训练管理器创建"""
    print("\n🎯 测试训练管理器创建...")
    try:
        from ai_agent.advanced_training_manager import AdvancedTrainingManager

        # 测试Rainbow DQN
        manager = AdvancedTrainingManager(
            algorithm='rainbow_dqn',
            width=8, height=8,
            max_episodes=1
        )
        print("✅ Rainbow DQN管理器创建成功")

        # 测试PPO
        manager = AdvancedTrainingManager(
            algorithm='ppo',
            width=8, height=8,
            max_episodes=1
        )
        print("✅ PPO管理器创建成功")

        return True
    except Exception as e:
        print(f"❌ 管理器创建测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("🧪 简单集成测试")
    print("=" * 40)

    success = True
    success &= test_imports()
    success &= test_config()
    success &= test_manager_creation()

    if success:
        print("\n" + "=" * 40)
        print("🎉 所有测试通过!")
        print("✅ train.py 已成功集成 Rainbow DQN 和 PPO 算法")
        print("\n🚀 现在可以运行:")
        print("   python train.py --algorithm rainbow_dqn")
        print("   python train.py --algorithm ppo")
        print("   python train.py --config rainbow_quick")
        return 0
    else:
        print("\n" + "=" * 40)
        print("❌ 测试失败")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
