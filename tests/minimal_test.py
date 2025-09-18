#!/usr/bin/env python3
"""
最小化测试 - 只测试导入和配置
"""

def main():
    """主函数：执行最小化测试

    只测试关键模块的导入和基本功能，不进行完整的训练测试。
    用于快速验证代码完整性和依赖关系。

    Returns:
        int: 0表示测试通过，1表示测试失败
    """
    print("🧪 最小化测试")
    print("=" * 30)

    # 测试1: 导入测试
    print("📦 测试导入...")
    try:
        from ai_agent.advanced_training_manager import AdvancedTrainingManager
        print("✅ AdvancedTrainingManager")
    except Exception as e:
        print(f"❌ AdvancedTrainingManager: {e}")
        return 1

    try:
        from ai_agent.rainbow_dqn_agent import RainbowDQNAgent
        print("✅ RainbowDQNAgent")
    except Exception as e:
        print(f"❌ RainbowDQNAgent: {e}")
        return 1

    try:
        from ai_agent.ppo_agent import PPOAgent
        print("✅ PPOAgent")
    except Exception as e:
        print(f"❌ PPOAgent: {e}")
        return 1

    # 测试2: 配置测试
    print("\n⚙️ 测试配置...")
    try:
        from configs.training_configs import get_config

        config = get_config()
        if config.get('algorithm') == 'dqn':
            print("✅ DQN配置")
        else:
            print("❌ DQN配置")
            return 1

    except Exception as e:
        print(f"❌ 配置测试: {e}")
        return 1

    print("\n🎉 基本功能测试通过!")
    print("✅ 导入和配置正常")
    return 0

if __name__ == "__main__":
    import sys
    exit_code = main()
    sys.exit(exit_code)
