#!/usr/bin/env python3
"""
测试DQN算法集成

验证DQN算法是否正确集成到train.py中
"""

import sys
import os
import subprocess
from pathlib import Path


def test_dqn_integration():
    """测试DQN算法集成"""
    print("🧪 测试DQN算法集成")
    print("=" * 50)

    # 测试1: 导入测试（验证文件可以正常导入）
    print("\n📋 测试1: DQN代理文件导入测试")

    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
        from ai_agent.dqn_agent import DQNAgent
        print("✅ DQN 代理导入成功")
    except ImportError as e:
        print(f"❌ DQN 代理导入失败: {e}")
        return False

    try:
        from ai_agent.advanced_training_manager import AdvancedTrainingManager
        print("✅ 高级训练管理器导入成功")
    except ImportError as e:
        print(f"❌ 高级训练管理器导入失败: {e}")
        return False

    # 测试2: 实例化测试（验证类可以正常实例化）
    print("\n📋 测试2: 代理实例化测试")

    try:
        from ai_agent.cnn_network import create_snake_cnn
        # 创建CNN网络
        network = create_snake_cnn(10, 10, num_actions=3)

        # DQN 代理
        dqn_agent = DQNAgent(
            network=network,
            state_shape=(10, 10),
            num_actions=3,
            memory_size=1000,
            batch_size=32
        )
        print("✅ DQN 代理实例化成功")
    except Exception as e:
        print(f"❌ DQN 代理实例化失败: {e}")
        return False

    # 测试3: 训练管理器测试
    print("\n📋 测试3: 高级训练管理器")
    try:
        manager = AdvancedTrainingManager(
            algorithm='dqn',
            width=10,
            height=10,
            max_episodes=2,  # 只测试2轮
            save_freq=10
        )
        print("✅ 高级训练管理器创建成功")
    except Exception as e:
        print(f"❌ 高级训练管理器创建失败: {e}")
        return False

    print("\n🎉 DQN算法集成测试通过！")
    return True


def test_train_script():
    """测试训练脚本"""
    print("\n📋 测试4: 训练脚本测试")

    # 测试训练脚本的基本功能
    cmd = [
        sys.executable, "train.py",
        "--config", "debug",
        "--experiment-name", "test_dqn_integration",
        "--max-episodes", "1"
    ]

    try:
        result = subprocess.run(cmd, cwd=os.path.dirname(os.path.dirname(__file__)),
                              capture_output=True, text=True, timeout=120)

        if result.returncode == 0:
            print("✅ DQN训练脚本测试通过")
            success = True
        else:
            print(f"❌ DQN训练脚本测试失败: {result.stderr}")
            success = False
    except subprocess.TimeoutExpired:
        print("⏰ DQN训练脚本测试超时")
        success = False
    except Exception as e:
        print(f"❌ DQN训练脚本测试异常: {e}")
        success = False

    # 清理测试文件
    print("\n🧹 清理测试文件")
    import shutil
    experiments_dir = Path("./experiments")
    if experiments_dir.exists():
        test_exp_dir = experiments_dir / "test_dqn_integration"
        if test_exp_dir.exists():
            shutil.rmtree(test_exp_dir)
            print(f"   删除 {test_exp_dir}")

    return success


def test_help_output():
    """测试帮助输出"""
    print("\n📋 测试5: 帮助信息")
    cmd = [sys.executable, "train.py", "--help"]

    try:
        result = subprocess.run(cmd, cwd=os.path.dirname(os.path.dirname(__file__)),
                              capture_output=True, text=True)

        if "贪吃蛇AI训练脚本" in result.stdout and "config" in result.stdout:
            print("✅ 帮助信息完整")
            return True
        else:
            print("❌ 帮助信息不完整")
            return False
    except Exception as e:
        print(f"❌ 帮助测试失败: {e}")
        return False


def main():
    """主测试函数"""
    print("🧪 DQN算法集成测试")
    print("=" * 60)

    # 检查必要的文件是否存在
    required_files = [
        "train.py",
        "configs/training_configs.py",
        "ai_agent/advanced_training_manager.py",
        "ai_agent/dqn_agent.py",
        "ai_agent/cnn_network.py"
    ]

    print("📁 检查必要文件...")
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
            print(f"❌ 缺少文件: {file_path}")
        else:
            print(f"✅ 找到文件: {file_path}")

    if missing_files:
        print(f"\n❌ 缺少必要文件，无法运行测试: {missing_files}")
        return 1

    # 运行集成测试
    print("\n🚀 运行集成测试...")
    success = test_dqn_integration()

    if success:
        success &= test_train_script()

    if success:
        success &= test_help_output()

    if success:
        print("\n" + "=" * 60)
        print("🎉 所有测试通过!")
        print("✅ DQN算法已成功集成到train.py中")
        print("\n💡 使用方法:")
        print("   python train.py --config debug  # 调试模式")
        print("   python train.py --config quick_train  # 快速训练")
        print("   python train.py --config high_performance  # 高性能训练")
        return 0
    else:
        print("\n" + "=" * 60)
        print("❌ 测试失败")
        print("请检查错误信息并修复问题")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
