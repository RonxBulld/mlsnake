#!/usr/bin/env python3
"""
测试train.py中的新算法功能

验证Rainbow DQN和PPO算法是否正确集成到train.py中
"""

import sys
import os
import subprocess
import tempfile
import json
from pathlib import Path


def test_algorithm_integration():
    """测试算法集成"""
    print("🧪 测试算法集成")
    print("=" * 50)

    test_dir = Path("./test_output")
    test_dir.mkdir(exist_ok=True)

    # 测试1: 基础DQN（确保向后兼容）
    print("\n📋 测试1: 基础DQN兼容性")
    cmd1 = [
        sys.executable, "train.py",
        "--config", "debug",
        "--algorithm", "dqn",
        "--experiment-name", "test_dqn",
        "--max-episodes", "2"
    ]

    try:
        result1 = subprocess.run(cmd1, cwd=os.path.dirname(__file__),
                               capture_output=True, text=True, timeout=60)
        if result1.returncode == 0:
            print("✅ 基础DQN测试通过")
        else:
            print(f"❌ 基础DQN测试失败: {result1.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print("⏰ 基础DQN测试超时")
        return False

    # 测试2: Rainbow DQN
    print("\n📋 测试2: Rainbow DQN")
    cmd2 = [
        sys.executable, "train.py",
        "--config", "debug",
        "--algorithm", "rainbow_dqn",
        "--experiment-name", "test_rainbow",
        "--max-episodes", "2"
    ]

    try:
        result2 = subprocess.run(cmd2, cwd=os.path.dirname(__file__),
                               capture_output=True, text=True, timeout=60)
        if result2.returncode == 0:
            print("✅ Rainbow DQN测试通过")
        else:
            print(f"❌ Rainbow DQN测试失败: {result2.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print("⏰ Rainbow DQN测试超时")
        return False

    # 测试3: PPO
    print("\n📋 测试3: PPO算法")
    cmd3 = [
        sys.executable, "train.py",
        "--config", "debug",
        "--algorithm", "ppo",
        "--experiment-name", "test_ppo",
        "--max-episodes", "2"
    ]

    try:
        result3 = subprocess.run(cmd3, cwd=os.path.dirname(__file__),
                               capture_output=True, text=True, timeout=60)
        if result3.returncode == 0:
            print("✅ PPO测试通过")
        else:
            print(f"❌ PPO测试失败: {result3.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print("⏰ PPO测试超时")
        return False

    # 测试4: 配置验证
    print("\n📋 测试4: 配置验证")
    try:
        from configs.training_configs import get_config
        configs_to_test = ['rainbow_quick', 'ppo_quick', 'rainbow_full']

        for config_name in configs_to_test:
            config = get_config(config_name)
            if 'algorithm' in config and config['algorithm'] in ['rainbow_dqn', 'ppo']:
                print(f"✅ 配置 {config_name} 验证通过")
            else:
                print(f"❌ 配置 {config_name} 验证失败")
                return False
    except Exception as e:
        print(f"❌ 配置验证失败: {e}")
        return False

    # 清理测试文件
    print("\n🧹 清理测试文件")
    import shutil
    experiments_dir = Path("./experiments")
    if experiments_dir.exists():
        for test_exp in ["test_dqn", "test_rainbow", "test_ppo"]:
            test_exp_dir = experiments_dir / test_exp
            if test_exp_dir.exists():
                shutil.rmtree(test_exp_dir)
                print(f"   删除 {test_exp_dir}")

    return True


def test_help_output():
    """测试帮助输出"""
    print("\n📋 测试5: 帮助信息")
    cmd = [sys.executable, "train.py", "--help"]

    try:
        result = subprocess.run(cmd, cwd=os.path.dirname(__file__),
                              capture_output=True, text=True)

        if "rainbow_dqn" in result.stdout and "ppo" in result.stdout:
            print("✅ 帮助信息包含新算法")
            return True
        else:
            print("❌ 帮助信息不完整")
            return False
    except Exception as e:
        print(f"❌ 帮助测试失败: {e}")
        return False


def main():
    """主测试函数"""
    print("🧪 train.py 新算法集成测试")
    print("=" * 60)

    # 检查必要的文件是否存在
    required_files = [
        "train.py",
        "configs/training_configs.py",
        "ai_agent/advanced_training_manager.py",
        "ai_agent/rainbow_dqn_agent.py",
        "ai_agent/ppo_agent.py"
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
    success = test_algorithm_integration()

    if success:
        success &= test_help_output()

    if success:
        print("\n" + "=" * 60)
        print("🎉 所有测试通过!")
        print("✅ train.py 已成功集成 Rainbow DQN 和 PPO 算法")
        print("\n💡 使用方法:")
        print("   python train.py --algorithm rainbow_dqn")
        print("   python train.py --algorithm ppo")
        print("   python train.py --config rainbow_quick")
        print("   python train_examples.py  # 查看详细示例")
        return 0
    else:
        print("\n" + "=" * 60)
        print("❌ 测试失败")
        print("请检查错误信息并修复问题")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
