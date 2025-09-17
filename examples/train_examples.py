#!/usr/bin/env python3
"""
train.py 使用示例

展示如何使用train.py调用Rainbow DQN和PPO算法
"""

import subprocess
import sys
import os


def run_command(cmd, description):
    """运行命令并显示描述"""
    print(f"\n{'='*60}")
    print(f"🎯 {description}")
    print(f"命令: {' '.join(cmd)}")
    print('='*60)

    try:
        result = subprocess.run(cmd, cwd=os.path.dirname(__file__))
        return result.returncode == 0
    except KeyboardInterrupt:
        print("\n⚠️  用户中断")
        return False
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def main():
    """主函数"""
    print("🚀 train.py 新功能使用示例")
    print("=" * 60)
    print("展示如何在train.py中使用Rainbow DQN和PPO算法")
    print("\n📚 可用算法:")
    print("   • dqn        - 基础DQN")
    print("   • rainbow_dqn - Rainbow DQN (PER + Noisy Nets)")
    print("   • ppo        - PPO算法")
    print("\n📋 示例场景:")
    print("   1. Rainbow DQN快速训练")
    print("   2. PPO快速训练")
    print("   3. Rainbow DQN完整训练")
    print("   4. PPO完整训练")
    print("   5. 算法对比")
    print("   6. 自定义配置")

    # 检查是否安装了必要的依赖
    try:
        import torch
        print(f"\n✅ PyTorch版本: {torch.__version__}")
    except ImportError:
        print("\n❌ 需要安装PyTorch")
        return 1

    # 示例1: Rainbow DQN快速训练
    print("\n" + "="*60)
    print("📖 示例1: Rainbow DQN快速训练")
    print("="*60)
    print("使用预定义的rainbow_quick配置")
    print("特点: 10x10网格, 500轮训练, 游戏理论奖励函数")

    cmd1 = [
        sys.executable, "train.py",
        "--config", "rainbow_quick",
        "--experiment-name", "rainbow_demo",
        "--verbose"
    ]

    print(f"命令: {' '.join(cmd1)}")
    print("\n💡 这将:")
    print("   • 使用Rainbow DQN算法")
    print("   • 启用PER和Noisy Nets")
    print("   • 使用游戏理论奖励函数")
    print("   • 启用多通道状态表示")

    # 示例2: PPO快速训练
    print("\n" + "="*60)
    print("📖 示例2: PPO快速训练")
    print("="*60)
    print("使用预定义的ppo_quick配置")

    cmd2 = [
        sys.executable, "train.py",
        "--config", "ppo_quick",
        "--experiment-name", "ppo_demo",
        "--verbose"
    ]

    print(f"命令: {' '.join(cmd2)}")

    # 示例3: 自定义算法选择
    print("\n" + "="*60)
    print("📖 示例3: 自定义算法选择")
    print("="*60)
    print("在现有配置基础上指定算法")

    cmd3 = [
        sys.executable, "train.py",
        "--config", "quick_train",
        "--algorithm", "rainbow_dqn",
        "--experiment-name", "custom_rainbow",
        "--max-episodes", "200"
    ]

    print(f"命令: {' '.join(cmd3)}")
    print("\n💡 这将:")
    print("   • 使用quick_train的基础配置")
    print("   • 覆盖算法为Rainbow DQN")
    print("   • 限制训练轮数为200")

    # 示例4: 高性能训练
    print("\n" + "="*60)
    print("📖 示例4: 高性能Rainbow DQN训练")
    print("="*60)

    cmd4 = [
        sys.executable, "train.py",
        "--config", "rainbow_full",
        "--experiment-name", "rainbow_full_train",
        "--width", "15",
        "--height", "15"
    ]

    print(f"命令: {' '.join(cmd4)}")

    # 示例5: 消融实验
    print("\n" + "="*60)
    print("📖 示例5: 消融实验 - 无多通道状态")
    print("="*60)

    cmd5 = [
        sys.executable, "train.py",
        "--config", "rainbow_no_channels",
        "--experiment-name", "rainbow_no_channels",
        "--verbose"
    ]

    print(f"命令: {' '.join(cmd5)}")
    print("\n💡 这将:")
    print("   • 使用Rainbow DQN")
    print("   • 禁用所有多通道状态表示")
    print("   • 用于对比实验")

    print("\n" + "="*60)
    print("🎮 运行示例")
    print("="*60)
    print("选择要运行的示例:")
    print("1. Rainbow DQN快速训练 (推荐)")
    print("2. PPO快速训练")
    print("3. 自定义配置示例")
    print("4. 高性能训练")
    print("5. 消融实验")
    print("0. 显示所有可用配置")

    try:
        choice = input("\n请选择 (0-5): ").strip()

        if choice == "1":
            success = run_command(cmd1, "Rainbow DQN快速训练")
        elif choice == "2":
            success = run_command(cmd2, "PPO快速训练")
        elif choice == "3":
            success = run_command(cmd3, "自定义算法配置")
        elif choice == "4":
            success = run_command(cmd4, "高性能Rainbow DQN训练")
        elif choice == "5":
            success = run_command(cmd5, "消融实验")
        elif choice == "0":
            print("\n📋 所有可用配置:")
            configs = [
                "quick_train", "high_performance",
                "rainbow_quick", "ppo_quick",
                "rainbow_full", "ppo_full",
                "rainbow_no_channels", "ppo_no_channels",
                "debug"
            ]
            for config in configs:
                print(f"   • {config}")
            print("\n💡 使用方法:")
            print("   python train.py --config <配置名>")
            print("   python train.py --algorithm <算法名>")
            return 0
        else:
            print("❌ 无效选择")
            return 1

        if success:
            print("\n✅ 示例运行完成!")
        else:
            print("\n❌ 示例运行失败")

    except KeyboardInterrupt:
        print("\n⚠️  用户中断")
        return 1

    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
