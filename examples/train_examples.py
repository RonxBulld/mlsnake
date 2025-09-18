#!/usr/bin/env python3
"""
train.py 使用示例

展示如何使用train.py进行贪吃蛇AI训练
"""

import subprocess
import sys
import os


def run_command(cmd, description):
    """运行训练命令并显示执行状态

    执行指定的训练命令，并在控制台显示格式化的执行信息。
    支持键盘中断和异常处理，提供友好的用户反馈。

    Args:
        cmd: 要执行的命令列表（如['python3', 'train.py', '--config', 'basic']）
        description: 命令的描述信息，用于显示给用户

    Returns:
        bool: 命令是否执行成功（返回码为0）
    """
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
    """主函数：训练示例脚本的入口点

    展示如何使用train.py进行DQN算法训练的完整示例。
    显示可用的配置选项和训练场景，为用户提供使用指导。
    """
    print("🐍 贪吃蛇AI训练示例")
    print("=" * 60)
    print("展示如何使用train.py进行DQN算法训练")
    print("\n📚 可用配置:")
    print("   • quick_train      - 快速训练配置（5-15分钟）")
    print("   • high_performance - 高性能训练配置（2-8小时）")
    print("   • debug           - 调试配置")
    print("   • reward_*        - 不同奖励函数配置")
    print("   • network_*       - 不同网络架构配置")
    print("   • size_*          - 不同游戏尺寸配置")
    print("\n📋 示例场景:")
    print("   1. 快速训练演示")
    print("   2. 高性能完整训练")
    print("   3. 调试模式训练")
    print("   4. 自定义配置训练")
    print("   5. 消融实验")
    print("   6. 模型评估")

    # 检查是否安装了必要的依赖
    try:
        import torch
        print(f"\n✅ PyTorch版本: {torch.__version__}")
    except ImportError:
        print("\n❌ 需要安装PyTorch")
        return 1

    # 示例1: 快速训练演示
    print("\n" + "="*60)
    print("📖 示例1: 快速训练演示")
    print("="*60)
    print("使用预定义的quick_train配置")
    print("特点: 10x10网格, 500轮训练, 适合快速验证")

    cmd1 = [
        sys.executable, "train.py",
        "--config", "quick_train",
        "--experiment-name", "quick_demo",
        "--verbose"
    ]

    print(f"命令: {' '.join(cmd1)}")
    print("\n💡 这将:")
    print("   • 使用基础DQN算法")
    print("   • 快速训练（5-15分钟）")
    print("   • 自动保存模型和日志")
    print("   • 生成训练报告和可视化")

    # 示例2: 高性能训练
    print("\n" + "="*60)
    print("📖 示例2: 高性能训练")
    print("="*60)
    print("使用预定义的high_performance配置")

    cmd2 = [
        sys.executable, "train.py",
        "--config", "high_performance",
        "--experiment-name", "perf_demo",
        "--verbose"
    ]

    print(f"命令: {' '.join(cmd2)}")
    print("\n💡 这将:")
    print("   • 使用高性能配置")
    print("   • 完整训练（2-8小时）")
    print("   • 启用Dueling DQN架构")
    print("   • 使用高级奖励函数")

    # 示例3: 调试模式训练
    print("\n" + "="*60)
    print("📖 示例3: 调试模式训练")
    print("="*60)
    print("使用调试配置进行快速测试")

    cmd3 = [
        sys.executable, "train.py",
        "--config", "debug",
        "--experiment-name", "debug_demo",
        "--render"
    ]

    print(f"命令: {' '.join(cmd3)}")
    print("\n💡 这将:")
    print("   • 使用调试配置")
    print("   • 启用可视化渲染")
    print("   • 快速验证训练过程")
    print("   • 限制训练轮数为200")

    # 示例4: 消融实验 - 不同奖励函数
    print("\n" + "="*60)
    print("📖 示例4: 消融实验 - 高级奖励函数")
    print("="*60)

    cmd4 = [
        sys.executable, "train.py",
        "--config", "reward_advanced",
        "--experiment-name", "reward_advanced_test",
        "--width", "15",
        "--height", "15"
    ]

    print(f"命令: {' '.join(cmd4)}")
    print("\n💡 这将:")
    print("   • 使用高级奖励函数")
    print("   • 对比不同奖励函数的效果")
    print("   • 15x15游戏网格")

    # 示例5: 消融实验 - Dueling网络架构
    print("\n" + "="*60)
    print("📖 示例5: 消融实验 - Dueling网络")
    print("="*60)

    cmd5 = [
        sys.executable, "train.py",
        "--config", "network_dueling",
        "--experiment-name", "network_dueling_test",
        "--verbose"
    ]

    print(f"命令: {' '.join(cmd5)}")
    print("\n💡 这将:")
    print("   • 启用Dueling DQN架构")
    print("   • 对比不同网络架构的效果")
    print("   • 详细输出训练过程")

    print("\n" + "="*60)
    print("🎮 运行示例")
    print("="*60)
    print("选择要运行的示例:")
    print("1. 快速训练演示 (推荐)")
    print("2. 高性能训练")
    print("3. 调试模式训练")
    print("4. 奖励函数消融实验")
    print("5. 网络架构消融实验")
    print("6. 模型评估示例")
    print("0. 显示所有可用配置")

    try:
        choice = input("\n请选择 (0-6): ").strip()

        if choice == "1":
            success = run_command(cmd1, "快速训练演示")
        elif choice == "2":
            success = run_command(cmd2, "高性能训练")
        elif choice == "3":
            success = run_command(cmd3, "调试模式训练")
        elif choice == "4":
            success = run_command(cmd4, "奖励函数消融实验")
        elif choice == "5":
            success = run_command(cmd5, "网络架构消融实验")
        elif choice == "6":
            # 添加模型评估示例
            eval_cmd = [
                sys.executable, "train.py",
                "--eval-only",
                "--eval-episodes", "50",
                "--experiment-name", "evaluation_demo"
            ]
            success = run_command(eval_cmd, "模型评估示例")
        elif choice == "0":
            print("\n📋 所有可用配置:")
            configs = [
                "quick_train", "high_performance", "debug",
                "reward_basic", "reward_distance", "reward_advanced",
                "network_basic", "network_dueling",
                "preproc_basic", "preproc_distance",
                "size_small", "size_medium", "size_large"
            ]
            for config in configs:
                print(f"   • {config}")
            print("\n💡 使用方法:")
            print("   python train.py --config <配置名> --experiment-name <实验名>")
            print("   python train.py --eval-only  # 仅评估模式")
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
