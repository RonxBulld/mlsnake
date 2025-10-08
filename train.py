#!/usr/bin/env python3
"""
贪吃蛇AI训练脚本 - 专注于DQN算法的训练框架

专注于DQN算法的完整训练管道：
- 基础DQN (传统Q学习 + Double DQN + Dueling Networks)

核心特性：
- 🏗️ 模块化架构：专注于DQN算法的高效训练
- 📊 完整评估系统：自动性能测试和可视化报告
- 🎮 可视化训练：实时渲染和录制训练过程
- ⚙️ 灵活配置：预定义配置 + 自定义参数覆盖
- 🎨 多种奖励函数：基础/高级奖励设计

训练管道：
1. 环境初始化和配置加载
2. DQN模型构建
3. 训练循环（经验收集 + 网络更新 + 定期评估）
4. 性能监控和自动保存
5. 训练报告生成和可视化

算法详解：
• DQN: 经典深度Q学习，包含Double DQN和Dueling Networks

配置文件系统：
- 默认配置: 标准训练配置（推荐使用）
- 自定义配置文件: 通过 --config-file 参数指定

使用示例：

================ 快速开始 ================

# 🏃 快速训练测试（推荐新手使用）
python3 train.py --experiment-name first_test

================ 完整训练 ================

# 🚀 完整训练（可通过参数覆盖）
python3 train.py --max-episodes 5000 --experiment-name full_training

# ⚡ 高性能优化训练（推荐）
python3 train.py --max-episodes 10000 --experiment-name optimized_training

================ 自定义训练 ================

# ⚙️ 自定义训练轮数和游戏尺寸
python3 train.py --max-episodes 2000 --width 15 --height 15 --experiment-name custom_training

# 🎮 启用可视化训练过程
python3 train.py --render --experiment-name visual_training



================ 模型评估 ================

# 📊 只进行模型评估（不训练）
python3 train.py --eval-only --eval-episodes 100 --experiment-name evaluation_only

# 🎬 评估时保存游戏录像
python3 train.py --eval-only --save-video --eval-episodes 50 --experiment-name video_eval

# 🔍 详细评估输出
python3 train.py --eval-only --verbose --experiment-name detailed_eval

================ 高级用法 ================

# 🧪 使用自定义配置文件
python3 train.py --config-file ./my_custom_config.json --experiment-name custom_config

# 🎯 超参数覆盖（通过命令行参数）
python3 train.py --learning-rate 0.001 --batch-size 64 --experiment-name custom_params

# 📈 启用详细日志
python3 train.py --verbose --experiment-name verbose_training

# 🎲 设置随机种子保证可重现性
python3 train.py --seed 42 --experiment-name reproducible_run

================ 开发调试 ================

# 🔧 调试模式（短训练 + 详细输出）
python3 train.py --max-episodes 100 --verbose --render --experiment-name debug_training

# 📝 最小化测试配置
python3 train.py --max-episodes 50 --experiment-name minimal_test

================ 参数说明 ================

核心参数：
• --config-file: 指定自定义配置文件路径（JSON格式）
• --max-episodes: 训练轮数（默认10000）
• --width/--height: 游戏网格尺寸（默认20x20）
• --experiment-name: 实验名称，用于组织输出文件
• --eval-only: 仅评估模式，不进行训练
• --render: 显示训练过程可视化
• --verbose/-v: 启用详细输出
• --seed: 设置随机种子保证可重现性

配置文件系统详解：
• 默认配置: 标准DQN训练配置（推荐使用）
• 自定义配置: 通过JSON文件自定义所有训练参数
  - 支持修改网络架构、训练参数、奖励函数等
  - 详见 configs/training_configs.py 中的配置格式

================ 使用场景 ================

1. 🚀 快速原型验证：
   python3 train.py --max-episodes 500 --experiment-name prototype

2. 🔬 完整研究实验：
   python3 train.py --max-episodes 10000 --experiment-name research

3. 🧪 参数对比测试：
   python3 train.py --max-episodes 1000 --experiment-name baseline
   python3 train.py --max-episodes 5000 --learning-rate 0.001 --experiment-name advanced

4. 📊 模型性能评估：
   python3 train.py --eval-only --eval-episodes 200 --experiment-name performance_test

5. 🎮 可视化演示：
   python3 train.py --max-episodes 100 --render --experiment-name demo

================ 最佳实践 ================

• 新手从默认配置开始熟悉系统（约30分钟）
• 完整训练建议设置 --max-episodes 5000-10000
• 总是设置 --experiment-name 来组织实验
• 使用 --seed 保证实验可重现性
• 可通过 --config-file 使用自定义配置文件进行高级配置
• 训练时间：根据 --max-episodes 参数调整，通常1000轮约5-15分钟

"""

import argparse
import sys
import os
import numpy as np
import random
import subprocess
from pathlib import Path
from typing import Optional

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# TrainingManager 已移除，使用 AdvancedTrainingManager
from ai_agent.advanced_training_manager import AdvancedTrainingManager
from ai_agent.evaluation import ModelEvaluator, TrainingVisualizer
from configs.training_configs import get_config, save_config, print_config


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='贪吃蛇AI训练脚本')

    parser.add_argument('--config-file', type=str,
                       help='自定义配置文件路径（JSON格式）')

    parser.add_argument('--experiment-name', type=str, default='experiment',
                       help='实验名称，用于创建子目录')

    parser.add_argument('--experiments-dir', type=str,
                       help='实验根目录路径（默认: ./experiments）')

    parser.add_argument('--max-episodes', type=int,
                       help='覆盖配置中的最大训练轮数')
    parser.add_argument('--width', type=int,
                       help='覆盖配置中的游戏宽度')
    parser.add_argument('--height', type=int,
                       help='覆盖配置中的游戏高度')
    parser.add_argument('--batch-size', type=int,
                       help='覆盖配置中的批次大小')

    parser.add_argument('--checkpoint-freq', type=int,
                       help='覆盖配置中的检查点保存频率')

    parser.add_argument('--eval-only', action='store_true',
                       help='只进行评估，不训练')
    parser.add_argument('--eval-episodes', type=int, default=100,
                       help='评估时使用的轮数')

    parser.add_argument('--render', action='store_true',
                       help='训练时渲染游戏过程')
    parser.add_argument('--render-delay', type=float, default=0.05,
                       help='渲染延时时间（秒，默认0.05秒）')
    parser.add_argument('--no-render', action='store_true',
                       help='评估时不渲染')

    parser.add_argument('--save-video', action='store_true',
                       help='保存评估视频')

    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')


    parser.add_argument('--verbose', '-v', action='store_true',
                       help='详细输出')

    parser.add_argument('--resume', action='store_true',
                       help='从之前的训练中恢复模型和统计信息')

    # 目标网络更新策略参数
    parser.add_argument('--update-target-per-episode', action='store_true',
                       help='启用每局更新目标网络策略')
    parser.add_argument('--target-update-freq', type=int, default=1000,
                       help='目标网络更新频率（步数，默认1000）')

    # Profiling参数
    parser.add_argument('--profile', action='store_true',
                       help='启用性能profiling并生成火焰图')
    parser.add_argument('--profile-output', type=str, default='flamegraph.html',
                       help='火焰图输出文件路径（默认：flamegraph.html）')
    parser.add_argument('--profile-duration', type=int, default=60,
                       help='profiling持续时间（秒，默认60秒）')

    return parser.parse_args()


def setup_experiment_dirs(config: dict, experiment_name: str, experiments_dir: Optional[str] = None) -> dict:
    """
    设置实验目录

    Args:
        config: 配置字典
        experiment_name: 实验名称
        experiments_dir: 实验根目录路径，默认为 './experiments'

    Returns:
        更新后的配置字典
    """
    if experiments_dir is None:
        experiments_dir = './experiments'
    base_dir = Path(experiments_dir) / experiment_name
    base_dir.mkdir(parents=True, exist_ok=True)

    # 更新目录配置
    config['dirs']['log_dir'] = str(base_dir / 'logs')
    config['dirs']['eval_dir'] = str(base_dir / 'evaluation')

    # 创建目录
    for dir_path in config['dirs'].values():
        Path(dir_path).mkdir(parents=True, exist_ok=True)

    return config


def main():
    """主函数：贪吃蛇AI训练脚本的入口点

    执行完整的DQN训练流程：
    1. 解析命令行参数
    2. 设置随机种子确保可重复性
    3. 加载和配置训练参数
    4. 初始化训练管理器
    5. 执行训练过程
    6. 保存训练结果和配置

    这是训练脚本的主要执行函数，负责协调整个训练流程。
    """
    args = parse_args()

    # 设置随机种子
    import torch

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print("🐍 贪吃蛇AI训练脚本")
    print("=" * 50)

    # 显示选择的算法
    print("🎯 使用算法: 基础DQN")

    # 加载配置
    if args.config_file:
        print(f"从文件加载配置: {args.config_file}")
        config = get_config(args.config_file)
    else:
        print("使用默认训练配置")
        config = get_config()

    # 覆盖配置参数
    if args.max_episodes:
        config['training']['max_episodes'] = args.max_episodes
    if args.width:
        config['env']['width'] = args.width
    if args.height:
        config['env']['height'] = args.height
    if args.batch_size:
        config['dqn']['batch_size'] = args.batch_size
    if args.checkpoint_freq:
        config['dqn']['checkpoint_freq'] = args.checkpoint_freq

    # 覆盖目标网络更新参数
    if args.update_target_per_episode:
        config['dqn']['update_target_per_episode'] = True
        print("🎯 已启用每局更新目标网络策略")
    # 仅当用户显式传入 --target-update-freq 时才覆盖配置
    if '--target-update-freq' in sys.argv:
        config['dqn']['target_update_freq'] = args.target_update_freq

    # 固定使用DQN算法
    config['algorithm'] = 'dqn'

    # 设置实验目录
    config = setup_experiment_dirs(config, args.experiment_name, args.experiments_dir)


    # 保存配置
    config_path = Path(config['dirs']['log_dir']) / 'config.json'
    save_config(config, str(config_path))

    # 打印配置
    if args.verbose:
        print_config(config)

    print(f"\n实验目录: {Path('./experiments') / args.experiment_name}")

    try:
        # Profiling模式
        if args.profile:
            print("\n🔥 启用性能profiling模式")
            print(f"📊 将生成火焰图到: {args.profile_output}")
            print(f"⏱️  profiling持续时间: {args.profile_duration}秒")

            # 构建py-spy命令
            cmd = [
                'py-spy', 'record',
                '--output', args.profile_output,
                '--duration', str(args.profile_duration),
                '--format', 'flamegraph',
                '--', sys.executable, __file__
            ]

            # 重新构建命令行参数（排除profiling相关参数）
            original_args = sys.argv[1:]
            filtered_args = []
            i = 0
            while i < len(original_args):
                arg = original_args[i]
                # 处理profiling相关参数
                if arg == '--profile':
                    # --profile 是标志参数，没有值，直接跳过
                    i += 1
                    continue
                elif arg in ['--profile-output', '--profile-duration']:
                    # 这些参数有值，跳过参数和值
                    i += 2
                    continue
                elif arg.startswith('--profile'):
                    # 处理 --profile=value 形式的参数
                    i += 1
                    continue
                else:
                    filtered_args.append(arg)
                    i += 1
            cmd.extend(filtered_args)

            subprocess.run(cmd)
            print(f"\n✅ 火焰图已生成: {args.profile_output}")
            return 0

        # 训练模式
        print("\n🚀 开始训练...")
        run_training(config, args)

    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    print("\n✅ 任务完成!")
    return 0


def run_training(config: dict, args):
    """运行训练"""
    # 使用AdvancedTrainingManager进行DQN训练
    manager = AdvancedTrainingManager(
        algorithm='dqn',
        width=config['env']['width'],
        height=config['env']['height'],
        max_episodes=config['training']['max_episodes'],
        max_steps_per_episode=config['training']['max_steps_per_episode'],
        train_freq=config['training'].get('train_freq', 4),
        eval_freq=config['training']['eval_freq'],
        eval_episodes=config['training']['eval_episodes'],
        reward_type=config['reward']['type'],
        reward_config=config['reward']['config'],
        preprocessor_type=config['preprocessor']['type'],
        device=config['device'],
        log_dir=config['dirs']['log_dir'],
        render=args.render,  # 传递render参数
        render_delay=args.render_delay,  # 传递渲染延时参数
        resume=args.resume,  # 传递resume参数
        **config['dqn']  # DQN算法参数
    )

    # 开始训练
    results = manager.train()

    # 生成训练报告
    visualizer = TrainingVisualizer(log_dir=config['dirs']['log_dir'])

    # 绘制训练曲线（兼容新旧管理器）
    if hasattr(manager, 'training_stats'):
        # 新管理器（AdvancedTrainingManager）
        training_stats = manager.training_stats
        visualizer.plot_training_history(
            rewards=training_stats['rewards'],
            scores=training_stats['scores'],
            lengths=training_stats.get('lengths', training_stats['rewards']),  # 使用正确的episode lengths
            losses=training_stats.get('losses', []),
            eval_scores=training_stats.get('eval_scores', []),  # 统一字段名称
            save_path=os.path.join(config['dirs']['log_dir'], 'training_curves.png')
        )
    else:
        # TrainingManager 已移除，统一使用 AdvancedTrainingManager
        visualizer.plot_training_history(
            rewards=manager.episode_rewards,
            scores=manager.episode_scores,
            lengths=manager.episode_lengths,
            losses=manager.losses if hasattr(manager, 'losses') else None,
            eval_scores=manager.eval_scores if hasattr(manager, 'eval_scores') else None,
            save_path=os.path.join(config['dirs']['log_dir'], 'training_curves.png')
        )

    # 生成训练报告
    if hasattr(manager, 'get_training_summary'):
        training_stats = manager.get_training_summary()
    else:
        # 为旧管理器创建兼容的统计信息
        training_stats = {
            'total_episodes': len(manager.episode_scores),
            'final_mean_score': np.mean(manager.episode_scores[-100:]) if manager.episode_scores else 0,
            'max_score': max(manager.episode_scores) if manager.episode_scores else 0,
        }

    report = visualizer.create_training_report(
        training_stats,
        save_path=os.path.join(config['dirs']['log_dir'], 'training_report.txt')
    )

    if args.verbose:
        print("\n训练报告:")
        print(report)

    print("\n📊 训练结果:")
    print(f"  - 总轮数: {results['total_episodes']}")
    print(f"  - 最佳分数: {results['final_score']['max']}")
    print(f"  - 最终平均分数: {results['final_score']['mean']:.2f}")
    print(f"  - 训练时长: {results['training_time']/3600:.2f}小时")


from ai_agent.dqn_agent import DQNAgent




if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
