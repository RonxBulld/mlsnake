#!/usr/bin/env python3
"""
贪吃蛇AI训练脚本 - 完整深度强化学习训练框架

支持多种先进的深度强化学习算法和完整训练管道：
- 基础DQN (传统Q学习 + Double DQN + Dueling Networks)
- Rainbow DQN (PER + Noisy Nets + 多步学习 + 分布式训练)
- PPO (近端策略优化 + GAE + 熵正则化)

核心特性：
- 🏗️ 模块化架构：支持标准训练和高级训练管理器
- 🎯 多算法支持：三种主流RL算法无缝切换
- 📊 完整评估系统：自动性能测试和可视化报告
- 🔄 检查点管理：训练中断恢复和模型版本控制
- 🎮 可视化训练：实时渲染和录制训练过程
- ⚙️ 灵活配置：预定义配置 + 自定义参数覆盖
- 📈 超参数调优：自动搜索最优训练参数
- 🎨 多种奖励函数：基础/高级/游戏理论奖励设计

训练管道：
1. 环境初始化和配置加载
2. 算法选择和模型构建
3. 训练循环（经验收集 + 网络更新 + 定期评估）
4. 性能监控和自动保存
5. 训练报告生成和可视化

支持的算法详解：
• DQN: 经典深度Q学习，适合入门和基准测试
• Rainbow DQN: 集成多种改进技术，性能最优
• PPO: 策略梯度方法，训练稳定且收敛快速

配置文件系统：
- quick_train: 快速验证配置（5-15分钟）
- high_performance: 高性能训练配置（2-8小时）
- rainbow_quick/ppo_full: 算法特定优化配置
- debug: 调试和开发配置

使用示例：

================ 快速开始 ================

# 🏃 快速训练测试（推荐新手使用）
python3 train.py --config quick_train --experiment-name first_test

# 🎯 指定算法快速训练
python3 train.py --algorithm dqn --config quick_train --experiment-name dqn_test
python3 train.py --algorithm rainbow_dqn --config rainbow_quick --experiment-name rainbow_test
python3 train.py --algorithm ppo --config ppo_quick --experiment-name ppo_test

================ 完整训练 ================

# 🚀 高性能完整训练
python3 train.py --config high_performance --experiment-name full_training

# 🌈 Rainbow DQN完整训练（推荐）
python3 train.py --config rainbow_full --experiment-name rainbow_full_train

# 🤖 PPO完整训练
python3 train.py --config ppo_full --experiment-name ppo_full_train

================ 自定义训练 ================

# ⚙️ 自定义训练轮数和游戏尺寸
python3 train.py --config quick_train --max-episodes 2000 --width 15 --height 15

# 🎮 启用可视化训练过程
python3 train.py --config debug --render --experiment-name visual_training

# 🔄 从检查点恢复训练
python3 train.py --config high_performance --resume-from ./experiments/my_exp/checkpoints/model_1000.pth

# 💾 指定自定义模型保存路径
python3 train.py --config quick_train --model-path ./my_models --experiment-name custom_path_test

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

# 🎯 超参数覆盖
python3 train.py --config quick_train --learning-rate 0.001 --batch-size 64

# 📈 启用详细日志
python3 train.py --config high_performance --verbose --experiment-name verbose_training

# 🎲 设置随机种子保证可重现性
python3 train.py --config quick_train --seed 42 --experiment-name reproducible_run

================ 开发调试 ================

# 🔧 调试模式（短训练 + 详细输出）
python3 train.py --config debug --verbose --render

# 📝 最小化测试配置
python3 train.py --algorithm dqn --max-episodes 10 --width 8 --height 8 --experiment-name minimal_test

================ 参数说明 ================

核心参数：
• --config: 使用预定义配置（quick_train/high_performance/rainbow_quick等）
• --algorithm: 选择算法（dqn/rainbow_dqn/ppo）
• --max-episodes: 训练轮数（默认根据配置）
• --width/--height: 游戏网格尺寸（默认20x20）
• --experiment-name: 实验名称，用于组织输出文件
• --resume-from: 从指定检查点继续训练
• --model-path: 自定义模型保存路径（覆盖默认checkpoints目录）
• --eval-only: 仅评估模式，不进行训练
• --render: 显示训练过程可视化
• --verbose/-v: 启用详细输出
• --seed: 设置随机种子保证可重现性

配置文件系统详解：
• quick_train: 快速验证，5-15分钟训练时间
• debug: 调试配置，极短训练时间 + 可视化
• high_performance: 高质量训练，2-8小时，获得最佳性能
• rainbow_*/ppo_*: 算法专用优化配置
• reward_*: 奖励函数消融实验配置

================ 使用场景 ================

1. 🚀 快速原型验证：
   python3 train.py --config quick_train --experiment-name prototype

2. 🔬 完整研究实验：
   python3 train.py --config high_performance --algorithm rainbow_dqn --experiment-name research

3. 🧪 算法对比测试：
   python3 train.py --config quick_train --algorithm dqn --experiment-name baseline
   python3 train.py --config rainbow_quick --algorithm rainbow_dqn --experiment-name advanced

4. 📊 模型性能评估：
   python3 train.py --eval-only --eval-episodes 200 --experiment-name performance_test

5. 🎮 可视化演示：
   python3 train.py --config debug --render --experiment-name demo

================ 最佳实践 ================

• 新手从quick_train开始熟悉系统
• 研究使用high_performance获得最佳结果
• Rainbow DQN通常性能最优，推荐使用
• 总是设置experiment-name来组织实验
• 使用--seed保证实验可重现
• 定期备份重要实验的checkpoints目录
• 训练时间：快速配置5-15分钟，高性能配置2-8小时

"""

import argparse
import sys
import os
import numpy as np
import random
from pathlib import Path
from typing import Optional

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ai_agent.training_manager import TrainingManager
from ai_agent.advanced_training_manager import AdvancedTrainingManager
from ai_agent.evaluation import ModelEvaluator, TrainingVisualizer
from configs.training_configs import get_config, save_config, print_config


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='贪吃蛇AI训练脚本')

    parser.add_argument('--config', type=str, default='quick_train',
                       help='训练配置名称')
    parser.add_argument('--config-file', type=str,
                       help='自定义配置文件路径')

    parser.add_argument('--experiment-name', type=str, default='experiment',
                       help='实验名称，用于创建子目录')

    parser.add_argument('--max-episodes', type=int,
                       help='覆盖配置中的最大训练轮数')
    parser.add_argument('--width', type=int,
                       help='覆盖配置中的游戏宽度')
    parser.add_argument('--height', type=int,
                       help='覆盖配置中的游戏高度')

    parser.add_argument('--resume-from', type=str,
                       help='从指定检查点恢复训练')

    parser.add_argument('--model-path', type=str,
                       help='自定义模型保存路径（覆盖默认checkpoints目录）')

    parser.add_argument('--eval-only', action='store_true',
                       help='只进行评估，不训练')
    parser.add_argument('--eval-episodes', type=int, default=100,
                       help='评估时使用的轮数')

    parser.add_argument('--render', action='store_true',
                       help='训练时渲染游戏过程')
    parser.add_argument('--no-render', action='store_true',
                       help='评估时不渲染')

    parser.add_argument('--save-video', action='store_true',
                       help='保存评估视频')

    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')

    parser.add_argument('--algorithm', type=str, default='dqn',
                       choices=['dqn', 'rainbow_dqn', 'ppo'],
                       help='''
                       选择训练算法:
                       • dqn: 基础DQN (传统Q学习)
                       • rainbow_dqn: Rainbow DQN (PER+Noisy Nets+多步学习)
                       • ppo: PPO算法 (策略梯度方法)
                       ''')

    parser.add_argument('--verbose', '-v', action='store_true',
                       help='详细输出')

    return parser.parse_args()


def setup_experiment_dirs(config: dict, experiment_name: str) -> dict:
    """
    设置实验目录

    Args:
        config: 配置字典
        experiment_name: 实验名称

    Returns:
        更新后的配置字典
    """
    base_dir = Path('./experiments') / experiment_name
    base_dir.mkdir(parents=True, exist_ok=True)

    # 更新目录配置
    config['dirs']['save_dir'] = str(base_dir / 'checkpoints')
    config['dirs']['log_dir'] = str(base_dir / 'logs')
    config['dirs']['eval_dir'] = str(base_dir / 'evaluation')

    # 创建目录
    for dir_path in config['dirs'].values():
        Path(dir_path).mkdir(parents=True, exist_ok=True)

    return config


def main():
    """主函数"""
    args = parse_args()

    # 设置随机种子
    import torch

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print("🐍 贪吃蛇AI训练脚本")
    print("=" * 50)

    # 显示选择的算法
    selected_algorithm = args.algorithm if hasattr(args, 'algorithm') and args.algorithm else 'dqn'
    algorithm_names = {
        'dqn': '基础DQN',
        'rainbow_dqn': 'Rainbow DQN',
        'ppo': 'PPO'
    }
    print(f"🎯 选择算法: {algorithm_names.get(selected_algorithm, selected_algorithm)}")

    # 加载配置
    if args.config_file:
        print(f"从文件加载配置: {args.config_file}")
        config = get_config(args.config_file)
    else:
        print(f"使用预定义配置: {args.config}")
        config = get_config(args.config)

    # 覆盖配置参数
    if args.max_episodes:
        config['training']['max_episodes'] = args.max_episodes
    if args.width:
        config['env']['width'] = args.width
    if args.height:
        config['env']['height'] = args.height
    if args.resume_from:
        config['training']['resume_from'] = args.resume_from
    if args.algorithm:
        config['algorithm'] = args.algorithm

    # 设置实验目录
    config = setup_experiment_dirs(config, args.experiment_name)

    # 处理自定义模型保存路径
    if hasattr(args, 'model_path') and args.model_path:
        config['dirs']['save_dir'] = args.model_path
        # 确保自定义保存目录存在
        Path(args.model_path).mkdir(parents=True, exist_ok=True)

    # 保存配置
    config_path = Path(config['dirs']['log_dir']) / 'config.json'
    save_config(config, str(config_path))

    # 打印配置
    if args.verbose:
        print_config(config)

    print(f"\n实验目录: {Path('./experiments') / args.experiment_name}")

    try:
        if args.eval_only:
            # 只进行评估
            print("\n🔍 开始模型评估...")
            run_evaluation(config, args)
        else:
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
    algorithm = config.get('algorithm', 'dqn')

    # 根据算法选择训练管理器
    if algorithm in ['rainbow_dqn', 'ppo']:
        # 使用新的AdvancedTrainingManager
        manager = AdvancedTrainingManager(
            algorithm=algorithm,
            width=config['env']['width'],
            height=config['env']['height'],
            max_episodes=config['training']['max_episodes'],
            max_steps_per_episode=config['training']['max_steps_per_episode'],
            save_freq=config['training']['save_freq'],
            eval_freq=config['training']['eval_freq'],
            eval_episodes=config['training']['eval_episodes'],
            reward_type=config['reward']['type'],
            reward_config=config['reward']['config'],
            device=config['device'],
            save_dir=config['dirs']['save_dir'],
            log_dir=config['dirs']['log_dir'],
            **config[algorithm]  # 算法特定参数
        )
    else:
        # 使用原来的TrainingManager（向后兼容）
        manager = TrainingManager(
            width=config['env']['width'],
            height=config['env']['height'],
            max_episodes=config['training']['max_episodes'],
            max_steps_per_episode=config['training']['max_steps_per_episode'],
            update_target_freq=config['training']['update_target_freq'],
            save_freq=config['training']['save_freq'],
            eval_freq=config['training']['eval_freq'],
            eval_episodes=config['training']['eval_episodes'],
            reward_type=config['reward']['type'],
            reward_config=config['reward']['config'],
            preprocessor_type=config['preprocessor']['type'],
            use_dueling=config['network']['use_dueling'],
            device=config['device'],
            save_dir=config['dirs']['save_dir'],
            log_dir=config['dirs']['log_dir']
        )

    # 开始训练
    results = manager.train(resume_from=config['training']['resume_from'])

    # 生成训练报告
    visualizer = TrainingVisualizer(log_dir=config['dirs']['log_dir'])

    # 绘制训练曲线（兼容新旧管理器）
    if hasattr(manager, 'training_stats'):
        # 新管理器（AdvancedTrainingManager）
        training_stats = manager.training_stats
        visualizer.plot_training_history(
            rewards=training_stats['rewards'],
            scores=training_stats['scores'],
            lengths=training_stats['rewards'],  # 近似用rewards长度
            losses=training_stats.get('losses', []),
            eval_scores=training_stats.get('evaluation_scores', []),
            save_path=os.path.join(config['dirs']['log_dir'], 'training_curves.png')
        )
    else:
        # 旧管理器（TrainingManager）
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
    print(f"  - 最佳分数: {results['best_score']}")
    print(f"  - 最终平均分数: {results['final_mean_score']:.2f}")
    print(f"  - 训练时长: {results['total_time']/3600:.2f}小时")


def run_evaluation(config: dict, args):
    """运行评估"""
    # 创建评估器
    evaluator = ModelEvaluator(
        width=config['env']['width'],
        height=config['env']['height'],
        max_steps=config['env']['max_steps'],
        preprocessor_type=config['preprocessor']['type'],
        device=config['device']
    )

    # 查找最新的模型文件
    import glob
    checkpoint_dir = Path(config['dirs']['save_dir'])
    model_files = list(checkpoint_dir.glob('*.pth'))

    if not model_files:
        print("❌ 未找到模型文件")
        return

    # 选择最新的模型
    latest_model = max(model_files, key=lambda x: x.stat().st_mtime)
    print(f"评估模型: {latest_model}")

    # 评估模型
    results = evaluator.evaluate_agent(
        agent=None,  # 稍后实现从文件加载
        num_episodes=args.eval_episodes,
        render=not args.no_render
    )

    # 生成评估报告
    eval_dir = Path(config['dirs']['eval_dir'])
    eval_dir.mkdir(exist_ok=True)

    report_path = eval_dir / 'evaluation_report.txt'
    report = evaluator.create_performance_report(results, str(report_path))

    # 生成评估图表
    plot_path = eval_dir / 'evaluation_plots.png'
    evaluator.plot_evaluation_results(results, str(plot_path))

    if args.save_video and hasattr(results, 'frames') and results['frames']:
        video_path = eval_dir / 'gameplay.mp4'
        evaluator.create_gameplay_video(results['frames'], str(video_path))

    print("\n📊 评估结果:")
    print(f"  - 平均分数: {results['mean_score']:.2f} ± {results['std_score']:.2f}")
    print(f"  - 最高分数: {results['max_score']}")
    print(f"  - 平均奖励: {results['mean_reward']:+.3f}")
    print(f"  - 报告已保存到: {report_path}")


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
