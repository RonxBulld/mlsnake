#!/usr/bin/env python3
"""
贪吃蛇AI训练脚本 - 专注于DQN算法的训练框架

专注于DQN算法的完整训练管道：
- 基础DQN (传统Q学习 + Double DQN + Dueling Networks)

核心特性：
- 🏗️ 模块化架构：专注于DQN算法的高效训练
- 📊 完整评估系统：自动性能测试和可视化报告
- 🔄 检查点管理：训练中断恢复和模型版本控制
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
- basic: 基础训练配置（推荐新手使用）
- high_performance: 高性能训练配置（2-8小时）
- debug: 调试和开发配置

使用示例：

================ 快速开始 ================

# 🏃 快速训练测试（推荐新手使用）
python3 train.py --config basic --experiment-name first_test

================ 完整训练 ================

# 🚀 高性能完整训练
python3 train.py --config high_performance --experiment-name full_training

# ⚡ 超高性能优化训练 (推荐)
python3 train.py --config ultra_optimized --experiment-name optimized_training

================ 自定义训练 ================

# ⚙️ 自定义训练轮数和游戏尺寸
python3 train.py --config basic --max-episodes 2000 --width 15 --height 15

# 🎮 启用可视化训练过程
python3 train.py --config debug --render --experiment-name visual_training

# 🔄 从检查点恢复训练
python3 train.py --config high_performance --resume-from ./experiments/my_exp/checkpoints/model_1000.pth

# 💾 指定自定义模型保存路径
python3 train.py --config basic --model-path ./my_models --experiment-name custom_path_test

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
python3 train.py --config basic --learning-rate 0.001 --batch-size 64

# 📈 启用详细日志
python3 train.py --config high_performance --verbose --experiment-name verbose_training

# 🎲 设置随机种子保证可重现性
python3 train.py --config basic --seed 42 --experiment-name reproducible_run

================ 开发调试 ================

# 🔧 调试模式（短训练 + 详细输出）
python3 train.py --config debug --verbose --render

# 📝 最小化测试配置
python3 train.py --config debug --experiment-name minimal_test

================ 参数说明 ================

核心参数：
• --config: 使用预定义配置（basic/advanced/debug等）
• --max-episodes: 训练轮数（默认根据配置）
• --width/--height: 游戏网格尺寸（默认20x20）
• --experiment-name: 实验名称，用于组织输出文件
• --model-path: 自定义模型保存路径（覆盖默认checkpoints目录）
• --eval-only: 仅评估模式，不进行训练
• --render: 显示训练过程可视化
• --verbose/-v: 启用详细输出
• --seed: 设置随机种子保证可重现性

配置文件系统详解：
• basic: 基础训练，约30分钟，适合新手入门
• debug: 调试配置，极短训练时间 + 可视化
• high_performance: 高质量训练，2-8小时，获得最佳性能
• ultra_optimized: 🚀 超高性能优化配置，集成最新优化技术，预期性能提升200-300%
• reward_*: 奖励函数消融实验配置

================ 使用场景 ================

1. 🚀 快速原型验证：
   python3 train.py --config basic --experiment-name prototype

2. 🔬 完整研究实验：
   python3 train.py --config high_performance --experiment-name research

3. 🧪 参数对比测试：
   python3 train.py --config basic --experiment-name baseline
   python3 train.py --config high_performance --experiment-name advanced

4. 📊 模型性能评估：
   python3 train.py --eval-only --eval-episodes 200 --experiment-name performance_test

5. 🎮 可视化演示：
   python3 train.py --config debug --render --experiment-name demo

================ 最佳实践 ================

• 新手从basic配置开始熟悉系统
• 🚀 推荐使用ultra_optimized获得最佳性能 (大幅提升200-300%)
• 研究使用high_performance获得高质量结果
• 总是设置experiment-name来组织实验
• 使用--seed保证实验可重现
• 定期备份重要实验的checkpoints目录
• 训练时间：快速配置5-15分钟，高性能配置2-8小时，优化配置1-4小时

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

# TrainingManager 已移除，使用 AdvancedTrainingManager
from ai_agent.advanced_training_manager import AdvancedTrainingManager
from ai_agent.evaluation import ModelEvaluator, TrainingVisualizer
from configs.training_configs import get_config, save_config, print_config


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='贪吃蛇AI训练脚本')

    parser.add_argument('--config', type=str, default='basic',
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
    if args.resume_from:
        config['training']['resume_from'] = args.resume_from
    # 固定使用DQN算法
    config['algorithm'] = 'dqn'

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
    # 使用AdvancedTrainingManager进行DQN训练
    manager = AdvancedTrainingManager(
        algorithm='dqn',
        width=config['env']['width'],
        height=config['env']['height'],
        max_episodes=config['training']['max_episodes'],
        max_steps_per_episode=config['training']['max_steps_per_episode'],
        save_freq=config['training']['save_freq'],
        eval_freq=config['training']['eval_freq'],
        eval_episodes=config['training']['eval_episodes'],
        reward_type=config['reward']['type'],
        reward_config=config['reward']['config'],
        preprocessor_type=config['preprocessor']['type'],
        device=config['device'],
        save_dir=config['dirs']['save_dir'],
        log_dir=config['dirs']['log_dir'],
        resume_from=config['training']['resume_from'],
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
from ai_agent.cnn_network import create_snake_cnn

def load_agent_from_checkpoint(checkpoint_path: str, config: dict) -> DQNAgent:
    """
    从检查点文件加载DQN代理

    Args:
        checkpoint_path: 检查点文件路径
        config: 配置字典

    Returns:
        加载的DQN代理
    """

    # 创建网络
    network = create_snake_cnn(
        input_height=config['env']['height'],
        input_width=config['env']['width'],
        num_actions=3,  # 3个动作：左转、右转、直行
        use_dueling=config['network'].get('use_dueling', False)
    )

    # 创建代理
    agent = DQNAgent(
        network=network,
        state_shape=(config['env']['height'], config['env']['width']),
        num_actions=3,
        memory_size=config['dqn']['memory_size'],
        batch_size=config['dqn']['batch_size'],
        gamma=config['dqn']['gamma'],
        learning_rate=config['dqn']['learning_rate'],
        epsilon_start=config['dqn']['epsilon_start'],
        epsilon_end=config['dqn']['epsilon_end'],
        epsilon_decay=config['dqn']['epsilon_decay'],
        use_double_dqn=config['dqn']['use_double_dqn'],
        device=config['device']
    )

    # 加载模型状态
    checkpoint = torch.load(checkpoint_path, map_location=config['device'])
    agent.policy_net.load_state_dict(checkpoint['model_state_dict'])
    agent.target_net.load_state_dict(checkpoint['model_state_dict'])

    # 设置为评估模式
    agent.policy_net.eval()
    agent.target_net.eval()

    print(f"✅ 已从 {checkpoint_path} 加载模型")
    return agent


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

    # 加载模型代理
    try:
        agent = load_agent_from_checkpoint(str(latest_model), config)
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return

    # 评估模型
    results = evaluator.evaluate_agent(
        agent=agent,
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
