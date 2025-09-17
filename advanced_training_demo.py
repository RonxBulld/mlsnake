#!/usr/bin/env python3
"""
高级深度强化学习训练演示

展示所有新实现的功能：
- Rainbow DQN (带PER和Noisy Nets)
- PPO算法
- 基于游戏理论的奖励函数
- 多通道状态表示
- 自动超参数调优
- 算法对比框架
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'ai_agent'))

from advanced_training_manager import AdvancedTrainingManager, AlgorithmComparison
from hyperparameter_tuning import HyperparameterOptimization, RandomSearchTuner, SEARCH_SPACES
from game_theory_reward import GameTheoryRewardFunction
from multi_channel_state import MultiChannelStatePreprocessor


def demo_rainbow_dqn():
    """演示Rainbow DQN训练"""
    print("🌈 演示Rainbow DQN训练")
    print("=" * 50)

    manager = AdvancedTrainingManager(
        algorithm='rainbow_dqn',
        width=10,
        height=10,
        max_episodes=100,  # 演示用短训练
        reward_type='game_theory',
        use_prioritized_er=True,
        use_noisy_nets=True,
        multi_step_n=3,
        batch_size=32,
        learning_rate=1e-4
    )

    result = manager.train(render=False)
    print("✅ Rainbow DQN训练完成"    print(".2f"
    return result


def demo_ppo():
    """演示PPO训练"""
    print("\n🤖 演示PPO训练")
    print("=" * 50)

    manager = AdvancedTrainingManager(
        algorithm='ppo',
        width=10,
        height=10,
        max_episodes=50,  # PPO通常收敛更快
        reward_type='game_theory',
        batch_size=64,
        ppo_epochs=4,
        clip_epsilon=0.2,
        learning_rate=3e-4
    )

    result = manager.train(render=False)
    print("✅ PPO训练完成"    print(".2f"
    return result


def demo_game_theory_reward():
    """演示游戏理论奖励函数"""
    print("\n🎮 演示游戏理论奖励函数")
    print("=" * 50)

    reward_fn = GameTheoryRewardFunction()

    # 模拟一些游戏状态
    test_states = [
        {
            'game_over': False,
            'ate_food': True,
            'snake_head': (5, 5),
            'food': (8, 8),
            'snake_body': [(5, 4), (5, 3)],
            'width': 10,
            'height': 10,
            'steps': 50
        },
        {
            'game_over': True,
            'reason': 'hit_wall',
            'ate_food': False,
            'snake_head': (9, 5),
            'food': (2, 2),
            'snake_body': [(8, 5), (7, 5)],
            'width': 10,
            'height': 10,
            'steps': 200
        }
    ]

    print("奖励函数分析:")
    for i, state in enumerate(test_states):
        reward = reward_fn.calculate_reward(state)
        print(".2f"
    stats = reward_fn.get_game_theory_stats()
    print("
🎯 游戏理论统计:"    print(f"   纳什均衡探索率: {stats['nash_equilibrium_ratio']['exploration']}")
    print(f"   平均风险水平: {stats['risk_assessment']['avg_risk_level']:.3f}")


def demo_multi_channel_state():
    """演示多通道状态表示"""
    print("\n🎨 演示多通道状态表示")
    print("=" * 50)

    preprocessor = MultiChannelStatePreprocessor(
        width=10,
        height=10,
        use_distance_channel=True,
        use_danger_channel=True,
        use_attraction_channel=True,
        use_direction_channel=True,
        use_history_channel=True
    )

    # 创建测试状态
    test_state = {
        'grid': [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 蛇身
            [0, 0, 0, 0, 0, 2, 0, 0, 0, 0],  # 蛇头
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 3, 0, 0, 0],  # 食物
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        ]
    }

    state_tensor = preprocessor.preprocess_state(test_state)
    channel_info = preprocessor.get_channel_info()

    print(f"多通道状态形状: {state_tensor.shape}")
    print(f"总通道数: {channel_info['total_channels']}")
    print("通道组成:")
    for channel_name, count in channel_info['channels'].items():
        if count > 0:
            print(f"   {channel_name}: {count} 通道")


def demo_hyperparameter_tuning():
    """演示超参数自动调优"""
    print("\n⚙️ 演示超参数自动调优")
    print("=" * 50)

    # 创建评估函数
    def evaluate_dqn(params):
        manager = AdvancedTrainingManager(
            algorithm='dqn',
            width=10,
            height=10,
            max_episodes=50,  # 短训练用于调优
            eval_freq=25,
            **params
        )
        result = manager.train(render=False)
        return result['final_score']['mean'], {'training_time': result['training_time']}

    # 创建调优器
    tuner = RandomSearchTuner(
        search_space=SEARCH_SPACES['dqn'],
        max_trials=5,  # 演示用少量试验
        metric='mean_score',
        mode='max'
    )

    optimizer = HyperparameterOptimization(tuner, save_path='./hyperparameter_demo.json')

    print("开始超参数搜索...")
    best_params = optimizer.optimize(evaluate_dqn, max_trials=5)

    print("
🎯 最佳超参数:"    for param, value in best_params.items():
        print(f"   {param}: {value}")

    summary = optimizer.get_optimization_summary()
    print("
📊 调优总结:"    print(".3f"    print(".1f"    print(f"   总训练时间: {summary['total_training_time']:.1f}秒")


def demo_algorithm_comparison():
    """演示算法对比"""
    print("\n🏁 演示算法对比")
    print("=" * 50)

    algorithms = ['dqn', 'rainbow_dqn', 'ppo']
    configs = {
        'dqn': {
            'max_episodes': 100,
            'reward_type': 'advanced',
            'use_dueling': True
        },
        'rainbow_dqn': {
            'max_episodes': 100,
            'reward_type': 'game_theory',
            'use_prioritized_er': True,
            'use_noisy_nets': True
        },
        'ppo': {
            'max_episodes': 50,
            'reward_type': 'game_theory',
            'ppo_epochs': 4,
            'clip_epsilon': 0.2
        }
    }

    comparison = AlgorithmComparison(algorithms, configs, width=10, height=10)

    print("开始算法对比...")
    results = comparison.run_comparison(max_episodes=100, trials=2)  # 演示用短训练

    print("
📊 对比结果:"    rankings = results['rankings']
    for i, (alg, score) in enumerate(zip(rankings['by_mean_score'], rankings['scores'])):
        print(f"   {i+1}. {alg.upper()}: {score:.2f}")

    # 生成对比图表
    comparison.plot_comparison(save_path='./algorithm_comparison.png')
    print("\n📈 对比图表已保存为 algorithm_comparison.png")


def main():
    """主演示函数"""
    print("🚀 高级深度强化学习功能演示")
    print("包含所有新实现的功能模块")
    print("=" * 60)

    try:
        # 演示各个功能
        demo_game_theory_reward()
        demo_multi_channel_state()

        print("\n⚠️  以下演示需要训练时间较长，仅用于完整功能展示")

        # 询问用户是否运行完整演示
        response = input("\n是否运行完整训练演示？(y/N): ").lower().strip()
        if response == 'y':
            demo_rainbow_dqn()
            demo_ppo()
            demo_hyperparameter_tuning()
            demo_algorithm_comparison()
        else:
            print("跳过完整训练演示")

        print("\n🎉 演示完成！")
        print("\n📚 主要新功能总结:")
        print("   ✅ Rainbow DQN (PER + Noisy Nets)")
        print("   ✅ PPO算法实现")
        print("   ✅ 游戏理论奖励函数")
        print("   ✅ 多通道状态表示")
        print("   ✅ 自动超参数调优")
        print("   ✅ 算法对比框架")
        print("   ✅ 高级训练管理器")

    except Exception as e:
        print(f"❌ 演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
