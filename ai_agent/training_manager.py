"""
训练管理器 - 协调整个DRL训练过程

该模块整合了DQN代理、奖励函数、状态预处理器等组件，
提供完整的训练循环和监控功能。
"""

import torch
import numpy as np
import time
import os
import json
from typing import Dict, List, Optional, Any, Tuple
from collections import deque
import matplotlib.pyplot as plt

from snake_core import create_initial_state, snake_game_step, GameStateTuple
from .dqn_agent import DQNAgent
from .reward_function import create_reward_function
from .state_preprocessing import create_preprocessor
from .cnn_network import create_snake_cnn


class TrainingManager:
    """
    训练管理器

    负责协调整个训练过程，包括：
    - 训练循环管理
    - 性能监控和记录
    - 模型保存和加载
    - 训练统计信息
    """

    def __init__(
        self,
        width: int = 20,
        height: int = 20,
        max_episodes: int = 10000,
        max_steps_per_episode: int = 1000,
        update_target_freq: int = 100,
        save_freq: int = 500,
        eval_freq: int = 100,
        eval_episodes: int = 10,
        reward_type: str = 'advanced',
        reward_config: Optional[Dict[str, Any]] = None,
        preprocessor_type: str = 'basic',
        use_dueling: bool = False,
        device: str = 'auto',
        save_dir: str = './checkpoints',
        log_dir: str = './logs'
    ):
        """
        初始化训练管理器

        Args:
            width: 游戏区域宽度
            height: 游戏区域高度
            max_episodes: 最大训练轮数
            max_steps_per_episode: 每轮最大步数
            update_target_freq: 目标网络更新频率
            save_freq: 模型保存频率
            eval_freq: 评估频率
            eval_episodes: 评估时测试的轮数
            reward_type: 奖励函数类型
            reward_config: 奖励函数配置参数
            preprocessor_type: 状态预处理器类型
            use_dueling: 是否使用Dueling DQN
            device: 计算设备
            save_dir: 模型保存目录
            log_dir: 日志目录
        """
        self.width = width
        self.height = height
        self.max_episodes = max_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.update_target_freq = update_target_freq
        self.save_freq = save_freq
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes

        # 创建目录
        self.save_dir = save_dir
        self.log_dir = log_dir
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # 创建组件
        self.preprocessor = create_preprocessor(preprocessor_type, width, height)
        self.reward_function = create_reward_function(reward_type, reward_config)

        # 创建网络
        network = create_snake_cnn(width, height, num_actions=3, use_dueling=use_dueling)

        # 创建DQN代理
        self.agent = DQNAgent(
            network=network,
            state_shape=(height, width),
            num_actions=3,
            target_update_freq=update_target_freq,
            device=device
        )

        # 训练统计
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_scores = []
        self.eval_rewards = []
        self.eval_scores = []
        self.losses = []

        # 当前训练状态
        self.current_episode = 0
        self.best_score = 0
        self.start_time = time.time()

        print(f"训练管理器初始化完成:")
        print(f"- 游戏尺寸: {width}x{height}")
        print(f"- 网络架构: {'Dueling DQN' if use_dueling else '标准DQN'}")
        print(f"- 奖励函数: {reward_type}")
        print(f"- 预处理器: {preprocessor_type}")
        print(f"- 计算设备: {self.agent.device}")

    def train_episode(self) -> Dict[str, Any]:
        """
        训练单个episode

        Returns:
            包含训练统计的字典
        """
        # 初始化游戏状态
        game_state = create_initial_state(self.width, self.height)

        # 确保有有效的食物位置
        if game_state.food is None:
            from snake_core import generate_random_food
            food = generate_random_food(game_state, self.width, self.height)
            if food == (-1, -1):
                # 如果无法生成食物，使用默认位置
                food = (self.width - 1, self.height - 1)
            game_state = GameStateTuple(snake_body=[game_state.snake_body, game_state.snake_head], food=food
            )

        # 初始化episode变量
        episode_reward = 0
        episode_score = 0
        episode_steps = 0
        direction = 'right'  # 初始朝向

        # Episode统计
        ate_food_count = 0
        game_over_reason = None

        # 训练循环
        while episode_steps < self.max_steps_per_episode:
            # 确保食物位置有效
            if food is None:
                from snake_core import generate_random_food
                food = generate_random_food(grid_state)
                if food == (-1, -1):
                    food = (self.width - 1, self.height - 1)

            # 预处理状态
            state_dict = {
                'snake_body': snake_body,
                'snake_head': snake_head,
                'food': food,
                'direction': direction,
                'width': self.width,
                'height': self.height
            }
            state_tensor = self.preprocessor.preprocess(state_dict)

            # 选择动作
            action_idx = self.agent.select_action(state_tensor.numpy(), training=True)
            action = self.agent.get_action_name(action_idx)

            # 执行动作
            new_state, game_over, reason = snake_game_step(
                state=game_state,
                width=self.width,
                height=self.height,
                direction=direction,
                action=action,
                steps=episode_steps,
                score=episode_score,
                max_starvation_steps=100
            )

            # 检查是否吃到食物
            ate_food = len(new_state.snake_body) > len(game_state.snake_body)

            # 如果吃到食物，立即生成新食物
            if ate_food:
                from snake_core import generate_random_food
                new_food = generate_random_food(new_state, self.width, self.height)
                if new_food == (-1, -1):
                    # 如果无法生成食物，使用默认位置
                    new_food = (self.width - 1, self.height - 1)
                new_state = GameStateTuple(snake_body=[new_state.snake_body, new_state.snake_head], food=new_food
                )
                ate_food_count += 1
                episode_score += 1

            # 确保食物位置不为None
            if new_state.food is None:
                from snake_core import generate_random_food
                new_food = generate_random_food(new_state, self.width, self.height)
                if new_food == (-1, -1):
                    new_food = (self.width - 1, self.height - 1)
                new_state = GameStateTuple(snake_body=[new_state.snake_body, new_state.snake_head], food=new_food
                )

            # 计算奖励
            reward_info = {
                'game_over': game_over,
                'reason': reason,
                'ate_food': ate_food,
                'snake_head': new_state.snake_head,
                'snake_body': new_state.snake_body,
                'food': new_state.food,
                'width': self.width,
                'height': self.height,
                'steps': episode_steps
            }
            reward = self.reward_function.calculate_reward(reward_info)

            # 更新episode统计
            episode_reward += reward
            episode_steps += 1

            # 存储经验
            next_state_dict = {
                'snake_body': new_state.snake_body,
                'snake_head': new_state.snake_head,
                'food': new_state.food,
                'direction': direction,  # 注意：这里需要根据动作计算新朝向
                'width': self.width,
                'height': self.height
            }
            next_state_tensor = self.preprocessor.preprocess(next_state_dict)

            self.agent.store_experience(
                state_tensor.numpy(),
                action_idx,
                reward,
                next_state_tensor.numpy(),
                game_over
            )

            # 训练一步
            loss = self.agent.train_step()
            if loss is not None:
                self.losses.append(loss)

            # 更新状态
            game_state = new_state

            # 如果游戏结束，跳出循环
            if game_over:
                game_over_reason = reason
                break

        # 更新训练统计
        self.episode_rewards.append(episode_reward)
        self.episode_lengths.append(episode_steps)
        self.episode_scores.append(episode_score)
        self.current_episode += 1

        # 返回episode统计
        return {
            'episode': self.current_episode,
            'reward': episode_reward,
            'score': episode_score,
            'steps': episode_steps,
            'ate_food_count': ate_food_count,
            'game_over_reason': game_over_reason,
            'epsilon': self.agent.epsilon
        }

    def evaluate(self, num_episodes: int = None) -> Dict[str, float]:
        """
        评估当前模型性能

        Args:
            num_episodes: 评估的episode数量，默认使用配置的值

        Returns:
            评估结果字典
        """
        if num_episodes is None:
            num_episodes = self.eval_episodes

        eval_rewards = []
        eval_scores = []
        eval_lengths = []

        # 临时设置agent为评估模式（不探索）
        original_epsilon = self.agent.epsilon
        self.agent.epsilon = 0.0  # 纯利用模式

        for _ in range(num_episodes):
            # 初始化游戏状态
            grid_state = create_initial_state(self.width, self.height)
            snake_body, snake_head, food = grid_to_state(grid_state)

            episode_reward = 0
            episode_score = 0
            episode_steps = 0
            direction = 'right'

            while episode_steps < self.max_steps_per_episode:
                # 预处理状态
                state_dict = {
                    'snake_body': snake_body,
                    'snake_head': snake_head,
                    'food': food,
                    'direction': direction,
                    'width': self.width,
                    'height': self.height
                }
                state_tensor = self.preprocessor.preprocess(state_dict)

                # 选择最佳动作
                action_idx = self.agent.select_action(state_tensor.numpy(), training=False)
                action = self.agent.get_action_name(action_idx)

                # 执行动作
                new_grid, game_over, reason = snake_game_step(
                    grid=grid_state,
                    direction=direction,
                    action=action,
                    steps=episode_steps,
                    score=episode_score,
                    max_starvation_steps=100
                )

                # 解析新状态
                new_snake_body, new_snake_head, new_food = grid_to_state(new_grid)

                # 检查是否吃到食物
                ate_food = len(new_snake_body) > len(snake_body)

                # 如果吃到食物，生成新食物
                if ate_food:
                    from snake_core import generate_random_food
                    new_food = generate_random_food(new_grid)
                    if new_food == (-1, -1):
                        new_food = (self.width - 1, self.height - 1)
                    episode_score += 1

                # 确保食物位置不为None
                if new_food is None:
                    from snake_core import generate_random_food
                    new_food = generate_random_food(new_grid)
                    if new_food == (-1, -1):
                        new_food = (self.width - 1, self.height - 1)

                # 计算奖励
                reward_info = {
                    'game_over': game_over,
                    'reason': reason,
                    'ate_food': ate_food,
                    'snake_head': new_snake_head,
                    'snake_body': new_snake_body,
                    'food': new_food,
                    'width': self.width,
                    'height': self.height,
                    'steps': episode_steps
                }
                reward = self.reward_function.calculate_reward(reward_info)

                episode_reward += reward
                episode_steps += 1

                # 更新状态
                grid_state = new_grid
                snake_body = new_snake_body
                snake_head = new_snake_head
                food = new_food

                if game_over:
                    break

            eval_rewards.append(episode_reward)
            eval_scores.append(episode_score)
            eval_lengths.append(episode_steps)

        # 恢复原始epsilon
        self.agent.epsilon = original_epsilon

        # 计算统计信息
        results = {
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'mean_score': np.mean(eval_scores),
            'std_score': np.std(eval_scores),
            'mean_length': np.mean(eval_lengths),
            'std_length': np.std(eval_lengths),
            'max_score': np.max(eval_scores),
            'min_score': np.min(eval_scores)
        }

        # 保存评估结果
        self.eval_rewards.append(results['mean_reward'])
        self.eval_scores.append(results['mean_score'])

        return results

    def train(self, resume_from: Optional[str] = None) -> Dict[str, Any]:
        """
        执行完整训练过程

        Args:
            resume_from: 从指定检查点恢复训练

        Returns:
            训练结果统计
        """
        if resume_from:
            self.load_checkpoint(resume_from)
            print(f"从检查点恢复训练: {resume_from}")

        print("开始训练...")
        self.start_time = time.time()

        try:
            for episode in range(self.current_episode, self.max_episodes):
                # 训练一个episode
                episode_stats = self.train_episode()

                # 打印进度（更频繁）
                progress_freq = min(25, max(1, self.eval_freq // 4))
                if (episode + 1) % progress_freq == 0:
                    elapsed_time = time.time() - self.start_time
                    window_size = min(50, len(self.episode_rewards))
                    recent_rewards = self.episode_rewards[-window_size:] if self.episode_rewards else [0]
                    recent_scores = self.episode_scores[-window_size:] if self.episode_scores else [0]

                    # 构建原因信息部分
                    reason_info = ""
                    if episode_stats.get('game_over_reason'):
                        reason_desc = {
                            'hit_wall': '撞墙',
                            'hit_self': '撞到自己',
                            'starvation': '长时间未进食'
                        }.get(episode_stats['game_over_reason'], episode_stats['game_over_reason'])
                        reason_info = f" | 结束原因: {reason_desc}"

                    print(f"📊 Episode {episode+1:5d} | "
                          f"当前分数: {self.episode_scores[-1] if self.episode_scores else 0:3.0f} | "
                          f"步数: {episode_stats['steps']:4d} | "
                          f"平均奖励: {np.mean(recent_rewards):+7.2f} | "
                          f"平均分数: {np.mean(recent_scores):5.2f} | "
                          f"ε: {self.agent.epsilon:.3f} | "
                          f"用时: {elapsed_time/60:.1f}min{reason_info}")

                # 定期评估
                if (episode + 1) % self.eval_freq == 0:
                    eval_results = self.evaluate()
                    print(f"评估结果 - Reward: {eval_results['mean_reward']:+.2f} | "
                          f"Score: {eval_results['mean_score']:.2f} | "
                          f"Max Score: {eval_results['max_score']}")

                    # 保存最佳模型
                    if eval_results['max_score'] > self.best_score:
                        self.best_score = eval_results['max_score']
                        self.save_checkpoint(f"best_model_score_{int(self.best_score)}.pth")
                        print(f"💾 保存最佳模型 (分数: {self.best_score})")

                # 定期保存检查点
                if (episode + 1) % self.save_freq == 0:
                    self.save_checkpoint(f"checkpoint_episode_{episode+1}.pth")

        except KeyboardInterrupt:
            print("\n训练被用户中断")
        except Exception as e:
            print(f"\n训练过程中发生错误: {e}")
            raise

        # 保存最终模型
        self.save_checkpoint("final_model.pth")

        # 保存训练统计
        self.save_training_stats()

        # 计算最终统计
        total_time = time.time() - self.start_time
        final_stats = {
            'total_episodes': len(self.episode_rewards),
            'total_time': total_time,
            'best_score': self.best_score,
            'final_mean_reward': np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0,
            'final_mean_score': np.mean(self.episode_scores[-100:]) if self.episode_scores else 0,
            'convergence_episode': self._find_convergence_episode()
        }

        print("\n训练完成!")
        print(f"总轮数: {final_stats['total_episodes']}")
        print(f"总时间: {total_time/60:.1f}分钟")
        print(f"最佳分数: {final_stats['best_score']}")
        print(f"最终平均分数: {final_stats['final_mean_score']:.2f}")

        return final_stats

    def _find_convergence_episode(self) -> Optional[int]:
        """找到模型收敛的episode（简单的启发式方法）"""
        if len(self.episode_scores) < 100:
            return None

        # 计算滑动平均
        window_size = 50
        if len(self.episode_scores) >= window_size:
            moving_avg = []
            for i in range(window_size, len(self.episode_scores)):
                avg = np.mean(self.episode_scores[i-window_size:i])
                moving_avg.append(avg)

            # 找到第一个稳定的高分episode
            threshold = np.percentile(moving_avg, 75)  # 上四分位数
            for i, avg in enumerate(moving_avg):
                if avg >= threshold * 0.8:  # 80%的阈值
                    return i + window_size

        return None

    def save_checkpoint(self, filename: str):
        """保存检查点"""
        filepath = os.path.join(self.save_dir, filename)
        self.agent.save_model(filepath)

        # 转换numpy类型为Python原生类型
        def convert_to_serializable(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, dict):
                return {key: convert_to_serializable(value) for key, value in obj.items()}
            else:
                return obj

        # 保存训练状态
        training_state = {
            'current_episode': convert_to_serializable(self.current_episode),
            'best_score': convert_to_serializable(self.best_score),
            'episode_rewards': convert_to_serializable(self.episode_rewards),
            'episode_scores': convert_to_serializable(self.episode_scores),
            'episode_lengths': convert_to_serializable(self.episode_lengths),
            'eval_rewards': convert_to_serializable(self.eval_rewards),
            'eval_scores': convert_to_serializable(self.eval_scores),
            'losses': convert_to_serializable(self.losses[-1000:] if len(self.losses) > 1000 else self.losses),
        }

        state_filepath = os.path.join(self.save_dir, filename.replace('.pth', '_state.json'))
        with open(state_filepath, 'w') as f:
            json.dump(training_state, f, indent=2)

    def load_checkpoint(self, filepath: str):
        """加载检查点"""
        # 加载模型
        self.agent.load_model(filepath)

        # 加载训练状态
        state_filepath = filepath.replace('.pth', '_state.json')
        if os.path.exists(state_filepath):
            with open(state_filepath, 'r') as f:
                training_state = json.load(f)

            self.current_episode = training_state.get('current_episode', 0)
            self.best_score = training_state.get('best_score', 0)
            self.episode_rewards = training_state.get('episode_rewards', [])
            self.episode_scores = training_state.get('episode_scores', [])
            self.episode_lengths = training_state.get('episode_lengths', [])
            self.eval_rewards = training_state.get('eval_rewards', [])
            self.eval_scores = training_state.get('eval_scores', [])
            self.losses = training_state.get('losses', [])

            print(f"加载训练状态: episode {self.current_episode}")

    def save_training_stats(self):
        """保存训练统计图表"""
        try:
            # 创建训练曲线图
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))

            # 奖励曲线
            axes[0, 0].plot(self.episode_rewards, alpha=0.7)
            axes[0, 0].set_title('Episode Rewards')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Reward')
            axes[0, 0].grid(True)

            # 分数曲线
            axes[0, 1].plot(self.episode_scores, alpha=0.7, color='orange')
            axes[0, 1].set_title('Episode Scores')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Score')
            axes[0, 1].grid(True)

            # 训练损失
            if self.losses:
                axes[1, 0].plot(self.losses, alpha=0.7, color='red')
                axes[1, 0].set_title('Training Loss')
                axes[1, 0].set_xlabel('Training Step')
                axes[1, 0].set_ylabel('Loss')
                axes[1, 0].grid(True)

            # 评估分数
            if self.eval_scores:
                eval_episodes = range(self.eval_freq, len(self.episode_scores) + 1, self.eval_freq)
                axes[1, 1].plot(eval_episodes[:len(self.eval_scores)], self.eval_scores,
                              marker='o', color='green')
                axes[1, 1].set_title('Evaluation Scores')
                axes[1, 1].set_xlabel('Episode')
                axes[1, 1].set_ylabel('Mean Score')
                axes[1, 1].grid(True)

            plt.tight_layout()
            plt.savefig(os.path.join(self.log_dir, 'training_curves.png'), dpi=150, bbox_inches='tight')
            plt.close()

            print(f"训练统计图表已保存到: {self.log_dir}/training_curves.png")

        except Exception as e:
            print(f"保存训练统计图表失败: {e}")

    def get_training_summary(self) -> Dict[str, Any]:
        """获取训练摘要"""
        if not self.episode_scores:
            return {}

        return {
            'total_episodes': len(self.episode_scores),
            'best_score': max(self.episode_scores),
            'mean_score': np.mean(self.episode_scores),
            'median_score': np.median(self.episode_scores),
            'score_std': np.std(self.episode_scores),
            'max_episode_reward': max(self.episode_rewards) if self.episode_rewards else 0,
            'mean_episode_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0,
            'final_mean_score_100': np.mean(self.episode_scores[-100:]) if len(self.episode_scores) >= 100 else np.mean(self.episode_scores),
            'training_time_hours': (time.time() - self.start_time) / 3600,
            'memory_size': len(self.agent.memory),
            'final_epsilon': self.agent.epsilon
        }


# 便捷函数
def create_training_manager(**kwargs) -> TrainingManager:
    """
    创建训练管理器的工厂函数

    Args:
        **kwargs: 传递给TrainingManager的参数

    Returns:
        TrainingManager实例
    """
    return TrainingManager(**kwargs)


# 测试代码
if __name__ == "__main__":
    # 创建训练管理器
    manager = TrainingManager(
        width=10,
        height=10,
        max_episodes=100,  # 短训练用于测试
        max_steps_per_episode=50,
        eval_freq=25,
        reward_type='basic',
        preprocessor_type='basic',
        save_dir='./test_checkpoints',
        log_dir='./test_logs'
    )

    print("开始测试训练...")
    try:
        # 训练少量episodes
        results = manager.train()

        print("\n测试训练完成!")
        summary = manager.get_training_summary()
        print(f"训练摘要: {summary}")

    except KeyboardInterrupt:
        print("\n测试被中断")

    print("✅ 训练管理器测试完成!")
