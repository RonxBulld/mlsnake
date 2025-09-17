"""
调试和监控工具

提供训练过程的实时监控、性能分析和调试功能
"""

import time
import torch
import numpy as np
from collections import deque
import threading
from typing import Dict, List, Any, Optional, Callable
import matplotlib.pyplot as plt
from pathlib import Path
import json
import logging

# 可选依赖
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    print("⚠️  psutil未安装，系统监控功能将受限")


class TrainingMonitor:
    """
    训练监控器

    实时监控训练过程的各项指标
    """

    def __init__(self, log_dir: str = './logs', update_interval: float = 1.0):
        """
        初始化监控器

        Args:
            log_dir: 日志目录
            update_interval: 更新间隔（秒）
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)

        self.update_interval = update_interval
        self.is_monitoring = False
        self.monitor_thread = None

        # 监控数据
        self.system_stats = {
            'cpu_percent': [],
            'memory_percent': [],
            'gpu_memory': [] if torch.cuda.is_available() else None,
            'timestamps': []
        }

        self.training_stats = {
            'episode': 0,
            'reward': 0.0,
            'score': 0,
            'epsilon': 1.0,
            'loss': 0.0,
            'learning_rate': 0.0,
            'steps_per_second': 0.0
        }

        # 历史数据
        self.reward_history = deque(maxlen=1000)
        self.score_history = deque(maxlen=1000)
        self.loss_history = deque(maxlen=1000)

        # 性能计数器
        self.step_counter = 0
        self.episode_counter = 0
        self.start_time = time.time()

        # 回调函数
        self.on_update_callbacks: List[Callable] = []

    def start_monitoring(self):
        """开始监控"""
        if self.is_monitoring:
            return

        self.is_monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        print("🔍 训练监控器已启动")

    def stop_monitoring(self):
        """停止监控"""
        self.is_monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)
        print("🔍 训练监控器已停止")

    def update_training_stats(self, **stats):
        """
        更新训练统计信息

        Args:
            **stats: 训练统计数据
        """
        for key, value in stats.items():
            if key in self.training_stats:
                self.training_stats[key] = value

                # 记录历史数据
                if key == 'reward':
                    self.reward_history.append(value)
                elif key == 'score':
                    self.score_history.append(value)
                elif key == 'loss' and value is not None:
                    self.loss_history.append(value)

        # 更新步数统计
        current_time = time.time()
        elapsed = current_time - self.start_time
        if elapsed > 0:
            self.training_stats['steps_per_second'] = self.step_counter / elapsed

    def add_step(self):
        """增加步数计数"""
        self.step_counter += 1

    def add_episode(self):
        """增加轮数计数"""
        self.episode_counter += 1

    def add_update_callback(self, callback: Callable):
        """
        添加更新回调函数

        Args:
            callback: 回调函数，接收监控数据字典
        """
        self.on_update_callbacks.append(callback)

    def get_current_stats(self) -> Dict[str, Any]:
        """获取当前统计信息"""
        return {
            'system': self.system_stats,
            'training': self.training_stats,
            'history': {
                'rewards': list(self.reward_history),
                'scores': list(self.score_history),
                'losses': list(self.loss_history)
            }
        }

    def _monitor_loop(self):
        """监控循环"""
        while self.is_monitoring:
            try:
                # 收集系统信息
                timestamp = time.time()

                if HAS_PSUTIL:
                    cpu_percent = psutil.cpu_percent(interval=None)
                    memory = psutil.virtual_memory()
                    memory_percent = memory.percent

                    self.system_stats['cpu_percent'].append(cpu_percent)
                    self.system_stats['memory_percent'].append(memory_percent)
                    self.system_stats['timestamps'].append(timestamp)
                else:
                    # 如果没有psutil，使用占位值
                    self.system_stats['cpu_percent'].append(0.0)
                    self.system_stats['memory_percent'].append(0.0)
                    self.system_stats['timestamps'].append(timestamp)

                # GPU信息
                if torch.cuda.is_available():
                    gpu_memory = torch.cuda.memory_allocated() / 1024**3  # GB
                    if self.system_stats['gpu_memory'] is None:
                        self.system_stats['gpu_memory'] = []
                    self.system_stats['gpu_memory'].append(gpu_memory)

                # 限制历史数据长度
                max_history = 1000
                for key in self.system_stats:
                    if isinstance(self.system_stats[key], list):
                        if len(self.system_stats[key]) > max_history:
                            self.system_stats[key] = self.system_stats[key][-max_history:]

                # 调用回调函数
                current_stats = self.get_current_stats()
                for callback in self.on_update_callbacks:
                    try:
                        callback(current_stats)
                    except Exception as e:
                        print(f"回调函数执行错误: {e}")

                time.sleep(self.update_interval)

            except Exception as e:
                print(f"监控循环错误: {e}")
                time.sleep(1.0)

    def save_stats(self, filepath: Optional[str] = None):
        """保存统计信息"""
        if filepath is None:
            filepath = self.log_dir / 'training_monitor.json'

        stats = self.get_current_stats()
        stats['metadata'] = {
            'total_runtime': time.time() - self.start_time,
            'total_steps': self.step_counter,
            'total_episodes': self.episode_counter
        }

        with open(filepath, 'w') as f:
            json.dump(stats, f, indent=2, default=str)

        print(f"📊 监控统计已保存到: {filepath}")

    def plot_realtime_stats(self, save_path: Optional[str] = None):
        """绘制实时统计图表"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))

            # CPU和内存使用率
            if self.system_stats['timestamps']:
                times = np.array(self.system_stats['timestamps'])
                times = times - times[0]  # 相对时间

                axes[0, 0].plot(times, self.system_stats['cpu_percent'], 'b-', label='CPU %')
                axes[0, 0].set_title('CPU使用率')
                axes[0, 0].set_xlabel('时间 (秒)')
                axes[0, 0].set_ylabel('使用率 (%)')
                axes[0, 0].grid(True, alpha=0.3)
                axes[0, 0].legend()

                axes[0, 1].plot(times, self.system_stats['memory_percent'], 'r-', label='Memory %')
                axes[0, 1].set_title('内存使用率')
                axes[0, 1].set_xlabel('时间 (秒)')
                axes[0, 1].set_ylabel('使用率 (%)')
                axes[0, 1].grid(True, alpha=0.3)
                axes[0, 1].legend()

            # 训练指标
            if self.reward_history:
                episode_nums = range(len(self.reward_history))
                axes[1, 0].plot(episode_nums, list(self.reward_history), 'g-', alpha=0.7)
                axes[1, 0].set_title('Episode Rewards')
                axes[1, 0].set_xlabel('Episode')
                axes[1, 0].set_ylabel('Reward')
                axes[1, 0].grid(True, alpha=0.3)

            if self.score_history:
                episode_nums = range(len(self.score_history))
                axes[1, 1].plot(episode_nums, list(self.score_history), 'orange', alpha=0.7)
                axes[1, 1].set_title('Episode Scores')
                axes[1, 1].set_xlabel('Episode')
                axes[1, 1].set_ylabel('Score')
                axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
            else:
                plt.show()

        except Exception as e:
            print(f"绘制统计图表失败: {e}")


class PerformanceProfiler:
    """
    性能分析器

    分析训练过程中的性能瓶颈
    """

    def __init__(self):
        self.profiling_data = {
            'step_times': [],
            'forward_times': [],
            'backward_times': [],
            'memory_usage': [],
            'timestamps': []
        }

        self.is_profiling = False

    def start_profiling(self):
        """开始性能分析"""
        self.is_profiling = True
        print("⚡ 性能分析器已启动")

    def stop_profiling(self):
        """停止性能分析"""
        self.is_profiling = False
        print("⚡ 性能分析器已停止")

    def profile_step(self, step_function: Callable) -> Any:
        """
        分析单个步骤的性能

        Args:
            step_function: 要分析的函数

        Returns:
            函数返回值
        """
        if not self.is_profiling:
            return step_function()

        start_time = time.time()
        result = step_function()
        end_time = time.time()

        step_time = end_time - start_time
        self.profiling_data['step_times'].append(step_time)
        self.profiling_data['timestamps'].append(time.time())

        # 内存使用情况
        if torch.cuda.is_available():
            memory_used = torch.cuda.memory_allocated() / 1024**3  # GB
            self.profiling_data['memory_usage'].append(memory_used)

        return result

    def profile_forward(self, forward_function: Callable) -> Any:
        """分析前向传播性能"""
        if not self.is_profiling:
            return forward_function()

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start_time = time.time()

        result = forward_function()

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.time()

        forward_time = end_time - start_time
        self.profiling_data['forward_times'].append(forward_time)

        return result

    def profile_backward(self, backward_function: Callable) -> Any:
        """分析反向传播性能"""
        if not self.is_profiling:
            return backward_function()

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start_time = time.time()

        result = backward_function()

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.time()

        backward_time = end_time - start_time
        self.profiling_data['backward_times'].append(backward_time)

        return result

    def get_profiling_report(self) -> Dict[str, Any]:
        """获取性能分析报告"""
        if not self.profiling_data['step_times']:
            return {}

        report = {
            'total_steps': len(self.profiling_data['step_times']),
            'avg_step_time': np.mean(self.profiling_data['step_times']),
            'max_step_time': np.max(self.profiling_data['step_times']),
            'min_step_time': np.min(self.profiling_data['step_times']),
            'steps_per_second': 1.0 / np.mean(self.profiling_data['step_times']) if self.profiling_data['step_times'] else 0,
        }

        if self.profiling_data['forward_times']:
            report.update({
                'avg_forward_time': np.mean(self.profiling_data['forward_times']),
                'avg_backward_time': np.mean(self.profiling_data['backward_times']) if self.profiling_data['backward_times'] else 0,
                'forward_percent': np.mean(self.profiling_data['forward_times']) / np.mean(self.profiling_data['step_times']) * 100
            })

        if self.profiling_data['memory_usage']:
            report.update({
                'avg_memory_usage': np.mean(self.profiling_data['memory_usage']),
                'max_memory_usage': np.max(self.profiling_data['memory_usage'])
            })

        return report

    def save_profiling_report(self, filepath: str):
        """保存性能分析报告"""
        report = self.get_profiling_report()

        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        print(f"⚡ 性能分析报告已保存到: {filepath}")


class DebugVisualizer:
    """
    调试可视化器

    提供各种调试信息的可视化
    """

    def __init__(self, log_dir: str = './debug_logs'):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)

    def visualize_q_values(self, agent, state, save_path: Optional[str] = None):
        """
        可视化Q值

        Args:
            agent: DQN代理
            state: 游戏状态
            save_path: 保存路径
        """
        try:
            from ai_agent.state_preprocessing import create_preprocessor

            # 获取预处理器
            preprocessor = create_preprocessor('basic', 20, 20)  # 假设20x20
            state_tensor = preprocessor.preprocess(state)

            # 获取Q值
            with torch.no_grad():
                q_values = agent.policy_net(state_tensor.to(agent.device))

            q_values = q_values.cpu().numpy().squeeze()

            # 创建图表
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

            # Q值条形图
            actions = ['左转', '右转', '直行']
            colors = ['red', 'green', 'blue']
            bars = ax1.bar(actions, q_values, color=colors, alpha=0.7)
            ax1.set_title('Q值分布')
            ax1.set_ylabel('Q值')
            ax1.grid(True, alpha=0.3)

            # 添加数值标签
            for bar, value in zip(bars, q_values):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                        '.3f', ha='center', va='bottom')

            # 选择概率（softmax）
            probs = torch.softmax(torch.tensor(q_values), dim=0).numpy()
            ax2.bar(actions, probs, color=colors, alpha=0.7)
            ax2.set_title('动作选择概率')
            ax2.set_ylabel('概率')
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
            else:
                plt.show()

        except Exception as e:
            print(f"可视化Q值失败: {e}")

    def visualize_attention_map(self, agent, state, save_path: Optional[str] = None):
        """
        可视化注意力图（基于梯度）

        Args:
            agent: DQN代理
            state: 游戏状态
            save_path: 保存路径
        """
        try:
            from ai_agent.state_preprocessing import create_preprocessor

            # 获取预处理器
            preprocessor = create_preprocessor('basic', 20, 20)
            state_tensor = preprocessor.preprocess(state)
            state_tensor = state_tensor.to(agent.device)
            state_tensor.requires_grad_(True)

            # 前向传播
            q_values = agent.policy_net(state_tensor)
            max_q = q_values.max()

            # 反向传播获取梯度
            agent.policy_net.zero_grad()
            max_q.backward()

            # 获取输入梯度
            gradients = state_tensor.grad.cpu().numpy().squeeze()

            # 创建注意力图
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

            # 原始状态
            ax1.imshow(state_tensor.cpu().numpy().squeeze(), cmap='viridis')
            ax1.set_title('游戏状态')
            ax1.axis('off')

            # 注意力图
            attention = np.abs(gradients)
            if attention.ndim > 1:
                attention = attention.mean(axis=0)  # 如果是多通道，取平均

            im = ax2.imshow(attention, cmap='hot')
            ax2.set_title('注意力图')
            ax2.axis('off')

            plt.colorbar(im, ax=ax2, shrink=0.8)

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
            else:
                plt.show()

        except Exception as e:
            print(f"可视化注意力图失败: {e}")

    def plot_network_activations(self, agent, state, layer_name: str = 'conv1',
                                save_path: Optional[str] = None):
        """
        可视化网络激活

        Args:
            agent: DQN代理
            state: 游戏状态
            layer_name: 要可视化的层名
            save_path: 保存路径
        """
        try:
            from ai_agent.state_preprocessing import create_preprocessor

            # 注册钩子获取激活
            activations = {}

            def hook_fn(module, input, output):
                activations[layer_name] = output.detach().cpu()

            # 注册钩子
            layer = getattr(agent.policy_net, layer_name)
            hook = layer.register_forward_hook(hook_fn)

            # 前向传播
            preprocessor = create_preprocessor('basic', 20, 20)
            state_tensor = preprocessor.preprocess(state)
            agent.policy_net(state_tensor.to(agent.device))

            # 移除钩子
            hook.remove()

            if layer_name not in activations:
                print(f"未找到层 {layer_name} 的激活")
                return

            activation = activations[layer_name].squeeze(0)  # 移除批次维度

            # 可视化前16个通道
            num_channels = min(16, activation.shape[0])
            fig, axes = plt.subplots(4, 4, figsize=(12, 12))

            for i in range(num_channels):
                row, col = i // 4, i % 4
                if row < 4 and col < 4:
                    im = axes[row, col].imshow(activation[i], cmap='viridis')
                    axes[row, col].set_title(f'Channel {i}')
                    axes[row, col].axis('off')

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
            else:
                plt.show()

        except Exception as e:
            print(f"可视化网络激活失败: {e}")


# 便捷调试函数
def debug_agent_action(agent, state, preprocessor_type: str = 'basic'):
    """
    调试代理动作选择

    Args:
        agent: DQN代理
        state: 游戏状态
        preprocessor_type: 预处理器类型
    """
    from ai_agent.state_preprocessing import create_preprocessor

    print("🔍 调试代理动作选择:")

    # 预处理状态
    preprocessor = create_preprocessor(preprocessor_type, 20, 20)
    state_tensor = preprocessor.preprocess(state)

    print(f"状态形状: {state_tensor.shape}")

    # 获取Q值
    with torch.no_grad():
        q_values = agent.policy_net(state_tensor.to(agent.device))

    q_values = q_values.cpu().numpy().squeeze()
    actions = ['左转', '右转', '直行']

    print("Q值:")
    for i, (action, q) in enumerate(zip(actions, q_values)):
        print(".3f")

    # 选择动作
    chosen_action = np.argmax(q_values)
    print(f"选择动作: {actions[chosen_action]} (索引: {chosen_action})")
    print(".3f")


def create_debug_report(agent, env, num_episodes: int = 5) -> Dict[str, Any]:
    """
    创建调试报告

    Args:
        agent: DQN代理
        env: 游戏环境
        num_episodes: 测试轮数

    Returns:
        调试报告
    """
    print("🔧 生成调试报告...")

    report = {
        'agent_info': {
            'device': getattr(agent, 'device', 'unknown'),
            'epsilon': getattr(agent, 'epsilon', 'unknown'),
            'memory_size': getattr(agent, 'memory', None),
            'memory_len': len(getattr(agent, 'memory', [])),
            'network_params': getattr(agent, 'policy_net', None),
            'network_params_count': sum(p.numel() for p in getattr(agent, 'policy_net', torch.nn.Module()).parameters()) if hasattr(agent, 'policy_net') else 0
        },
        'env_info': {
            'width': env.width,
            'height': env.height,
            'action_space': env.action_space.n,
            'observation_space_shape': env.observation_space.shape
        },
        'test_episodes': []
    }

    # 测试几轮游戏
    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_data = {
            'episode': episode,
            'steps': 0,
            'total_reward': 0.0,
            'score': 0,
            'actions': [],
            'game_over_reason': None
        }

        terminated = truncated = False
        while not (terminated or truncated):
            # 选择动作
            action = agent.select_action(obs, training=False)
            episode_data['actions'].append(action)

            # 执行动作
            next_obs, reward, terminated, truncated, info = env.step(action)

            episode_data['steps'] += 1
            episode_data['total_reward'] += reward

            if info.get('ate_food'):
                episode_data['score'] += 1

            obs = next_obs

            if episode_data['steps'] > 100:  # 防止无限循环
                break

        episode_data['game_over_reason'] = info.get('game_over_reason', 'max_steps')
        report['test_episodes'].append(episode_data)

        print(f"测试轮 {episode + 1}: 步数={episode_data['steps']}, "
              f"分数={episode_data['score']}, 奖励={episode_data['total_reward']:+.3f}")

    # 计算汇总统计
    scores = [ep['score'] for ep in report['test_episodes']]
    rewards = [ep['total_reward'] for ep in report['test_episodes']]
    steps = [ep['steps'] for ep in report['test_episodes']]

    report['summary'] = {
        'avg_score': np.mean(scores),
        'max_score': np.max(scores),
        'avg_reward': np.mean(rewards),
        'avg_steps': np.mean(steps),
        'total_test_episodes': len(report['test_episodes'])
    }

    return report


# 测试代码
if __name__ == "__main__":
    print("🔧 测试调试工具...")

    # 创建监控器
    monitor = TrainingMonitor()

    def print_stats(stats):
        training = stats['training']
        print(f"Episode: {training['episode']}, "
              f"Reward: {training['reward']:+.2f}, "
              f"Epsilon: {training['epsilon']:.3f}")

    monitor.add_update_callback(print_stats)
    monitor.start_monitoring()

    # 模拟训练更新
    for i in range(5):
        monitor.update_training_stats(
            episode=i,
            reward=np.random.randn() * 2,
            score=np.random.randint(0, 5),
            epsilon=1.0 - i * 0.1
        )
        monitor.add_episode()
        time.sleep(0.5)

    monitor.stop_monitoring()

    # 保存统计
    monitor.save_stats('./test_monitor_stats.json')

    print("✅ 调试工具测试通过!")
