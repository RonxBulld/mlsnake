"""
高级训练管理器 - 专注于DQN算法

该模块专注于DQN算法的训练：
- DQN (基础深度Q学习)
- 基础奖励函数
- 标准状态预处理
- 训练管理和评估
"""

import torch
import numpy as np
import sys
import time
import os
import json
import curses
import sys
from typing import Dict, List, Optional, Any, Tuple, Callable
from collections import deque
import matplotlib.pyplot as plt
import pandas as pd
from enum import Enum

# 不再直接使用snake_core，通过SnakeEnv接口调用
from .dqn_agent import DQNAgent
from .reward_function import create_reward_function
from .snake_env import SnakeEnv
from .training_state_manager import TrainingStateManager
from .model_manager import ModelManager

# 导入snake_core用于curses渲染
from snake_core import (
    state_to_grid,
    GameState,
    GameStateTuple
)


class SaveEvent(Enum):
    """保存事件类型枚举"""
    CHECKPOINT = "checkpoint"          # 定期检查点保存
    BEST_MODEL = "best_model"          # 最佳模型保存
    TRAINING_END = "training_end"      # 训练结束保存
    TRAINING_STATS = "training_stats"  # 训练统计信息保存


class SaveEventData:
    """保存事件数据类"""

    def __init__(self, event_type: SaveEvent, episode: int, score: float,
                 agent=None, training_stats: Dict = None, reason: str = ""):
        """
        初始化保存事件数据

        Args:
            event_type: 事件类型
            episode: 当前episode编号
            score: 当前分数
            agent: 代理对象（用于模型保存）
            training_stats: 训练统计信息（用于状态保存）
            reason: 保存原因描述
        """
        self.event_type = event_type
        self.episode = episode
        self.score = score
        self.agent = agent
        self.training_stats = training_stats or {}
        self.reason = reason
        self.timestamp = time.time()


class SaveEventHandler:
    """保存事件处理器接口"""

    def can_handle(self, event_data: SaveEventData) -> bool:
        """判断是否可以处理该事件"""
        raise NotImplementedError

    def handle(self, event_data: SaveEventData) -> bool:
        """处理保存事件"""
        raise NotImplementedError


class CheckpointSaveHandler(SaveEventHandler):
    """检查点保存处理器"""

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    def can_handle(self, event_data: SaveEventData) -> bool:
        return event_data.event_type == SaveEvent.CHECKPOINT

    def handle(self, event_data: SaveEventData) -> bool:
        """保存检查点（包括模型和训练统计信息）"""
        try:
            if event_data.agent:
                self.model_manager.save_checkpoint(
                    event_data.agent,
                    event_data.episode,
                    event_data.score
                )
                print(f"💾 已保存检查点: Episode {event_data.episode}, 分数: {event_data.score:.1f}")
            return True
        except Exception as e:
            print(f"⚠️ 检查点保存失败: {e}")
            return False


class BestModelSaveHandler(SaveEventHandler):
    """最佳模型保存处理器"""

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    def can_handle(self, event_data: SaveEventData) -> bool:
        return event_data.event_type == SaveEvent.BEST_MODEL

    def handle(self, event_data: SaveEventData) -> bool:
        """保存最佳模型"""
        try:
            if event_data.agent:
                self.model_manager.save_best_model(
                    event_data.agent,
                    event_data.episode,
                    int(event_data.score)
                )
                print(f"💾 已保存最佳模型: 分数: {int(event_data.score)}, Episode: {event_data.episode}")
            return True
        except Exception as e:
            print(f"⚠️ 最佳模型保存失败: {e}")
            return False


class TrainingStatsSaveHandler(SaveEventHandler):
    """训练统计信息保存处理器"""

    def __init__(self, state_manager: TrainingStateManager, training_stats: Dict):
        self.state_manager = state_manager
        self.training_stats = training_stats

    def can_handle(self, event_data: SaveEventData) -> bool:
        return event_data.event_type == SaveEvent.TRAINING_STATS

    def handle(self, event_data: SaveEventData) -> bool:
        """保存训练统计信息"""
        try:
            # 更新训练进度
            current_episode = event_data.episode
            total_steps = event_data.training_stats.get('total_steps', 0)
            self.state_manager.update_progress(current_episode, total_steps)

            # 保存状态
            if self.state_manager.save():
                print("💾 已保存训练统计信息")
                return True
            else:
                print("⚠️ 训练统计信息保存失败")
                return False
        except Exception as e:
            print(f"⚠️ 训练统计信息保存失败: {e}")
            return False


class SaveEventManager:
    """保存事件管理器"""

    def __init__(self):
        self.handlers: List[SaveEventHandler] = []

    def add_handler(self, handler: SaveEventHandler):
        """添加事件处理器"""
        self.handlers.append(handler)

    def trigger_event(self, event_data: SaveEventData) -> bool:
        """触发保存事件"""
        success_count = 0
        for handler in self.handlers:
            if handler.can_handle(event_data):
                if handler.handle(event_data):
                    success_count += 1
                else:
                    print(f"⚠️ 事件处理器 {handler.__class__.__name__} 处理失败")

        return success_count > 0


def print_grid_curses(stdscr, grid, title="", start_y=0):
    """在curses窗口中打印网格状态（用于训练渲染）"""
    term_height, term_width = stdscr.getmaxyx()
    grid_height, grid_width = grid.shape
    y = start_y

    # 检查是否超出终端边界
    required_width = grid_width * 2 + 2  # 左右边框各1，网格每格占2字符
    required_height = grid_height + 2 + (1 if title else 0)  # 网格 + 上下边框 + 标题

    if y + required_height > term_height or required_width > term_width:
        # 如果超出边界，只显示简单的文本信息
        if y < term_height:
            stdscr.addstr(y, 0, f"网格太大 ({grid_width}x{grid_height}) 无法完整显示")
            y += 1
            if y < term_height:
                stdscr.addstr(y, 0, f"终端尺寸: {term_width}x{term_height}")
        return y + 1

    if title and y < term_height:
        stdscr.addstr(y, 0, title)
        y += 1

    # 打印顶部边框
    if y < term_height:
        border_width = min(required_width, term_width)
        stdscr.addstr(y, 0, "┌" + "─" * (border_width - 2) + "┐")
        y += 1

    # 打印网格内容
    for row in range(grid_height):
        if y >= term_height:
            break
        stdscr.addstr(y, 0, "│")
        for col in range(grid_width):
            if 1 + col * 2 + 2 > term_width:  # 确保有空间写字符
                break
            cell = grid[row, col]
            if cell == GameState.EMPTY.value:
                stdscr.addstr(y, 1 + col * 2, "  ")
            elif cell == GameState.SNAKE_BODY.value:
                stdscr.addstr(y, 1 + col * 2, "░░")
            elif cell == GameState.SNAKE_HEAD.value:
                stdscr.addstr(y, 1 + col * 2, "██")
            elif cell == GameState.FOOD.value:
                stdscr.addstr(y, 1 + col * 2, "🍎")
            elif cell == GameState.WALL.value:
                stdscr.addstr(y, 1 + col * 2, "▓▓")

        if 1 + grid_width * 2 < term_width:
            stdscr.addstr(y, 1 + grid_width * 2, "│")
        y += 1

    # 打印底部边框
    if y < term_height:
        border_width = min(required_width, term_width)
        stdscr.addstr(y, 0, "└" + "─" * (border_width - 2) + "┘")
        y += 1

    return y


def print_training_info_curses(stdscr, episode, score, steps, total_reward, epsilon, recent_avg_score, start_y):
    """在curses窗口中打印训练信息"""
    term_height, term_width = stdscr.getmaxyx()

    if start_y < term_height:
        info_text = f"Episode: {episode:4d} | 分数: {score:3.0f} | 步数: {steps:4d} | 奖励: {total_reward:6.1f}"
        stdscr.addstr(start_y, 0, info_text[:term_width-1])

    if start_y + 1 < term_height:
        info_text2 = f"ε: {epsilon:.3f} | 近期平均: {recent_avg_score:4.1f}"
        stdscr.addstr(start_y + 1, 0, info_text2[:term_width-1])

    if start_y + 2 < term_height:
        stdscr.addstr(start_y + 2, 0, "训练中... 按 Ctrl+C 停止")

    return start_y + 4


class AdvancedTrainingManager:
    """
    高级训练管理器

    专注于DQN算法的训练框架
    """

    def __init__(
        self,
        algorithm: str = 'dqn',
        width: int = 20,
        height: int = 20,
        max_episodes: int = 10000,
        max_steps_per_episode: int = 1000,
        eval_freq: int = 100,
        eval_episodes: int = 10,
        reward_type: str = 'simplified',
        reward_config: Optional[Dict[str, Any]] = None,
        preprocessor_type: str = 'simple',
        device: str = 'auto',
        log_dir: str = './logs',
        render: bool = False,
        render_delay: float = 0.05,
        train_freq: int = 8,  # 每8步训练一次，优化GPU利用率
        checkpoint_freq: int = 1000,  # 每1000轮保存一次模型
        resume: bool = False,  # 是否从之前的训练中恢复
        **algorithm_kwargs
    ):
        """
        初始化高级训练管理器

        Args:
            algorithm: 算法类型 (必须为'dqn')
            width: 游戏区域宽度
            height: 游戏区域高度
            max_episodes: 最大训练轮数
            max_steps_per_episode: 每轮最大步数
            eval_freq: 评估频率
            eval_episodes: 评估时测试的轮数
            reward_type: 奖励函数类型 ('simplified')
            reward_config: 奖励函数配置参数
            preprocessor_type: 状态预处理器类型 ('simple')
            device: 计算设备
            log_dir: 日志目录
            render: 是否渲染游戏界面
            render_delay: 渲染延时时间（秒）
            train_freq: 训练频率，每N步训练一次（默认4，提高GPU利用率）
            resume: 是否从之前的训练中恢复模型和统计信息
            **algorithm_kwargs: DQN算法参数
        """
        self.algorithm = algorithm
        self.width = width
        self.height = height
        self.max_episodes = max_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.device = device
        self.render = render
        self.render_delay = render_delay
        self.train_freq = train_freq
        self.checkpoint_freq = checkpoint_freq
        self.resume = resume

        # 创建目录
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        # 注意：检查点目录现在由ModelManager管理

        # 创建Snake环境（使用标准Gymnasium接口）
        # 注意：当使用curses渲染时，我们不使用SnakeEnv的内置渲染，而是手动获取游戏状态进行渲染
        self.env = SnakeEnv(
            width=width,
            height=height,
            max_steps=max_steps_per_episode,
            reward_type=reward_type,
            preprocessor_type=preprocessor_type,
            render_mode=None,  # 禁用SnakeEnv的内置渲染
            **(reward_config or {})
        )

        # curses渲染相关
        self.use_curses_render = render
        self.stdscr = None  # curses窗口对象
        self.curses_initialized = False

        # 初始化奖励函数（用于兼容性，但主要使用环境中的）
        self.reward_function = create_reward_function(reward_type, reward_config)

        # 初始化状态预处理器（从环境获取）
        self.state_preprocessor = self.env.preprocessor

        # 创建算法代理（使用优化参数）
        self.agent = self._create_agent(algorithm, algorithm_kwargs)

        # 训练状态管理器
        self.state_manager = TrainingStateManager(self.log_dir)

        # 模型管理器
        self.model_manager = ModelManager(self.log_dir)

        # 训练状态
        self.current_episode = 0
        self.total_steps = 0
        self.start_time = None

        # 训练统计
        self.training_stats = {
            'episodes': [],
            'scores': [],
            'rewards': [],
            'lengths': [],  # 添加episode lengths
            'losses': [],
            'epsilons': [],
            'eval_scores': [],  # 统一字段名称
            'eval_rewards': [],  # 统一字段名称
            'skipped_experiences': [],  # 记录每轮跳过的经验存储次数
            'priority_memory_sizes': []  # 记录每轮优先经验池大小
        }

        # 保存事件管理器（需要在training_stats初始化之后）
        self.save_event_manager = SaveEventManager()
        self._setup_save_handlers()

        # 如果启用恢复，从之前的训练中恢复模型和统计信息
        if self.resume:
            self._load_previous_training_state()

        # 初始化内存监控器
        from memory_monitor import MemoryMonitor
        self.memory_monitor = MemoryMonitor(interval=50)

    def _setup_save_handlers(self):
        """设置保存事件处理器"""
        # 检查点保存处理器
        checkpoint_handler = CheckpointSaveHandler(self.model_manager)
        self.save_event_manager.add_handler(checkpoint_handler)

        # 最佳模型保存处理器
        best_model_handler = BestModelSaveHandler(self.model_manager)
        self.save_event_manager.add_handler(best_model_handler)

        # 训练统计信息保存处理器
        training_stats_handler = TrainingStatsSaveHandler(self.state_manager, self.training_stats)
        self.save_event_manager.add_handler(training_stats_handler)

    def _create_agent(self, algorithm: str, kwargs: Dict[str, Any]):
        """创建DQN代理"""
        if algorithm != 'dqn':
            raise ValueError(f"只支持DQN算法，当前算法: {algorithm}")
        return self._create_dqn_agent(kwargs)

    def _create_dqn_agent(self, kwargs: Dict[str, Any]) -> DQNAgent:
        """创建DQN代理"""
        from .end2end_network import create_snake_end2end

        # 根据预处理器动态确定输入通道数
        try:
            out_shape = self.state_preprocessor.get_output_shape()
            in_channels = int(out_shape[0]) if isinstance(out_shape, tuple) and len(out_shape) >= 1 else 22
        except Exception:
            in_channels = 22

        network = create_snake_end2end(
            self.width, self.height,
            num_actions=3,
            in_channels=in_channels
        )

        # 优化后的训练参数
        optimized_params = {
            'memory_size': kwargs.get('memory_size', 50000),      # 更大的经验回放缓冲区
            'batch_size': kwargs.get('batch_size', 128),          # 更大的批次大小
            'gamma': kwargs.get('gamma', 0.99),
            'learning_rate': kwargs.get('learning_rate', 5e-5),   # 更小的学习率
            'epsilon_start': kwargs.get('epsilon_start', 1.0),
            'epsilon_end': kwargs.get('epsilon_end', 0.02),        # 更高的最终探索率
            'epsilon_decay': kwargs.get('epsilon_decay', 0.999),   # 更慢的探索衰减
            'exploration_strategy': kwargs.get('exploration_strategy', 'epsilon_greedy'),
            'boltzmann_temperature': kwargs.get('boltzmann_temperature', 0.8),
            'target_update_freq': kwargs.get('target_update_freq', 1000),  # 更频繁的目标网络更新
            'update_target_per_episode': kwargs.get('update_target_per_episode', False),  # 每局更新目标网络
            'use_double_dqn': kwargs.get('use_double_dqn', True),
            'min_replay_size': kwargs.get('min_replay_size', 0),
            # PER 参数透传
            'use_per': kwargs.get('use_per', False),
            'per_alpha': kwargs.get('per_alpha', 0.6),
            'per_beta': kwargs.get('per_beta', 0.4),
            'per_beta_increment': kwargs.get('per_beta_increment', 1e-6),
        }

        return DQNAgent(
            network=network,
            state_shape=(self.height, self.width),  # 2D网格状态
            num_actions=3,
            device=self.device,
            **optimized_params
        )

    def _init_curses(self):
        """初始化curses环境"""
        if not self.use_curses_render:
            return

        try:
            self.stdscr = curses.initscr()
            curses.noecho()  # 不回显输入
            curses.cbreak()  # 立即响应按键
            self.stdscr.keypad(True)  # 启用特殊键
            self.stdscr.nodelay(True)  # 非阻塞输入
            curses.curs_set(0)  # 隐藏光标
            self.curses_initialized = True
        except Exception as e:
            print(f"⚠️ 警告: 初始化curses失败: {e}")
            print("将使用文本模式渲染...")
            self.use_curses_render = False

    def _cleanup_curses(self):
        """清理curses环境"""
        if self.curses_initialized and self.stdscr:
            try:
                curses.nocbreak()
                self.stdscr.keypad(False)
                curses.echo()
                curses.endwin()
            except:
                pass  # 忽略清理过程中的错误
            self.curses_initialized = False

    def _render_with_curses(self, episode, score, steps, total_reward, epsilon, recent_avg_score):
        """使用curses渲染当前训练状态"""
        if not self.use_curses_render or not self.curses_initialized or not self.stdscr:
            return

        try:
            self.stdscr.clear()

            # 获取当前游戏状态
            # 注意：我们需要从SnakeEnv中获取内部状态，但SnakeEnv可能没有公开这些信息
            # 这里我们先使用简单的文本渲染作为备选方案

            # 显示标题
            title = f"🐍 DQN训练 - Episode {episode}"
            y = print_grid_curses(self.stdscr, self._get_current_grid(), title)

            # 显示训练信息
            print_training_info_curses(
                self.stdscr, episode, score, steps, total_reward,
                epsilon, recent_avg_score, y
            )

            self.stdscr.refresh()

            # 添加延时以便观察每一步的变化
            time.sleep(self.render_delay)

        except Exception as e:
            # 如果渲染失败，静默处理
            pass

    def _get_current_grid(self):
        """获取当前游戏状态的网格表示"""
        try:
            # 从SnakeEnv获取当前的游戏状态
            if hasattr(self.env, 'game_state') and self.env.game_state is not None:
                # 将游戏状态转换为网格
                grid = state_to_grid(self.width, self.height,
                                   self.env.game_state.snake_body,
                                   self.env.game_state.snake_head,
                                   self.env.game_state.food)
                return grid
            else:
                # 如果游戏状态不可用，返回空网格
                import numpy as np
                return np.zeros((self.height, self.width), dtype=int)
        except Exception as e:
            # 如果获取失败，返回空网格
            import numpy as np
            return np.zeros((self.height, self.width), dtype=int)

    def train(self) -> Dict[str, Any]:
        """
        执行训练过程

        Returns:
            训练结果统计
        """
        self.start_time = time.time()

        # 初始化curses渲染（如果启用）
        self._init_curses()

        # 启动内存监控
        self.memory_monitor.start()
        self.memory_monitor.record(0)  # 记录训练开始时的内存

        print(f"🚀 开始 {self.algorithm.upper()} 训练")
        print(f"   网格尺寸: {self.width}x{self.height}")
        print(f"   最大轮数: {self.max_episodes}")
        print(f"   奖励函数: {type(self.reward_function).__name__}")
        print(f"   状态预处理器: {type(self.state_preprocessor).__name__}")
        print(f"   计算设备: {self.device}")
        if self.use_curses_render:
            print("   渲染模式: 终端curses界面")
        print("=" * 60)

        for episode in range(self.max_episodes):
            self.current_episode = episode

            # 定期记录内存使用情况 (每5轮记录一次)
            if episode % 5 == 0:
                self.memory_monitor.record(episode)

            # 执行一轮训练
            episode_stats = self._train_episode()

            # 更新统计信息
            self._update_training_stats(episode_stats)

            # 检查是否打破最高得分记录
            if episode_stats['score'] > self.state_manager.best_score:
                self._handle_new_record(episode_stats['score'], episode)

            # 每一局都打印进度提示
            if True:
                elapsed_time = time.time() - self.start_time

                # 计算统计数据 - 使用更合适的窗口大小
                # 对于每一局都打印的情况，使用较小的窗口以便更敏感地反映变化
                recent_window = min(20, len(self.training_stats['scores']))
                if len(self.training_stats['scores']) >= recent_window:
                    recent_scores = self.training_stats['scores'][-recent_window:]
                    recent_rewards = self.training_stats['rewards'][-recent_window:]
                    avg_recent_score = np.mean(recent_scores)
                    avg_recent_reward = np.mean(recent_rewards)
                else:
                    # 训练初期使用全局平均值
                    avg_recent_score = np.mean(self.training_stats['scores']) if self.training_stats['scores'] else 0
                    avg_recent_reward = np.mean(self.training_stats['rewards']) if self.training_stats['rewards'] else 0

                # 构建原因信息部分
                reason_info = ""
                if episode_stats.get('reason_desc'):
                    reason_info = f" | 结束原因: {episode_stats['reason_desc']}"

                print(f"📊 Episode {episode:4d} | 分数: {episode_stats['score']:3.0f} | "
                      f"步数: {episode_stats['steps']:4d} | "
                      f"奖励: {episode_stats['total_reward']:6.1f} | "
                      f"近期平均: {avg_recent_score:4.1f} | "
                      f"ε: {getattr(self.agent, 'epsilon', 0):.3f} | "
                      f"用时: {elapsed_time/60:.1f}min{reason_info}")

                # 调试：内存与采样健康度
                if episode % 10 == 0:
                    try:
                        pm = len(self.agent.priority_memory) if hasattr(self.agent, 'priority_memory') else 0
                        mem_len = len(self.agent.memory) if hasattr(self.agent, 'memory') else 0
                        print(f"[DEBUG][episode] mem={mem_len} pm={pm} train_freq={self.train_freq} batch={getattr(self.agent, 'batch_size', '?')}")
                    except Exception:
                        pass

            # 定期评估
            if episode % self.eval_freq == 0:
                # 记录评估前的内存使用
                self.memory_monitor.record(episode)
                eval_stats = self._evaluate_agent()
                self.training_stats['eval_scores'].append(eval_stats['mean_score'])
                self.training_stats['eval_rewards'].append(eval_stats['mean_reward'])

                print(f"🔍 评估结果 | 平均分数: {eval_stats['mean_score']:4.1f} | "
                      f"最高分数: {eval_stats['max_score']} | "
                      f"评估轮数: {self.eval_episodes}")

            # 周期性保存检查点（每checkpoint_freq轮）
            if (episode + 1) % self.checkpoint_freq == 0:
                # 使用事件系统触发检查点保存
                event_data = SaveEventData(
                    event_type=SaveEvent.CHECKPOINT,
                    episode=episode + 1,
                    score=self.training_stats['scores'][-1] if self.training_stats['scores'] else 0,
                    agent=self.agent,
                    training_stats={'total_steps': self.total_steps},
                    reason=f"定期检查点 (每{self.checkpoint_freq}轮)"
                )
                self.save_event_manager.trigger_event(event_data)

        # 训练结束时保存训练统计信息，用于恢复训练
        event_data = SaveEventData(
            event_type=SaveEvent.TRAINING_STATS,
            episode=self.current_episode,
            score=self.training_stats['scores'][-1] if self.training_stats['scores'] else 0,
            training_stats={'total_steps': self.total_steps},
            reason="训练结束"
        )
        self.save_event_manager.trigger_event(event_data)

        training_time = time.time() - self.start_time

        # 停止内存监控并生成报告
        self.memory_monitor.stop()
        print("🔍 生成训练内存使用报告...")
        self.memory_monitor.report()

        # 清理curses环境
        self._cleanup_curses()

        print(f"\n✅ 训练完成！总时间: {training_time:.2f}秒")
        print(f"   平均分数: {np.mean(self.training_stats['scores']):.2f}")
        print(f"   最高分数: {max(self.training_stats['scores'])}")

        return self.get_training_summary()

    def _train_episode(self) -> Dict[str, Any]:
        """训练单个episode - 使用SnakeEnv"""
        # 重置环境
        obs, info = self.env.reset()

        # 重置agent的episode状态
        if hasattr(self.agent, 'reset_episode'):
            self.agent.reset_episode()

        episode_stats = {
            'score': 0,
            'total_reward': 0.0,
            'steps': 0,
            'loss': None,
            'skipped_experiences': 0  # 记录该轮跳过的经验存储次数
        }


        for step in range(self.max_steps_per_episode):
            # 选择动作
            action = self.agent.select_action(obs)

            # 执行动作（使用SnakeEnv的标准step接口）
            next_obs, reward, terminated, truncated, info = self.env.step(action)

            # 如果启用渲染，使用curses渲染
            if self.render:
                # 计算近期平均分数用于显示
                recent_window = min(20, len(self.training_stats['scores']))
                recent_scores = self.training_stats['scores'][-recent_window:] if self.training_stats['scores'] else [0]
                recent_avg_score = np.mean(recent_scores)

                # 获取epsilon值
                epsilon = getattr(self.agent, 'epsilon', 0)

                # 使用curses渲染
                self._render_with_curses(
                    self.current_episode, episode_stats['score'], episode_stats['steps'],
                    episode_stats['total_reward'], epsilon, recent_avg_score
                )

            # 存储经验（SnakeEnv在reset已填充4帧，安全从第0步开始）
            done = terminated or truncated
            self.agent.store_experience(obs, action, reward, next_obs, done)

            # 按训练频率进行训练更新（提高GPU利用率）
            if hasattr(self.agent, 'train_step') and (episode_stats['steps'] + 1) % self.train_freq == 0:
                step_loss = self.agent.train_step()
                if step_loss is not None:
                    episode_stats['loss'] = step_loss

            # 更新状态
            obs = next_obs

            # 更新统计
            episode_stats['total_reward'] += reward
            episode_stats['steps'] += 1
            if info.get('ate_food', False):
                episode_stats['score'] += 1

            # 检查游戏结束
            if terminated:
                # 将游戏结束原因添加到统计信息中
                game_over_reason = info.get('game_over_reason')
                if game_over_reason:
                    reason_desc = {
                        'hit_wall': '撞墙',
                        'hit_self': '撞到自己',
                        'starvation': '长时间未进食'
                    }.get(game_over_reason, game_over_reason)
                    episode_stats['reason_desc'] = reason_desc
                else:
                    episode_stats['reason_desc'] = None
                break

            # 检查截断（达到最大步数）
            if truncated:
                episode_stats['reason_desc'] = '达到最大步数'
                break

        # Episode结束时进行额外批量训练以提高GPU利用率
        if hasattr(self.agent, 'train_step'):
            # 在episode结束时进行额外的训练步骤
            extra_train_steps = max(1, episode_stats['steps'] // 8)  # 根据episode长度决定额外训练次数
            for _ in range(extra_train_steps):
                extra_loss = self.agent.train_step()
                if extra_loss is not None:
                    episode_stats['loss'] = extra_loss  # 更新为最后一次训练的loss

        # 更新agent的episode计数
        if hasattr(self.agent, 'episodes'):
            self.agent.episodes += 1

            # 每局更新策略：在每局结束时更新
            if getattr(self.agent, 'update_target_per_episode', False):
                self.agent.update_target_network(force_update=True)

        self.total_steps += episode_stats['steps']

        return episode_stats

    def _evaluate_agent(self) -> Dict[str, Any]:
        """评估代理性能 - 使用SnakeEnv"""
        scores = []
        rewards = []

        for _ in range(self.eval_episodes):
            # 使用SnakeEnv进行评估
            obs, info = self.env.reset()
            episode_score = 0
            episode_reward = 0.0
            steps = 0

            terminated = False
            truncated = False

            while not (terminated or truncated) and steps < self.max_steps_per_episode:
                # 评估模式：不探索
                action = self.agent.select_action(obs, training=False)

                # 执行动作
                next_obs, reward, terminated, truncated, info = self.env.step(action)

                # 累积奖励和分数
                episode_reward += reward
                if info.get('ate_food', False):
                    episode_score += 1

                # 更新状态
                obs = next_obs
                steps += 1

            scores.append(episode_score)
            rewards.append(episode_reward)

        return {
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'max_score': max(scores),
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards)
        }

    def _update_training_stats(self, episode_stats: Dict[str, Any]):
        """更新训练统计信息"""
        self.training_stats['episodes'].append(self.current_episode)
        self.training_stats['scores'].append(episode_stats['score'])
        self.training_stats['rewards'].append(episode_stats['total_reward'])
        self.training_stats['lengths'].append(episode_stats['steps'])  # 保存episode长度
        self.training_stats['skipped_experiences'].append(episode_stats['skipped_experiences'])  # 保存跳过的经验数

        if episode_stats['loss'] is not None:
            self.training_stats['losses'].append(episode_stats['loss'])

        # 记录epsilon（如果有的话）
        if hasattr(self.agent, 'epsilon'):
            self.training_stats['epsilons'].append(self.agent.epsilon)

        # 记录优先经验池大小
        if hasattr(self.agent, 'priority_memory'):
            self.training_stats['priority_memory_sizes'].append(len(self.agent.priority_memory))
        # 输出training_stats结构占用的内存大小（调试用）
        try:
            stats_size = sys.getsizeof(self.training_stats)
            # 递归统计每个字段的内存占用
            for k, v in self.training_stats.items():
                try:
                    stats_size += sys.getsizeof(v)
                except Exception:
                    pass
            print(f"[DEBUG] training_stats 内存占用: {stats_size/1024:.2f} KB")
        except Exception as e:
            print(f"[DEBUG] 计算training_stats内存占用失败: {e}")




    def get_training_summary(self) -> Dict[str, Any]:
        """获取训练总结"""
        scores = np.array(self.training_stats['scores'])
        rewards = np.array(self.training_stats['rewards'])

        summary = {
            'algorithm': self.algorithm,
            'total_episodes': len(scores),
            'total_steps': self.total_steps,
            'training_time': time.time() - (self.start_time or time.time()),
            'final_score': {
                'mean': float(np.mean(scores[-100:])),
                'std': float(np.std(scores[-100:])),
                'max': float(max(scores))
            },
            'final_reward': {
                'mean': float(np.mean(rewards[-100:])),
                'std': float(np.std(rewards[-100:])),
                'max': float(max(rewards))
            },
            'evaluation_scores': self.training_stats.get('eval_scores', []),
            'best_score': self.state_manager.best_score,
            'best_score_episode': self.state_manager.best_score_episode,
            'agent_stats': self.agent.get_stats() if hasattr(self.agent, 'get_stats') else {}
        }

        return summary

    def _handle_new_record(self, new_score: int, episode: int):
        """
        处理新的最高得分记录

        Args:
            new_score: 新的最高得分
            episode: 达到这个得分的episode编号
        """
        # 更新最高得分记录
        old_best = self.state_manager.best_score
        if self.state_manager.update_best_score(new_score, episode):
            print(f"🎉 新的最高得分记录！分数: {new_score} (之前: {old_best}) | Episode: {episode}")
        else:
            return

        # 使用事件系统触发最佳模型保存
        event_data = SaveEventData(
            event_type=SaveEvent.BEST_MODEL,
            episode=episode,
            score=new_score,
            agent=self.agent,
            reason=f"打破最高得分记录 (之前: {old_best})"
        )
        self.save_event_manager.trigger_event(event_data)

    def _load_previous_training_state(self):
        """
        从之前的训练中恢复模型和统计信息
        """
        if self.resume:
            print(f"🔄 正在从之前的训练中恢复...")

            # 使用ModelManager加载最佳模型
            if self.model_manager.load_checkpoint(self.agent):
                print(f"✅ 已从之前的训练中恢复模型")
            else:
                print(f"ℹ️ 未找到可用的模型，将从头开始训练")

            # 恢复训练统计信息
            if self.state_manager.load():
                print(f"✅ 已恢复训练统计信息 (最佳得分: {self.state_manager.best_score})")
            else:
                print(f"ℹ️ 未找到训练统计文件，将使用默认状态")

            if self.model_manager.has_best_model():
                print(f"🎯 继续训练，当前最佳得分: {self.state_manager.best_score}")
        else:
            print(f"ℹ️ 未启用恢复模式，将从头开始训练")

    def plot_training_curves(self, save_path: Optional[str] = None):
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        episodes = self.training_stats['episodes']

        # 分数曲线
        axes[0, 0].plot(episodes, self.training_stats['scores'])
        axes[0, 0].set_title('Training Scores')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].grid(True)

        # 奖励曲线
        axes[0, 1].plot(episodes, self.training_stats['rewards'])
        axes[0, 1].set_title('Training Rewards')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Total Reward')
        axes[0, 1].grid(True)

        # 损失曲线
        if self.training_stats['losses']:
            axes[1, 0].plot(episodes[:len(self.training_stats['losses'])], self.training_stats['losses'])
            axes[1, 0].set_title('Training Loss')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].grid(True)

        # ε衰减曲线
        if self.training_stats['epsilons']:
            axes[1, 1].plot(episodes[:len(self.training_stats['epsilons'])], self.training_stats['epsilons'])
            axes[1, 1].set_title('Epsilon Decay')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Epsilon')
            axes[1, 1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()

