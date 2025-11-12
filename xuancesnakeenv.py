import os
import numpy as np
import random
from typing import Optional, Callable
from gymnasium.spaces import Box, Discrete
from xuance.environment import RawEnvironment

# 依赖贪吃蛇纯函数核心
# 注意：训练脚本会在导入本模块前追加 sys.path，确保可以找到 mlsnake
from snake_core import (
    GameStateTuple,
    create_initial_state,
    generate_random_food,
    state_to_grid,
    snake_game_step,
    get_new_direction,
)
from frame_stacking import MultiChannelFrameStacker


class XuanceSnakeEnv(RawEnvironment):
    """基于 mlsnake.snake_core 的 Xuance 环境封装（10x10，DQN，端到端）"""

    ACTION_MAP = {0: "left", 1: "straight", 2: "right"}

    def __init__(self, env_config):
        super(XuanceSnakeEnv, self).__init__()

        # 基本配置
        self.env_id = getattr(env_config, "env_id", "snake-10x10-v0")
        self.width = int(getattr(env_config, "width", 10))
        self.height = int(getattr(env_config, "height", 10))
        self.max_episode_steps = int(getattr(env_config, "max_episode_steps", 500))
        self.step_penalty = float(getattr(env_config, "step_penalty", -0.001))
        raw_frame_stack = int(getattr(env_config, "frame_stack", 4))
        if raw_frame_stack < 1:
            raise ValueError(f"frame_stack 必须 >= 1，当前为 {raw_frame_stack}")
        self.frame_stack = raw_frame_stack

        # 空间定义：观测为CHW格式的帧堆叠，形状为(4*frame_stack, height, width)，像素0..255
        self.observation_space = Box(low=0, high=255,
                                   shape=(4 * self.frame_stack, self.height, self.width),
                                   dtype=np.uint8)
        self.action_space = Discrete(3)

        # 自适应生存奖励设置
        self.long_survival_bonus_step = int(getattr(env_config, "long_survival_bonus_step", 0))
        self.long_survival_bonus_reward = float(getattr(env_config, "long_survival_bonus_reward", 0.0))

        # 运行时状态
        self._current_step = 0
        self.episode_count = 0
        self.episode_scores_history = []

        self.direction = "right"
        self.last_food_steps = 0
        self.score = 0
        self.state: GameStateTuple = None  # type: ignore
        self.last_food_distance = None  # 用于计算距离奖励

        # 帧堆叠器：使用 MultiChannelFrameStacker（4通道）
        self.frame_stacker = MultiChannelFrameStacker(
            stack_size=self.frame_stack,
            channels=4
        )
        
        # 自动绘制配置
        self.auto_plot_food_curve = getattr(env_config, "auto_plot_food_curve", False)
        self.food_curve_path = getattr(env_config, "food_curve_path", None)
        
        # 复现性：根据配置设定种子
        self.seed(int(getattr(env_config, "env_seed", 1)))

    # ---- 基础接口 ----
    def reset(self, **kwargs):
        self._current_step = 0
        self.episode_count += 1
        self.direction = "right"
        self.last_food_steps = 0
        self.score = 0
        self.last_food_distance = None

        # 创建初始游戏状态（含外圈墙，自动生成食物）
        self.state = create_initial_state(self.width, self.height)
        
        # 初始化距离跟踪
        if self.state.food is not None:
            self.last_food_distance = abs(self.state.head.x - self.state.food.x) + abs(self.state.head.y - self.state.food.y)

        # 初始化帧堆叠器：用初始帧填充frame_stack次
        initial_frame = self._get_single_frame()
        if initial_frame.shape != (4, self.height, self.width) or initial_frame.dtype != np.uint8:
            raise ValueError(
                f"初始帧形状/类型异常: got {initial_frame.shape}, {initial_frame.dtype}, expected {(4, self.height, self.width)}, uint8"
            )
        observation = self.frame_stacker.reset(initial_frame)
        info = {
            "episode_count": self.episode_count,
            "max_steps": self.max_episode_steps,
        }
        return observation, info

    def step(self, action):
        # 校验动作
        if isinstance(action, (np.ndarray, list)):
            action = int(np.asarray(action).item())
        else:
            action = int(action)
        assert self.action_space.contains(action), f"动作{action}超出范围{self.action_space}"

        self._current_step += 1

        action_str = self.ACTION_MAP[action]
        new_dir = get_new_direction(self.direction, action_str)

        # 执行一次纯函数步进
        new_state, game_over, reason = snake_game_step(
            state=self.state,
            width=self.width,
            height=self.height,
            direction=self.direction,
            action=action_str,
            steps=self._current_step,
            score=self.score,
            last_food_steps=self.last_food_steps,
            max_starvation_steps=200,
        )

        # 是否吃到食物：从"有食物"变为"无食物"
        ate_food = (self.state.food is not None) and (new_state.food is None)

        # 维护食物与计数
        if ate_food:
            # 生成新食物，避免重叠
            new_food = generate_random_food(new_state, self.width, self.height)
            new_state = GameStateTuple(snake_body=new_state.snake_body, food=new_food, walls=new_state.walls)
            self.last_food_steps = 0
            self.score += 1
        else:
            self.last_food_steps += 1

        # 终止与截断
        terminated = bool(game_over)
        truncated = bool(self._current_step >= self.max_episode_steps)

        # ========== 改进的奖励函数 ==========
        reward = 0.0

        # 1. 吃食物奖励（基础 + 基于分数的缩放）
        if ate_food:
            base_food_reward = 1.0
            # 随着蛇变长，吃食物的奖励增加（鼓励持续成长）
            food_reward = base_food_reward + 0.1 * self.score
            reward += food_reward
            # 重置距离跟踪
            self.last_food_distance = None

        # 2. 距离奖励（鼓励接近食物）
        if not ate_food and not terminated:
            if self.state.food is not None and new_state.food is not None:
                current_distance = abs(new_state.head.x - new_state.food.x) + abs(new_state.head.y - new_state.food.y)
                if self.last_food_distance is not None:
                    # 如果更接近食物，给予奖励；如果远离，给予小惩罚
                    distance_change = self.last_food_distance - current_distance
                    distance_reward = 0.02 * distance_change  # 每接近1步给0.02奖励
                    reward += distance_reward
                self.last_food_distance = current_distance
            elif new_state.food is not None:
                # 新生成食物，初始化距离
                self.last_food_distance = abs(new_state.head.x - new_state.food.x) + abs(new_state.head.y - new_state.food.y)

        # 3. 生存奖励（鼓励长期生存）
        if not terminated:
            survival_reward = 0.001  # 每存活一步给予小奖励
            reward += survival_reward
            if (
                self.long_survival_bonus_step > 0
                and self._current_step >= self.long_survival_bonus_step
            ):
                reward += self.long_survival_bonus_reward

        # 4. 死亡惩罚（区分不同死亡原因）
        if terminated:
            if reason == 'hit_self':
                death_penalty = -2.0  # 撞自己更严重
            elif reason == 'hit_wall':
                death_penalty = -1.5  # 撞墙稍轻
            elif reason == 'starvation':
                death_penalty = -1.0  # 饿死最轻（至少尝试了）
            else:
                death_penalty = -1.0
            reward += death_penalty

        # 5. 步进惩罚（已减小）
        reward += self.step_penalty

        # 6. 裁剪奖励范围
        reward = float(np.clip(reward, -3.0, 5.0))

        # 更新内部状态
        self.state = new_state
        self.direction = new_dir

        # 更新帧堆叠器
        new_frame = self._get_single_frame()
        observation = self.frame_stacker.append(new_frame)

        # 统计结算
        if terminated or truncated:
            self.episode_scores_history.append(self.score)
            if len(self.episode_scores_history) % 100 == 0:
                # 自动绘制食物曲线（如果启用）
                if self.auto_plot_food_curve and self.food_curve_path:
                    try:
                        self.plot_food_curve(self.food_curve_path)
                    except Exception as e:
                        # 静默失败，避免影响训练流程
                        pass
        
        info = {
            "current_step": self._current_step,
            "ate_food": ate_food,
            "reason": reason,
            "score": self.score,
            "is_success": False if (terminated or truncated) else True,
        }

        return observation, reward, terminated, truncated, info

    def close(self):
        pass

    def render(self):
        pass

    def _get_single_frame(self):
        """获取单帧观测（C=4, H, W），uint8 0..255（CHW）"""
        grid = state_to_grid(
            self.width,
            self.height,
            self.state.snake_body,
            self.state.head,
            self.state.food,
            self.state.walls,
        )
        # 防御性检查：state_to_grid 的输出应为 (4, H, W)
        if grid.shape != (4, self.height, self.width):
            raise ValueError(
                f"state_to_grid 输出形状异常: got {grid.shape}, expected {(4, self.height, self.width)}"
            )
        # 直接返回 CHW（4, H, W），并放大到 0..255
        frame_chw = (grid * 255).astype(np.uint8)
        return frame_chw

    def _get_obs(self):
        """获取帧堆叠观测（C, H, W），uint8，C=4*frame_stack（CHW）"""
        # 直接从帧堆叠器获取堆叠后的帧
        return self.frame_stacker.get_stacked_frames()

    # ---- 统计与持久化 ----
    def get_reward_stats(self):
        if not self.episode_scores_history:
            return {
                "total_episodes": 0,
                "average_reward": 0.0,
                "best_reward": 0.0,
                "worst_reward": 0.0,
            }
        return {
            "total_episodes": len(self.episode_scores_history),
            "average_reward": float(np.mean(self.episode_scores_history)),
            "best_reward": float(np.max(self.episode_scores_history)),
            "worst_reward": float(np.min(self.episode_scores_history)),
        }

    def plot_rewards_curve(self, filepath: str = "snake_rewards.png"):
        try:
            import matplotlib.pyplot as plt
            if not self.episode_scores_history:
                return None
            # Note: episode_scores_history stores foods-per-episode, not true return.
            # We keep the legacy function name for backward compatibility but label clearly.
            rewards = np.asarray(self.episode_scores_history, dtype=float)
            x = np.arange(len(rewards))
            plt.figure()
            plt.plot(x, rewards, label="Foods per Episode", color="#1f77b4", linewidth=1)
            # MA(5) 移动平均
            if len(rewards) >= 5:
                window = 5
                kernel = np.ones(window, dtype=float) / window
                ma = np.convolve(rewards, kernel, mode="valid")
                x_ma = np.arange(window - 1, len(rewards))
                plt.plot(x_ma, ma, label="MA(5)", color="#d62728", linewidth=2)
            # 累计平均曲线（从第0个 episode 开始的算术平均）
            cumulative_avg = np.cumsum(rewards) / (np.arange(len(rewards)) + 1)
            plt.plot(x, cumulative_avg, color="#2ca02c", linestyle="--", linewidth=1.5, label="Cumulative Avg")
            plt.title("Foods per Episode")
            plt.xlabel("Episode")
            plt.ylabel("Foods")
            plt.legend()
            plt.tight_layout()
            plt.savefig(filepath)
            plt.close()
            return filepath
        except Exception:
            return None

    def plot_food_curve(self, save_path: str = "food_curve.png"):
        """绘制每episode吃到食物的曲线图"""
        try:
            import matplotlib.pyplot as plt
            # 确保中文字体支持（如果全局未设置）
            font_list = plt.rcParams.get('font.sans-serif', [])
            if not font_list or (isinstance(font_list, list) and len(font_list) == 0):
                chinese_fonts = [
                    'Noto Sans CJK SC',
                    'WenQuanYi Micro Hei',
                    'WenQuanYi Zen Hei',
                    'SimHei',
                    'Microsoft YaHei',
                    'DejaVu Sans',
                ]
                plt.rcParams['font.sans-serif'] = chinese_fonts
                plt.rcParams['axes.unicode_minus'] = False
            
            if not self.episode_scores_history or len(self.episode_scores_history) == 0:
                return False
            
            scores = np.array(self.episode_scores_history)
            episodes = np.arange(len(scores))
            
            plt.figure(figsize=(10, 6))
            plt.plot(episodes, scores, 'b-', linewidth=1, alpha=0.7, label='Foods per episode')
            
            # 计算从0-episode开始的平均数
            if len(scores) >= 1:
                cumulative_avg = np.cumsum(scores) / np.arange(1, len(scores) + 1)
                plt.plot(episodes, cumulative_avg, 'r-', linewidth=2, label='Cumulative average')
            
            plt.xlabel('Episode')
            plt.ylabel('Number of foods eaten')
            plt.title(f'Training progress: Foods per episode (Total {len(scores)} episodes)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(save_path, dpi=100)
            plt.close()
            return True
        except Exception as e:
            print(f"保存食物曲线图时发生错误: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ---- 复现性控制 ----
    def seed(self, seed: int):
        try:
            seed_int = int(seed)
        except Exception:
            seed_int = 1
        random.seed(seed_int)
        np.random.seed(seed_int)
        self._seed = seed_int
        return [seed_int]

    # 去除 __del__ 渲染逻辑，不做隐式保存
