import os
import numpy as np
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
        self.step_penalty = float(getattr(env_config, "step_penalty", -0.01))

        # 空间定义：观测为10x10网格展平并归一化到[0,1]；动作为离散3值
        self.observation_space = Box(low=0.0, high=1.0, shape=(self.width * self.height,), dtype=np.float32)
        self.action_space = Discrete(3)

        # 运行时状态
        self._current_step = 0
        self.episode_count = 0
        self.episode_scores_history = []

        self.direction = "right"
        self.last_food_steps = 0
        self.score = 0
        self.state: GameStateTuple = None  # type: ignore

        # 渲染资源
        self._fig = None
        self._ax = None

    # ---- 基础接口 ----
    def reset(self, **kwargs):
        self._current_step = 0
        self.episode_count += 1
        self.direction = "right"
        self.last_food_steps = 0
        self.score = 0

        # 创建初始游戏状态（含外圈墙，自动生成食物）
        self.state = create_initial_state(self.width, self.height)

        observation = self._get_obs()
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

        # 奖励设计：吃食物+1，死亡-1，步进小惩罚
        reward = (1.0 if ate_food else 0.0) + (-1.0 if terminated else 0.0) + self.step_penalty
        reward = float(np.clip(reward, -1.0, 1.0))

        # 更新内部状态
        self.state = new_state
        self.direction = new_dir

        # 统计结算
        if terminated or truncated:
            self.episode_scores_history.append(self.score)

        observation = self._get_obs()
        info = {
            "current_step": self._current_step,
            "ate_food": ate_food,
            "reason": reason,
            "score": self.score,
            "is_success": False if (terminated or truncated) else True,
        }

        return observation, reward, terminated, truncated, info

    # ---- 渲染与工具 ----
    def render(self, mode: str = "human"):
        if mode == "human":
            self._render_to_screen()
            return None
        elif mode == "rgb_array":
            return self._render_to_array()
        else:
            raise ValueError(f"不支持的渲染模式: {mode}")

    def close(self):
        try:
            import matplotlib.pyplot as plt
            if self._fig is not None:
                plt.close(self._fig)
            else:
                plt.close("all")
        except Exception:
            pass

    def _get_obs(self):
        grid = state_to_grid(
            self.width,
            self.height,
            self.state.snake_body,
            self.state.head,
            self.state.food,
            self.state.walls,
        )
        obs = (grid.astype(np.float32) / 4.0).reshape(-1)
        return obs

    def _render_to_screen(self):
        import matplotlib.pyplot as plt
        grid = state_to_grid(
            self.width,
            self.height,
            self.state.snake_body,
            self.state.head,
            self.state.food,
            self.state.walls,
        )
        if self._fig is None or self._ax is None:
            self._fig, self._ax = plt.subplots(figsize=(4, 4))
        self._ax.clear()
        self._ax.imshow(grid, cmap="viridis", vmin=0, vmax=4, origin="upper")
        self._ax.set_title(f"Snake | step={self._current_step} score={self.score}")
        self._ax.set_xticks([])
        self._ax.set_yticks([])
        plt.pause(0.05)

    def _render_to_array(self):
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(4, 4))
        ax = fig.add_subplot(111)
        grid = state_to_grid(
            self.width,
            self.height,
            self.state.snake_body,
            self.state.head,
            self.state.food,
            self.state.walls,
        )
        ax.imshow(grid, cmap="viridis", vmin=0, vmax=4, origin="upper")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close(fig)
        return image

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
            plt.plot(range(len(self.episode_scores_history)), self.episode_scores_history)
            plt.title("Episode Rewards")
            plt.xlabel("Episode")
            plt.ylabel("Return")
            plt.savefig(filepath)
            plt.close()
            return filepath
        except Exception:
            return None

    def __del__(self):
        # 非关键路径：尝试持久化奖励曲线
        try:
            self.plot_rewards_curve()
        except Exception:
            pass


