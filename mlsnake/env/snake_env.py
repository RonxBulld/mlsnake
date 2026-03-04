"""Core Gym environment for Snake (step/reset + reward shaping)."""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box, Discrete

from mlsnake.config.schedules import Schedule, constant_schedule
from mlsnake.core import (
    GameStateTuple,
    create_initial_state,
    generate_random_food,
    get_new_direction,
    snake_game_step,
    state_to_grid,
)
from mlsnake.env.wrappers.frame_stacking import MultiChannelFrameStacker

from .render_mixin import SnakeRenderMixin
from .stats_mixin import SnakeStatsMixin


class SnakeEnv(SnakeStatsMixin, SnakeRenderMixin, gym.Env):
    """Gymnasium-compatible Snake environment (without Xuance dependency)."""

    ACTION_MAP = {0: "left", 1: "straight", 2: "right"}

    def __init__(self, env_config):
        super().__init__()

        self.width = int(getattr(env_config, "width", 10))
        self.height = int(getattr(env_config, "height", 10))
        self.max_episode_steps = int(getattr(env_config, "max_episode_steps", 500))
        raw_frame_stack = int(getattr(env_config, "frame_stack", 4))
        if raw_frame_stack < 1:
            raise ValueError(f"frame_stack 必须 >= 1，当前为 {raw_frame_stack}")
        self.frame_stack = raw_frame_stack

        self.observation_space = Box(
            low=0,
            high=255,
            shape=(4 * self.frame_stack, self.height, self.width),
            dtype=np.uint8,
        )
        self.action_space = Discrete(3)

        self.step_penalty = float(getattr(env_config, "step_penalty", -0.003))
        self.base_food_reward = float(getattr(env_config, "base_food_reward", 1.0))
        self.len_bonus_coef = float(getattr(env_config, "len_bonus_coef", 0.04))
        self.speed_bonus_c = float(getattr(env_config, "food_speed_bonus_c", 0.5))
        self.speed_bonus_T = int(getattr(env_config, "food_speed_bonus_T", 50))
        self.use_potential_shaping = bool(getattr(env_config, "use_potential_shaping", True))
        self.distance_coef = float(getattr(env_config, "distance_coef", 0.02))
        self.shape_gamma = float(getattr(env_config, "shape_gamma", 0.99))
        self.shape_anneal_from = int(getattr(env_config, "shape_anneal_from_steps", 100_000))
        self.shape_anneal_duration = int(
            getattr(env_config, "shape_anneal_duration_steps", 400_000)
        )
        self.speed_anneal_from = int(getattr(env_config, "speed_anneal_from_steps", 100_000))
        self.speed_anneal_duration = int(
            getattr(env_config, "speed_anneal_duration_steps", 400_000)
        )
        self.max_starvation_steps = int(getattr(env_config, "max_starvation_steps", 200))

        self._current_step = 0
        self.global_steps = 0
        self.episode_count = 0
        self.episode_scores_history = []

        self.direction = "right"
        self.last_food_steps = 0
        self.score = 0
        self.state: GameStateTuple = None  # type: ignore
        self._prev_distance = None

        self.frame_stacker = MultiChannelFrameStacker(
            stack_size=self.frame_stack,
            channels=4,
        )

        self._shape_factor_schedule = self._build_factor_schedule(
            start=self.shape_anneal_from,
            duration=self.shape_anneal_duration,
        )
        self._speed_factor_schedule = self._build_factor_schedule(
            start=self.speed_anneal_from,
            duration=self.speed_anneal_duration,
        )

        self.render_enabled = bool(getattr(env_config, "render", False))
        self.render_mode = str(getattr(env_config, "render_mode", "human"))
        self.render_fps = int(getattr(env_config, "fps", 30))
        self._render_cell = int(getattr(env_config, "render_cell", 32))
        self.render_tensor_panel = bool(getattr(env_config, "render_tensor_panel", False))
        self.render_tensor_show_values = bool(
            getattr(env_config, "render_tensor_show_values", True)
        )

        self._pg = None
        self._pg_screen = None
        self._pg_clock = None
        self._pg_inited = False
        self._pg_font = None
        self._last_rgb = None

        self.auto_plot_food_curve = getattr(env_config, "auto_plot_food_curve", False)
        self.food_curve_path = getattr(env_config, "food_curve_path", None)
        try:
            freq = int(getattr(env_config, "food_curve_update_every_episodes", 100))
        except Exception:
            freq = 100
        self.food_curve_update_every = max(1, int(freq))

        self.seed(int(getattr(env_config, "env_seed", 1)))

    @staticmethod
    def _build_factor_schedule(*, start: int, duration: int) -> Schedule:
        """Build linear [1 -> 0] annealing schedule after ``start``."""

        if duration <= 0:
            return constant_schedule(1.0)

        def _fn(t: int) -> float:
            t = int(t)
            if t <= start:
                return 1.0
            if t >= start + duration:
                return 0.0
            return 1.0 - (t - start) / float(duration)

        return Schedule(_fn)

    def reset(self, **kwargs):
        self._current_step = 0
        self.episode_count += 1
        self.direction = "right"
        self.last_food_steps = 0
        self.score = 0

        self.state = create_initial_state(self.width, self.height)
        if self.state.food is not None:
            self._prev_distance = (
                abs(self.state.head.x - self.state.food.x)
                + abs(self.state.head.y - self.state.food.y)
            )

        initial_frame = self._get_single_frame()
        if initial_frame.shape != (4, self.height, self.width) or initial_frame.dtype != np.uint8:
            raise ValueError(
                "初始帧形状/类型异常: "
                f"got {initial_frame.shape}, {initial_frame.dtype}, "
                f"expected {(4, self.height, self.width)}, uint8"
            )
        observation = self.frame_stacker.reset(initial_frame)
        info = {
            "episode_count": self.episode_count,
            "max_steps": self.max_episode_steps,
        }

        try:
            if self.render_enabled and str(self.render_mode) == "human":
                self.render()
        except Exception:
            pass
        return observation, info

    def step(self, action):
        if isinstance(action, (np.ndarray, list)):
            action = int(np.asarray(action).item())
        else:
            action = int(action)
        assert self.action_space.contains(action), f"动作{action}超出范围{self.action_space}"

        self._current_step += 1
        action_str = self.ACTION_MAP[action]
        new_dir = get_new_direction(self.direction, action_str)

        new_state, game_over, reason = snake_game_step(
            state=self.state,
            width=self.width,
            height=self.height,
            direction=self.direction,
            action=action_str,
            steps=self._current_step,
            score=self.score,
            last_food_steps=self.last_food_steps,
            max_starvation_steps=self.max_starvation_steps,
        )

        ate_food = (self.state.food is not None) and (new_state.food is None)
        prev_last_food_steps = self.last_food_steps

        if ate_food:
            new_food = generate_random_food(new_state, self.width, self.height)
            new_state = GameStateTuple(
                snake_body=new_state.snake_body,
                food=new_food,
                walls=new_state.walls,
            )
            self.last_food_steps = 0
            self.score += 1
        else:
            self.last_food_steps += 1

        terminated = bool(game_over)
        truncated = bool(self._current_step >= self.max_episode_steps)
        if truncated and not terminated:
            reason = "time_limit"

        reward = 0.0
        r_food = 0.0
        r_speed = 0.0
        r_shape = 0.0
        r_step = 0.0
        r_death = 0.0

        shape_factor = float(self._shape_factor_schedule(self.global_steps))
        speed_factor = float(self._speed_factor_schedule(self.global_steps))

        if ate_food:
            len_bonus = self.len_bonus_coef * float(np.sqrt(max(self.score, 1)))
            r_food = self.base_food_reward + len_bonus
            if self.speed_bonus_T > 0:
                speed_term = 1.0 - float(prev_last_food_steps) / float(self.speed_bonus_T)
                r_speed = (self.speed_bonus_c * speed_factor) * max(0.0, speed_term)
            reward += r_food + r_speed
            if new_state.food is not None:
                self._prev_distance = (
                    abs(new_state.head.x - new_state.food.x)
                    + abs(new_state.head.y - new_state.food.y)
                )

        if self.use_potential_shaping and not ate_food and not terminated:
            if self.state.food is not None and new_state.food is not None:
                curr_dist = (
                    abs(self.state.head.x - self.state.food.x)
                    + abs(self.state.head.y - self.state.food.y)
                )
                next_dist = (
                    abs(new_state.head.x - new_state.food.x)
                    + abs(new_state.head.y - new_state.food.y)
                )
                phi_s = -float(curr_dist)
                phi_sp = -float(next_dist)
                r_shape = (self.distance_coef * shape_factor) * (self.shape_gamma * phi_sp - phi_s)
                reward += r_shape
                self._prev_distance = next_dist
            elif new_state.food is not None:
                self._prev_distance = (
                    abs(new_state.head.x - new_state.food.x)
                    + abs(new_state.head.y - new_state.food.y)
                )

        if terminated:
            if reason == "hit_self":
                r_death = -2.0
            elif reason == "hit_wall":
                r_death = -1.5
            elif reason == "starvation":
                r_death = -1.0
            else:
                r_death = -1.0
            reward += r_death

        r_step = self.step_penalty
        reward += r_step

        self.state = new_state
        self.direction = new_dir

        new_frame = self._get_single_frame()
        observation = self.frame_stacker.append(new_frame)

        if terminated or truncated:
            self.episode_scores_history.append(self.score)
            if len(self.episode_scores_history) % self.food_curve_update_every == 0:
                if self.auto_plot_food_curve and self.food_curve_path:
                    try:
                        self.plot_food_curve(self.food_curve_path)
                    except Exception:
                        pass

        try:
            if self.render_enabled and str(self.render_mode) == "human":
                self.render()
        except Exception:
            pass

        info = {
            "current_step": self._current_step,
            "ate_food": ate_food,
            "reason": reason,
            "score": self.score,
            "is_success": False if (terminated or truncated) else True,
            "r_total": float(reward),
            "r_food": float(r_food),
            "r_speed": float(r_speed),
            "r_shape": float(r_shape),
            "r_step": float(r_step),
            "r_death": float(r_death),
            "shape_factor": float(shape_factor),
            "speed_factor": float(speed_factor),
        }

        self.global_steps += 1
        return observation, reward, terminated, truncated, info

    def get_single_frame(self):
        """Get latest 4-channel CHW frame (uint8 in [0, 255])."""

        grid = state_to_grid(
            self.width,
            self.height,
            self.state.snake_body,
            self.state.head,
            self.state.food,
            self.state.walls,
        )
        if grid.shape != (4, self.height, self.width):
            raise ValueError(
                f"state_to_grid 输出形状异常: got {grid.shape}, expected {(4, self.height, self.width)}"
            )
        return (grid * 255).astype(np.uint8)

    def _get_single_frame(self):
        # Keep legacy private helper name for compatibility.
        return self.get_single_frame()
