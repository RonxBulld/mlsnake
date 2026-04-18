"""Core Gym environment for Snake (step/reset + reward shaping)."""

from __future__ import annotations

from typing import Callable

import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box, Discrete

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
from .reward_shaper import RewardShaper
from .settings import SnakeEnvSettings
from .stats_mixin import SnakeStatsMixin


class SnakeEnv(SnakeStatsMixin, SnakeRenderMixin, gym.Env):
    """Gymnasium-compatible Snake environment (without Xuance dependency)."""

    ACTION_MAP = {0: "left", 1: "straight", 2: "right"}

    def __init__(self, env_config: SnakeEnvSettings):
        super().__init__()

        self.config = env_config
        self.env_config = env_config
        reward_config = env_config.reward

        self.width = int(self.env_config.width)
        self.height = int(self.env_config.height)
        self.max_episode_steps = int(self.env_config.max_episode_steps)
        raw_frame_stack = int(self.env_config.frame_stack)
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

        self.reward_shaper = RewardShaper(reward_config)
        reward_cfg = reward_config
        self.shape_anneal_from = int(reward_cfg.shape_anneal_from_steps)
        self.shape_anneal_duration = int(reward_cfg.shape_anneal_duration_steps)
        self.speed_anneal_from = int(reward_cfg.speed_anneal_from_steps)
        self.speed_anneal_duration = int(reward_cfg.speed_anneal_duration_steps)
        self.max_starvation_steps = int(self.env_config.max_starvation_steps)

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

        self.render_enabled = bool(self.env_config.render)
        self.render_mode = str(self.env_config.render_mode)
        self.render_fps = int(self.env_config.fps)
        self._render_cell = int(self.env_config.render_cell)
        self.render_tensor_panel = bool(self.env_config.render_tensor_panel)
        self.render_tensor_show_values = bool(self.env_config.render_tensor_show_values)

        self._pg = None
        self._pg_screen = None
        self._pg_clock = None
        self._pg_inited = False
        self._pg_font = None
        self._last_rgb = None

        self.auto_plot_food_curve = bool(self.env_config.auto_plot_food_curve)
        self.food_curve_path = self.env_config.food_curve_path
        self.food_curve_update_every = max(1, int(self.env_config.food_curve_update_every_episodes))

        self.seed(int(self.env_config.env_seed))

    @staticmethod
    def _build_factor_schedule(*, start: int, duration: int) -> Callable[[int], float]:
        """Build linear [1 -> 0] annealing schedule after ``start``."""

        if duration <= 0:
            return lambda _t: 1.0

        def _fn(t: int) -> float:
            t = int(t)
            if t <= start:
                return 1.0
            if t >= start + duration:
                return 0.0
            return 1.0 - (t - start) / float(duration)

        return _fn

    @staticmethod
    def _food_distance(state: GameStateTuple | None) -> int | None:
        """Return Manhattan distance from head to food when food exists."""

        if state is None or state.food is None:
            return None
        return int(abs(state.head.x - state.food.x) + abs(state.head.y - state.food.y))

    def action_safety_info(self) -> dict[str, np.ndarray | float]:
        """Return one-step safety and food-distance deltas for all relative actions."""

        curr_distance = self._food_distance(self.state)
        safe_mask = np.ones((3,), dtype=bool)
        distance_delta = np.zeros((3,), dtype=np.float32)

        for action_id, action_str in self.ACTION_MAP.items():
            step_result = snake_game_step(
                state=self.state,
                width=self.width,
                height=self.height,
                direction=self.direction,
                action=action_str,
                steps=int(self._current_step) + 1,
                score=int(self.score),
                last_food_steps=int(self.last_food_steps),
                max_starvation_steps=int(self.max_starvation_steps),
            )
            unsafe = bool(step_result.game_over) and str(step_result.reason) in {"hit_wall", "hit_self"}
            safe_mask[action_id] = not unsafe

            if unsafe or curr_distance is None:
                continue

            next_distance = self._food_distance(step_result.state)
            if step_result.state.food is None:
                next_distance = 0
            if next_distance is None:
                continue
            distance_delta[action_id] = float(curr_distance - next_distance)

        hunger_ratio = 0.0
        if int(self.max_starvation_steps) > 0:
            hunger_ratio = float(self.last_food_steps) / float(self.max_starvation_steps)
            hunger_ratio = max(0.0, min(1.0, hunger_ratio))

        return {
            "safe_mask": safe_mask,
            "distance_delta": distance_delta,
            "hunger_ratio": float(hunger_ratio),
        }

    def reset(self, **kwargs):
        self._current_step = 0
        self.episode_count += 1
        self.direction = "right"
        self.last_food_steps = 0
        self.score = 0

        self.state = create_initial_state(self.width, self.height)
        self._prev_distance = self._food_distance(self.state)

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

        step_result = snake_game_step(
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
        new_state = step_result.state
        game_over = step_result.game_over
        reason = step_result.reason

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

        shape_factor = float(self._shape_factor_schedule(self.global_steps))
        speed_factor = float(self._speed_factor_schedule(self.global_steps))
        curr_distance = self._food_distance(self.state)
        next_distance = self._food_distance(new_state)
        reward_parts = self.reward_shaper.compute_reward(
            ate_food=ate_food,
            terminated=terminated,
            reason=reason,
            score=self.score,
            prev_last_food_steps=prev_last_food_steps,
            curr_distance=curr_distance,
            next_distance=next_distance,
            shape_factor=shape_factor,
            speed_factor=speed_factor,
        )
        reward = float(reward_parts["total"])
        r_food = float(reward_parts["food"])
        r_speed = float(reward_parts["speed"])
        r_shape = float(reward_parts["shape"])
        r_step = float(reward_parts["step"])
        r_death = float(reward_parts["death"])
        breakdown = self.reward_shaper.finalize_episode_reward(
            base_reward=float(reward),
            ep_len=int(self._current_step),
            foods_this_ep=int(self.score),
            reason=reason,
            global_step=int(self.global_steps),
        ) if (terminated or truncated) else None
        if breakdown is not None:
            reward = float(breakdown.final_total)

        self.state = new_state
        self.direction = new_dir
        self._prev_distance = next_distance
        next_safety_info = self.action_safety_info()

        new_frame = self._get_single_frame()
        observation = self.frame_stacker.append(new_frame)

        if terminated or truncated:
            self.episode_scores_history.append(self.score)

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
            "prev_last_food_steps": int(prev_last_food_steps),
            "hunger_ratio": (
                max(0.0, min(1.0, float(prev_last_food_steps) / float(self.max_starvation_steps)))
                if int(self.max_starvation_steps) > 0
                else 0.0
            ),
            "next_safe_mask": np.asarray(
                next_safety_info["safe_mask"],
                dtype=bool,
            ).copy(),
            "next_hunger_ratio": float(next_safety_info["hunger_ratio"]),
            "next_state_meta_valid": True,
            "is_success": False if (terminated or truncated) else True,
            "r_total": float(reward),
            "r_food": float(r_food),
            "r_speed": float(r_speed),
            "r_shape": float(r_shape),
            "r_step": float(r_step),
            "r_death": float(r_death),
            "r_short": float(breakdown.episode_short_penalty) if breakdown is not None else 0.0,
            "r_starvation_extra": float(breakdown.episode_starvation_penalty) if breakdown is not None else 0.0,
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
