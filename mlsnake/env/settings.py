"""Environment-local typed settings objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


def _section_or_self(source: Any, name: str) -> Any:
    return getattr(source, name, source)


@dataclass(frozen=True)
class RewardSettings:
    """Reward-only settings consumed by reward computation."""

    step_penalty: float = -0.003
    base_food_reward: float = 1.0
    len_bonus_coef: float = 0.04
    max_starvation_steps: int = 200
    food_speed_bonus_c: float = 0.3
    food_speed_bonus_T: int = 50
    use_potential_shaping: bool = True
    distance_coef: float = 0.02
    shape_gamma: float = 0.99
    use_hunger_shaping: bool = False
    hunger_shape_start_ratio: float = 0.70
    hunger_shape_max_multiplier: float = 2.0
    use_hunger_gated_speed_bonus: bool = False
    speed_hunger_start_ratio: float = 0.60
    speed_hunger_min_scale: float = 0.40
    speed_hunger_power: float = 2.0
    shape_anneal_from_steps: int = 100_000
    shape_anneal_duration_steps: int = 400_000
    speed_anneal_from_steps: int = 100_000
    speed_anneal_duration_steps: int = 400_000
    short_ep_min_len: int = 0
    short_ep_penalty: float = 0.0
    short_ep_from_steps: int = 0
    starvation_extra_penalty: float = 0.0
    starvation_extra_from_steps: int = 0

    @classmethod
    def from_source(cls, source: Any, env_source: Any | None = None) -> "RewardSettings":
        """Build reward settings from a section object or flat attr object."""

        reward_cfg = _section_or_self(source, "reward")
        agent_cfg = _section_or_self(source, "agent")
        env_cfg = _section_or_self(source if env_source is None else env_source, "env")

        def _fallback(name: str, default: object, cast: Callable[[object], object]) -> object:
            if hasattr(reward_cfg, name):
                return cast(getattr(reward_cfg, name))
            return cast(getattr(agent_cfg, name, default))

        return cls(
            step_penalty=float(getattr(reward_cfg, "step_penalty", -0.003)),
            base_food_reward=float(getattr(reward_cfg, "base_food_reward", 1.0)),
            len_bonus_coef=float(getattr(reward_cfg, "len_bonus_coef", 0.04)),
            max_starvation_steps=int(getattr(env_cfg, "max_starvation_steps", 200)),
            food_speed_bonus_c=float(getattr(reward_cfg, "food_speed_bonus_c", 0.3)),
            food_speed_bonus_T=int(getattr(reward_cfg, "food_speed_bonus_T", 50)),
            use_potential_shaping=bool(getattr(reward_cfg, "use_potential_shaping", True)),
            distance_coef=float(getattr(reward_cfg, "distance_coef", 0.02)),
            shape_gamma=float(getattr(reward_cfg, "shape_gamma", 0.99)),
            use_hunger_shaping=bool(getattr(reward_cfg, "use_hunger_shaping", False)),
            hunger_shape_start_ratio=float(
                getattr(reward_cfg, "hunger_shape_start_ratio", 0.70)
            ),
            hunger_shape_max_multiplier=float(
                getattr(reward_cfg, "hunger_shape_max_multiplier", 2.0)
            ),
            use_hunger_gated_speed_bonus=bool(
                getattr(reward_cfg, "use_hunger_gated_speed_bonus", False)
            ),
            speed_hunger_start_ratio=float(
                getattr(reward_cfg, "speed_hunger_start_ratio", 0.60)
            ),
            speed_hunger_min_scale=float(
                getattr(reward_cfg, "speed_hunger_min_scale", 0.40)
            ),
            speed_hunger_power=float(
                getattr(reward_cfg, "speed_hunger_power", 2.0)
            ),
            shape_anneal_from_steps=int(
                getattr(reward_cfg, "shape_anneal_from_steps", 100_000)
            ),
            shape_anneal_duration_steps=int(
                getattr(reward_cfg, "shape_anneal_duration_steps", 400_000)
            ),
            speed_anneal_from_steps=int(
                getattr(reward_cfg, "speed_anneal_from_steps", 100_000)
            ),
            speed_anneal_duration_steps=int(
                getattr(reward_cfg, "speed_anneal_duration_steps", 400_000)
            ),
            short_ep_min_len=_fallback("short_ep_min_len", 0, int),
            short_ep_penalty=_fallback("short_ep_penalty", 0.0, float),
            short_ep_from_steps=_fallback("short_ep_from_steps", 0, int),
            starvation_extra_penalty=_fallback("starvation_extra_penalty", 0.0, float),
            starvation_extra_from_steps=_fallback("starvation_extra_from_steps", 0, int),
        )


@dataclass(frozen=True)
class SnakeEnvSettings:
    """Environment contract and rendering settings consumed by `SnakeEnv`."""

    width: int = 10
    height: int = 10
    env_seed: int = 1
    max_episode_steps: int = 500
    frame_stack: int = 4
    render: bool = False
    render_mode: str = "human"
    fps: int = 30
    render_cell: int = 32
    render_tensor_panel: bool = False
    render_tensor_show_values: bool = True
    auto_plot_food_curve: bool = False
    food_curve_path: str | None = None
    food_curve_update_every_episodes: int = 100
    max_starvation_steps: int = 200
    reward: RewardSettings = RewardSettings()

    @classmethod
    def from_sources(
        cls,
        env_source: Any,
        reward_source: Any | None = None,
    ) -> "SnakeEnvSettings":
        """Build env settings from app-layer sections or legacy flat attrs."""

        env_cfg = _section_or_self(env_source, "env")
        reward_settings = RewardSettings.from_source(
            env_source if reward_source is None else reward_source,
            env_source,
        )
        return cls(
            width=int(getattr(env_cfg, "width", 10)),
            height=int(getattr(env_cfg, "height", 10)),
            env_seed=int(getattr(env_cfg, "env_seed", 1)),
            max_episode_steps=int(getattr(env_cfg, "max_episode_steps", 500)),
            frame_stack=int(getattr(env_cfg, "frame_stack", 4)),
            render=bool(getattr(env_cfg, "render", False)),
            render_mode=str(getattr(env_cfg, "render_mode", "human")),
            fps=int(getattr(env_cfg, "fps", 30)),
            render_cell=int(getattr(env_cfg, "render_cell", 32)),
            render_tensor_panel=bool(getattr(env_cfg, "render_tensor_panel", False)),
            render_tensor_show_values=bool(
                getattr(env_cfg, "render_tensor_show_values", True)
            ),
            auto_plot_food_curve=bool(getattr(env_cfg, "auto_plot_food_curve", False)),
            food_curve_path=getattr(env_cfg, "food_curve_path", None),
            food_curve_update_every_episodes=int(
                getattr(env_cfg, "food_curve_update_every_episodes", 100)
            ),
            max_starvation_steps=int(getattr(env_cfg, "max_starvation_steps", 200)),
            reward=reward_settings,
        )


__all__ = ["RewardSettings", "SnakeEnvSettings"]
