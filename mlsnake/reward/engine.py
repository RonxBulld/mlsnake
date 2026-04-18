"""Unified scalar reward engine shared by environment and runners."""

from __future__ import annotations

import numpy as np

from mlsnake.env.settings import RewardSettings
from mlsnake.reward.contracts import RewardBreakdown, RewardContext


def _hunger_shape_multiplier(config: RewardSettings, prev_last_food_steps: int) -> float:
    """Scale distance shaping only when hunger is close to starvation."""

    if not bool(config.use_hunger_shaping):
        return 1.0
    if int(config.max_starvation_steps) <= 0:
        return 1.0
    max_multiplier = float(config.hunger_shape_max_multiplier)
    if max_multiplier <= 1.0:
        return 1.0
    start_ratio = float(config.hunger_shape_start_ratio)
    if start_ratio >= 1.0:
        return 1.0

    hunger_ratio = float(prev_last_food_steps) / float(config.max_starvation_steps)
    hunger_ratio = max(0.0, min(1.0, hunger_ratio))
    if hunger_ratio <= start_ratio:
        return 1.0

    ramp = (hunger_ratio - start_ratio) / max(1e-8, 1.0 - start_ratio)
    ramp = max(0.0, min(1.0, ramp))
    return 1.0 + ramp * (max_multiplier - 1.0)


def _hunger_gated_speed_multiplier(config: RewardSettings, prev_last_food_steps: int) -> float:
    """Reduce the food speed bonus once hunger enters the risk zone."""

    if not bool(config.use_hunger_gated_speed_bonus):
        return 1.0
    if int(config.max_starvation_steps) <= 0:
        return 1.0

    start_ratio = float(config.speed_hunger_start_ratio)
    min_scale = float(config.speed_hunger_min_scale)
    power = float(config.speed_hunger_power)
    if start_ratio >= 1.0:
        return 1.0

    hunger_ratio = float(prev_last_food_steps) / float(config.max_starvation_steps)
    hunger_ratio = max(0.0, min(1.0, hunger_ratio))
    if hunger_ratio <= start_ratio:
        return 1.0

    ramp = (hunger_ratio - start_ratio) / max(1e-8, 1.0 - start_ratio)
    ramp = max(0.0, min(1.0, ramp))
    scaled = 1.0 - (1.0 - min_scale) * (ramp**power)
    return max(min_scale, min(1.0, scaled))


def compute_reward_breakdown(
    config: RewardSettings,
    *,
    ctx: RewardContext,
) -> RewardBreakdown:
    """Compute step-local reward components with no episode-end adjustments."""

    r_food = 0.0
    r_speed = 0.0
    r_shape = 0.0
    r_step = float(config.step_penalty)
    r_death = 0.0

    if bool(ctx.ate_food):
        len_bonus = float(config.len_bonus_coef) * float(np.sqrt(max(int(ctx.score), 1)))
        r_food = float(config.base_food_reward) + len_bonus

        if int(config.food_speed_bonus_T) > 0:
            speed_term = 1.0 - float(ctx.prev_last_food_steps) / float(config.food_speed_bonus_T)
            speed_multiplier = _hunger_gated_speed_multiplier(
                config,
                int(ctx.prev_last_food_steps),
            )
            r_speed = (
                (float(config.food_speed_bonus_c) * float(ctx.speed_factor))
                * max(0.0, speed_term)
                * speed_multiplier
            )

    if bool(config.use_potential_shaping) and (not bool(ctx.ate_food)) and (not bool(ctx.terminated)):
        if ctx.curr_distance is not None and ctx.next_distance is not None:
            phi_s = -float(ctx.curr_distance)
            phi_sp = -float(ctx.next_distance)
            hunger_multiplier = _hunger_shape_multiplier(
                config,
                int(ctx.prev_last_food_steps),
            )
            r_shape = hunger_multiplier * (float(config.distance_coef) * float(ctx.shape_factor)) * (
                float(config.shape_gamma) * phi_sp - phi_s
            )

    if bool(ctx.terminated):
        if ctx.reason == "hit_self":
            r_death = -2.0
        elif ctx.reason == "hit_wall":
            r_death = -1.5
        elif ctx.reason == "starvation":
            r_death = -1.0
        else:
            r_death = -1.0

    total = r_food + r_speed + r_shape + r_step + r_death
    return RewardBreakdown(
        total=float(total),
        food=float(r_food),
        speed=float(r_speed),
        shape=float(r_shape),
        step=float(r_step),
        death=float(r_death),
    )


def finalize_reward_breakdown(
    config: RewardSettings,
    *,
    ctx: RewardContext,
    breakdown: RewardBreakdown,
) -> RewardBreakdown:
    """Apply episode-end adjustments in one place for all execution paths."""

    short_penalty = 0.0
    starvation_penalty = 0.0

    if (
        int(config.short_ep_min_len) > 0
        and float(config.short_ep_penalty) != 0.0
        and int(ctx.global_step) >= int(config.short_ep_from_steps)
        and int(ctx.ep_len) < int(config.short_ep_min_len)
        and int(ctx.foods_this_ep) <= 0
    ):
        short_penalty = float(config.short_ep_penalty)

    if (
        float(config.starvation_extra_penalty) != 0.0
        and int(ctx.global_step) >= int(config.starvation_extra_from_steps)
        and ctx.reason == "starvation"
    ):
        starvation_penalty = float(config.starvation_extra_penalty)

    return RewardBreakdown(
        total=float(breakdown.total),
        food=float(breakdown.food),
        speed=float(breakdown.speed),
        shape=float(breakdown.shape),
        step=float(breakdown.step),
        death=float(breakdown.death),
        episode_short_penalty=float(short_penalty),
        episode_starvation_penalty=float(starvation_penalty),
    )
