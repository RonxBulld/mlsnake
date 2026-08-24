"""Reward and schedule helpers for ``TensorSnakeEnv``.

Keeping these tensor-only helpers outside the main env class keeps
``tensor_snake_env.py`` within the repo's file-size constraint while the env
still exposes the small wrapper methods expected by the plan.
"""

from __future__ import annotations

import torch

from mlsnake.env.settings import RewardSettings


def build_factor_schedule(*, start: int, duration: int):
    """Build a tensor-compatible linear ``[1 -> 0]`` annealing schedule."""

    def _fn(global_steps: int | torch.Tensor, *, batch_size: int, device: torch.device) -> torch.Tensor:
        # A zero/negative duration means "no annealing" in the CPU reference.
        if duration <= 0:
            return torch.ones((batch_size,), dtype=torch.float32, device=device)

        steps = torch.as_tensor(global_steps, dtype=torch.float32, device=device).reshape(-1)
        # The schedule accepts either one shared counter or one value per env.
        if steps.numel() == 1:
            steps = steps.expand(batch_size)
        elif steps.numel() != batch_size:
            raise ValueError(
                "global_steps shape mismatch: "
                f"expected 1 or {batch_size} values, got {steps.numel()}"
            )

        # Clamping the ratio makes values at/below `start` exactly 1.0 and
        # values past the annealing window exactly 0.0, so no where-clamp is needed.
        ratio = ((steps - float(start)) / float(duration)).clamp(min=0.0, max=1.0)
        return 1.0 - ratio

    return _fn


def _hunger_ramp(
    prev_last_food_steps_f: torch.Tensor,
    *,
    max_starvation_steps: float,
    start_ratio: float,
) -> torch.Tensor:
    """Linear hunger ramp in ``[0, 1]`` shared by the speed and shaping gates."""

    hunger_ratio = torch.clamp(
        prev_last_food_steps_f / float(max_starvation_steps),
        min=0.0,
        max=1.0,
    )
    return torch.clamp(
        (hunger_ratio - float(start_ratio)) / max(1e-8, 1.0 - float(start_ratio)),
        min=0.0,
        max=1.0,
    )


def compute_batched_rewards(
    *,
    reward_settings: RewardSettings,
    ate_food: torch.Tensor,
    terminated: torch.Tensor,
    hit_wall: torch.Tensor,
    hit_self: torch.Tensor,
    starvation: torch.Tensor,
    score: torch.Tensor,
    prev_last_food_steps: torch.Tensor,
    curr_distance: torch.Tensor,
    next_distance: torch.Tensor,
    has_curr_food: torch.Tensor,
    has_next_food: torch.Tensor,
    shape_factor: torch.Tensor,
    speed_factor: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute batched reward components to match the scalar reward engine."""

    cfg = reward_settings
    score_f = score.to(torch.float32)
    prev_last_food_steps_f = prev_last_food_steps.to(torch.float32)
    zeros = torch.zeros_like(score_f)
    r_step = torch.full_like(score_f, float(cfg.step_penalty))

    r_food = torch.where(
        ate_food,
        float(cfg.base_food_reward) + float(cfg.len_bonus_coef) * torch.sqrt(score_f.clamp_min(1.0)),
        zeros,
    )
    if int(cfg.food_speed_bonus_T) > 0:
        speed_term = 1.0 - prev_last_food_steps_f / float(cfg.food_speed_bonus_T)
        r_speed = torch.where(
            ate_food,
            (float(cfg.food_speed_bonus_c) * speed_factor)
            * torch.clamp(speed_term, min=0.0),
            zeros,
        )
        if (
            bool(cfg.use_hunger_gated_speed_bonus)
            and int(cfg.max_starvation_steps) > 0
            and float(cfg.speed_hunger_start_ratio) < 1.0
        ):
            ramp = _hunger_ramp(
                prev_last_food_steps_f,
                max_starvation_steps=float(cfg.max_starvation_steps),
                start_ratio=float(cfg.speed_hunger_start_ratio),
            )
            scaled = 1.0 - (1.0 - float(cfg.speed_hunger_min_scale)) * torch.pow(
                ramp,
                float(cfg.speed_hunger_power),
            )
            speed_multiplier = torch.clamp(
                scaled,
                min=float(cfg.speed_hunger_min_scale),
                max=1.0,
            )
            r_speed = r_speed * speed_multiplier
    else:
        r_speed = zeros

    if bool(cfg.use_potential_shaping):
        phi_s = -curr_distance.to(torch.float32)
        phi_sp = -next_distance.to(torch.float32)
        shape_base = (float(cfg.distance_coef) * shape_factor) * (
            float(cfg.shape_gamma) * phi_sp - phi_s
        )
        shape_mask = (~ate_food) & (~terminated) & has_curr_food & has_next_food
        r_shape = torch.where(shape_mask, shape_base, zeros)
        if (
            bool(cfg.use_hunger_shaping)
            and int(cfg.max_starvation_steps) > 0
            and float(cfg.hunger_shape_max_multiplier) > 1.0
            and float(cfg.hunger_shape_start_ratio) < 1.0
        ):
            ramp = _hunger_ramp(
                prev_last_food_steps_f,
                max_starvation_steps=float(cfg.max_starvation_steps),
                start_ratio=float(cfg.hunger_shape_start_ratio),
            )
            hunger_multiplier = 1.0 + ramp * (float(cfg.hunger_shape_max_multiplier) - 1.0)
            r_shape = r_shape * hunger_multiplier
    else:
        r_shape = zeros

    # Reasons are mutually exclusive: starvation implies no collision, and wall
    # vs self collisions cannot co-occur for a wall value grid.
    r_death = torch.zeros_like(score_f)
    r_death[hit_self] = -2.0
    r_death[hit_wall] = -1.5
    r_death[starvation] = -1.0
    other_terminated = terminated & (~hit_self) & (~hit_wall) & (~starvation)
    r_death[other_terminated] = -1.0

    total = r_food + r_speed + r_shape + r_step + r_death
    return {
        "total": total.to(torch.float32),
        "food": r_food.to(torch.float32),
        "speed": r_speed.to(torch.float32),
        "shape": r_shape.to(torch.float32),
        "step": r_step.to(torch.float32),
        "death": r_death.to(torch.float32),
    }


def finalize_batched_rewards(
    *,
    reward_settings: RewardSettings,
    rewards: torch.Tensor,
    episode_ends: torch.Tensor,
    starvation: torch.Tensor,
    ep_lengths: torch.Tensor,
    ep_foods: torch.Tensor,
    global_step: int,
) -> dict[str, torch.Tensor]:
    """Apply episode-end reward adjustments using the same contract as CPU."""

    gs = int(global_step)
    final_total = rewards
    short_penalty = torch.zeros_like(rewards)
    starvation_penalty = torch.zeros_like(rewards)

    if (
        int(reward_settings.short_ep_min_len) > 0
        and float(reward_settings.short_ep_penalty) != 0.0
        and gs >= int(reward_settings.short_ep_from_steps)
    ):
        short_mask = episode_ends & (ep_lengths < int(reward_settings.short_ep_min_len)) & (ep_foods <= 0)
        short_penalty = torch.where(
            short_mask,
            torch.full_like(rewards, float(reward_settings.short_ep_penalty)),
            short_penalty,
        )
        final_total = final_total + short_penalty

    if (
        float(reward_settings.starvation_extra_penalty) != 0.0
        and gs >= int(reward_settings.starvation_extra_from_steps)
    ):
        starvation_mask = episode_ends & starvation
        starvation_penalty = torch.where(
            starvation_mask,
            torch.full_like(rewards, float(reward_settings.starvation_extra_penalty)),
            starvation_penalty,
        )
        final_total = final_total + starvation_penalty

    return {
        "final_total": final_total.to(torch.float32),
        "episode_short_penalty": short_penalty.to(torch.float32),
        "episode_starvation_penalty": starvation_penalty.to(torch.float32),
    }
