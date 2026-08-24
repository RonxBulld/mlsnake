"""Reward shaping logic extracted for clarity and testability."""

from __future__ import annotations

from mlsnake.reward import RewardBreakdown, RewardContext, compute_reward_breakdown, finalize_reward_breakdown

from .settings import RewardSettings


class RewardShaper:
    """Compute step and episode-end rewards from a shared reward contract."""

    def __init__(self, config: RewardSettings):
        self.config = config

    def compute_reward(
        self,
        *,
        ate_food: bool,
        terminated: bool,
        reason: str | None,
        score: int,
        prev_last_food_steps: int,
        curr_distance: float | None,
        next_distance: float | None,
        shape_factor: float,
        speed_factor: float,
    ) -> dict[str, float]:
        """Compute step-local reward components only."""

        ctx = RewardContext(
            ate_food=bool(ate_food),
            terminated=bool(terminated),
            reason=reason,
            score=int(score),
            prev_last_food_steps=int(prev_last_food_steps),
            curr_distance=curr_distance,
            next_distance=next_distance,
            shape_factor=float(shape_factor),
            speed_factor=float(speed_factor),
        )
        breakdown = compute_reward_breakdown(self.config, ctx=ctx)
        return {
            "total": float(breakdown.total),
            "food": float(breakdown.food),
            "speed": float(breakdown.speed),
            "shape": float(breakdown.shape),
            "step": float(breakdown.step),
            "death": float(breakdown.death),
        }

    def finalize_episode_reward(
        self,
        *,
        base_reward: float,
        ep_len: int,
        foods_this_ep: int,
        reason: str | None,
        global_step: int,
    ) -> RewardBreakdown:
        """Apply episode-end penalties using the shared reward contract."""

        breakdown = RewardBreakdown(
            total=float(base_reward),
            food=0.0,
            speed=0.0,
            shape=0.0,
            step=0.0,
            death=0.0,
        )
        ctx = RewardContext(
            ate_food=False,
            terminated=True,
            reason=reason,
            score=0,
            prev_last_food_steps=0,
            curr_distance=None,
            next_distance=None,
            shape_factor=0.0,
            speed_factor=0.0,
            ep_len=int(ep_len),
            foods_this_ep=int(foods_this_ep),
            global_step=int(global_step),
        )
        return finalize_reward_breakdown(self.config, ctx=ctx, breakdown=breakdown)
