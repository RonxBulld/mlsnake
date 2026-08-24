"""Tests for reward shaping logic."""

from argparse import Namespace

import pytest

from mlsnake.env import RewardSettings
from mlsnake.env.reward_shaper import RewardShaper

# Base reward config uses the same values as the RewardedSettings dataclass
# defaults; individual tests override only the fields they exercise.
_BASE_REWARD = {
    "step_penalty": -0.003,
    "base_food_reward": 1.0,
    "len_bonus_coef": 0.04,
    "food_speed_bonus_c": 0.3,
    "food_speed_bonus_T": 50,
    "use_potential_shaping": True,
    "distance_coef": 0.02,
    "shape_gamma": 0.99,
}


def _config(**overrides) -> Namespace:
    cfg = dict(_BASE_REWARD)
    cfg.update(overrides)
    return Namespace(**cfg)


def _compute(shaper: RewardShaper, **overrides) -> dict[str, float]:
    kwargs = dict(
        ate_food=False,
        terminated=False,
        reason=None,
        score=0,
        prev_last_food_steps=0,
        curr_distance=None,
        next_distance=None,
        shape_factor=1.0,
        speed_factor=1.0,
    )
    kwargs.update(overrides)
    return shaper.compute_reward(**kwargs)


def _shaper(**cfg_overrides) -> RewardShaper:
    return RewardShaper(RewardSettings.from_source(_config(**cfg_overrides)))


def test_food_reward_with_length_bonus():
    """Food reward should include sublinear length bonus."""
    shaper = _shaper(food_speed_bonus_c=0.0, use_potential_shaping=False)
    result = _compute(shaper, ate_food=True, score=4, prev_last_food_steps=10)

    # base_food_reward + len_bonus_coef * sqrt(score)
    expected_food = 1.0 + 0.04 * 2.0
    assert abs(result["food"] - expected_food) < 1e-6
    assert result["speed"] == 0.0  # speed bonus disabled


def test_speed_bonus_calculation():
    """Speed bonus should reward faster food collection."""
    shaper = _shaper(
        step_penalty=0.0,
        len_bonus_coef=0.0,
        food_speed_bonus_c=0.5,
        use_potential_shaping=False,
    )

    # Ate food after 10 steps
    result = _compute(shaper, ate_food=True, score=1, prev_last_food_steps=10)

    # speed_term = 1.0 - 10/50 = 0.8
    # r_speed = 0.5 * 1.0 * 0.8 = 0.4
    assert abs(result["speed"] - 0.4) < 1e-6


def test_potential_shaping_closer_to_food():
    """Moving closer to food should give positive shaping reward."""
    shaper = _shaper(
        step_penalty=0.0,
        len_bonus_coef=0.0,
        food_speed_bonus_c=0.0,
        use_potential_shaping=True,
    )

    result = _compute(
        shaper,
        curr_distance=5.0,  # Was 5 steps away
        next_distance=4.0,  # Now 4 steps away
    )

    # phi_s = -5, phi_sp = -4
    # r_shape = 0.02 * (0.99 * (-4) - (-5)) = 0.02 * (1.04) ≈ 0.0208
    expected_shape = 0.02 * (0.99 * (-4.0) - (-5.0))
    assert abs(result["shape"] - expected_shape) < 1e-6


def test_death_penalties():
    """Different death reasons should have different penalties."""
    shaper = _shaper(
        step_penalty=0.0,
        len_bonus_coef=0.0,
        food_speed_bonus_c=0.0,
        use_potential_shaping=False,
    )

    # Hit self
    result_self = _compute(shaper, terminated=True, reason="hit_self")
    assert result_self["death"] == -2.0

    # Hit wall
    result_wall = _compute(shaper, terminated=True, reason="hit_wall")
    assert result_wall["death"] == -1.5

    # Starvation
    result_starv = _compute(shaper, terminated=True, reason="starvation")
    assert result_starv["death"] == -1.0


def test_annealing_factors():
    """Annealing factors should scale rewards appropriately."""
    shaper = _shaper(
        step_penalty=0.0,
        len_bonus_coef=0.0,
        food_speed_bonus_c=1.0,
        use_potential_shaping=True,
    )

    # With full factors
    result_full = _compute(
        shaper,
        ate_food=True,
        score=1,
        prev_last_food_steps=0,
        curr_distance=5.0,
        next_distance=4.0,
        shape_factor=1.0,
        speed_factor=1.0,
    )

    # With half factors
    result_half = _compute(
        shaper,
        ate_food=True,
        score=1,
        prev_last_food_steps=0,
        curr_distance=5.0,
        next_distance=4.0,
        shape_factor=0.5,
        speed_factor=0.5,
    )

    # Speed scales linearly with speed_factor; food length-bonus is unaffected.
    assert result_half["speed"] == pytest.approx(0.5 * result_full["speed"])
    assert result_half["food"] == pytest.approx(result_full["food"])


def test_finalize_episode_reward_applies_short_episode_penalty():
    shaper = _shaper(
        step_penalty=0.0,
        len_bonus_coef=0.0,
        food_speed_bonus_c=0.0,
        use_potential_shaping=False,
        short_ep_min_len=10,
        short_ep_penalty=-0.25,
        short_ep_from_steps=0,
        starvation_extra_penalty=0.0,
        starvation_extra_from_steps=0,
    )

    result = shaper.finalize_episode_reward(
        base_reward=1.0,
        ep_len=3,
        foods_this_ep=0,
        reason="hit_wall",
        global_step=100,
    )

    assert result.episode_short_penalty == pytest.approx(-0.25)
    assert result.final_total == pytest.approx(0.75)


def test_finalize_episode_reward_applies_starvation_penalty():
    shaper = _shaper(
        step_penalty=0.0,
        len_bonus_coef=0.0,
        food_speed_bonus_c=0.0,
        use_potential_shaping=False,
        short_ep_min_len=0,
        short_ep_penalty=0.0,
        short_ep_from_steps=0,
        starvation_extra_penalty=-0.5,
        starvation_extra_from_steps=0,
    )

    result = shaper.finalize_episode_reward(
        base_reward=1.0,
        ep_len=30,
        foods_this_ep=1,
        reason="starvation",
        global_step=100,
    )

    assert result.episode_starvation_penalty == pytest.approx(-0.5)
    assert result.final_total == pytest.approx(0.5)