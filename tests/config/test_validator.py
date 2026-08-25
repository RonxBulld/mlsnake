"""Tests for configuration validation."""

import pytest

from mlsnake.config.validator import (
    ensure_valid_config,
    validate_config,
    validate_replay_stamping_capacity,
)


def test_valid_config_passes():
    """Valid configuration should produce no errors."""
    config = {
        "frame_stack": 4,
        "buffer_size": 50000,
        "batch_size": 256,
        "start_training": 10000,
        "use_potential_shaping": True,
        "shape_anneal_duration_steps": 100000,
        "food_speed_bonus_c": 0.5,
        "speed_anneal_duration_steps": 100000,
        "PER_alpha": 0.6,
        "PER_beta0": 0.4,
        "gamma": 0.99,
        "start_greedy": 1.0,
        "end_greedy": 0.05,
        "learning_rate": 0.0001,
        "target_update_type": "soft",
        "target_tau": 0.003,
        "recency_bias": 0.2,
        "recency_power": 1.0,
        "use_safety_aware_epsilon": True,
        "safety_epsilon_trigger_rate": 0.08,
        "safety_epsilon_boost": 0.10,
        "safety_epsilon_max": 0.14,
        "safety_epsilon_ema_alpha": 0.15,
        "width": 10,
        "height": 10,
    }
    errors = validate_config(config)
    assert len(errors) == 0, f"Expected no errors, got: {errors}"


def test_invalid_frame_stack():
    """frame_stack < 1 should produce error."""
    config = {"frame_stack": 0}
    errors = validate_config(config)
    assert any("frame_stack" in e for e in errors)


def test_buffer_smaller_than_batch():
    """buffer_size < batch_size should produce error."""
    config = {"buffer_size": 100, "batch_size": 256}
    errors = validate_config(config)
    assert any("buffer_size" in e and "batch_size" in e for e in errors)


def test_potential_shaping_without_annealing():
    """Potential shaping enabled without annealing duration should warn."""
    config = {
        "use_potential_shaping": True,
        "shape_anneal_duration_steps": 0,
    }
    errors = validate_config(config)
    assert any("potential_shaping" in e for e in errors)


def test_invalid_per_alpha():
    """PER_alpha outside [0, 1] should produce error."""
    config = {"PER_alpha": 1.5}
    errors = validate_config(config)
    assert any("PER_alpha" in e for e in errors)


def test_invalid_gamma():
    """gamma outside (0, 1] should produce error."""
    config = {"gamma": 1.5}
    errors = validate_config(config)
    assert any("gamma" in e for e in errors)


def test_epsilon_greedy_inverted():
    """start_greedy < end_greedy should produce error."""
    config = {"start_greedy": 0.05, "end_greedy": 1.0}
    errors = validate_config(config)
    assert any("start_greedy" in e and "end_greedy" in e for e in errors)


def test_invalid_target_update_type():
    """Invalid target_update_type should produce error."""
    config = {"target_update_type": "invalid"}
    errors = validate_config(config)
    assert any("target_update_type" in e for e in errors)


def test_small_grid_dimensions():
    """Grid dimensions < 3 should produce error."""
    config = {"width": 2, "height": 2}
    errors = validate_config(config)
    assert any("width" in e and "height" in e for e in errors)


def test_ensure_valid_config_raises_grouped_error():
    """Entry-point validation should fail fast with a grouped message."""
    with pytest.raises(ValueError, match="Invalid training config"):
        ensure_valid_config({"frame_stack": 0, "learning_rate": 0})


def test_invalid_hunger_gated_speed_bonus_settings() -> None:
    """Hunger-gated speed bonus fields should validate as a coherent group."""

    errors = validate_config(
        {
            "use_hunger_gated_speed_bonus": True,
            "speed_hunger_start_ratio": 1.0,
            "speed_hunger_min_scale": -0.1,
            "speed_hunger_power": 0.5,
        }
    )

    assert any("speed_hunger_start_ratio" in e for e in errors)
    assert any("speed_hunger_min_scale" in e for e in errors)
    assert any("speed_hunger_power" in e for e in errors)


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"safety_epsilon_trigger_rate": 1.0}, "safety_epsilon_trigger_rate"),
        ({"safety_epsilon_boost": -0.1}, "safety_epsilon_boost"),
        ({"safety_epsilon_max": 0.01, "end_greedy": 0.05}, "safety_epsilon_max"),
        ({"safety_epsilon_ema_alpha": 0.0}, "safety_epsilon_ema_alpha"),
    ],
)
def test_invalid_safety_aware_epsilon_settings(
    overrides: dict[str, float],
    expected_fragment: str,
) -> None:
    base = {
        "frame_stack": 4,
        "buffer_size": 50000,
        "batch_size": 256,
        "start_training": 10000,
        "use_potential_shaping": True,
        "shape_anneal_duration_steps": 100000,
        "food_speed_bonus_c": 0.5,
        "speed_anneal_duration_steps": 100000,
        "PER_alpha": 0.6,
        "PER_beta0": 0.4,
        "gamma": 0.99,
        "start_greedy": 1.0,
        "end_greedy": 0.05,
        "learning_rate": 0.0001,
        "target_update_type": "soft",
        "target_tau": 0.003,
        "width": 10,
        "height": 10,
    }

    errors = validate_config({**base, **overrides})
    assert any(expected_fragment in err for err in errors)


def test_actions_mask_and_safety_aware_epsilon_are_mutually_exclusive() -> None:
    errors = validate_config(
        {
            "use_actions_mask": True,
            "use_safety_aware_epsilon": True,
        }
    )

    assert any("use_actions_mask" in err and "use_safety_aware_epsilon" in err for err in errors)


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"episode_outcome_replay_fraction": 1.1}, "episode_outcome_replay_fraction"),
        ({"episode_outcome_hit_wall_share": -0.1}, "episode_outcome_hit_wall_share"),
        ({"episode_outcome_hit_self_share": -0.1}, "episode_outcome_hit_self_share"),
        ({"episode_outcome_starvation_share": -0.1}, "episode_outcome_starvation_share"),
        ({"episode_outcome_min_bucket_size": 0}, "episode_outcome_min_bucket_size"),
    ],
)
def test_invalid_episode_outcome_replay_settings(
    overrides: dict[str, float | int],
    expected_fragment: str,
) -> None:
    base = {
        "frame_stack": 4,
        "buffer_size": 50000,
        "batch_size": 256,
        "start_training": 10000,
        "use_potential_shaping": True,
        "shape_anneal_duration_steps": 100000,
        "food_speed_bonus_c": 0.5,
        "speed_anneal_duration_steps": 100000,
        "PER_alpha": 0.6,
        "PER_beta0": 0.4,
        "gamma": 0.99,
        "start_greedy": 1.0,
        "end_greedy": 0.05,
        "learning_rate": 0.0001,
        "target_update_type": "soft",
        "target_tau": 0.003,
        "width": 10,
        "height": 10,
    }

    errors = validate_config({**base, **overrides})
    assert any(expected_fragment in err for err in errors)


def test_episode_outcome_replay_requires_positive_share_mass_when_enabled() -> None:
    errors = validate_config(
        {
            "use_episode_outcome_stratified_replay": True,
            "episode_outcome_hit_wall_share": 0.0,
            "episode_outcome_hit_self_share": 0.0,
            "episode_outcome_starvation_share": 0.0,
        }
    )

    assert any("share" in err or "shares" in err for err in errors)


def test_buffer_too_small_for_episode_stamping_when_features_enabled() -> None:
    errors = validate_replay_stamping_capacity(
        {
            "buffer_size": 1000,
            "num_envs": 256,
            "max_episode_steps": 500,
            "use_episode_outcome_stratified_replay": True,
        }
    )

    assert any("buffer_size" in err and "num_envs" in err for err in errors)


def test_buffer_capacity_not_policed_when_stamping_disabled() -> None:
    errors = validate_replay_stamping_capacity(
        {
            "buffer_size": 1000,
            "num_envs": 256,
            "max_episode_steps": 500,
        }
    )

    assert not any("num_envs * max_episode_steps" in err for err in errors)


def test_buffer_capacity_ok_when_large_enough_for_fleet() -> None:
    errors = validate_replay_stamping_capacity(
        {
            "buffer_size": 200000,
            "num_envs": 256,
            "max_episode_steps": 500,
            "use_failure_mode_aux_head": True,
        }
    )

    assert len(errors) == 0


def test_episode_outcome_replay_requires_nstep_one() -> None:
    errors = validate_config(
        {
            "use_episode_outcome_stratified_replay": True,
            "episode_outcome_hit_wall_share": 0.3,
            "episode_outcome_hit_self_share": 0.4,
            "episode_outcome_starvation_share": 0.3,
            "n_step": 3,
        }
    )

    assert any("n_step" in err for err in errors)


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"near_miss_replay_fraction": 1.1}, "near_miss_replay_fraction"),
        ({"near_miss_gap_threshold": -0.1}, "near_miss_gap_threshold"),
        ({"near_miss_hunger_threshold": 1.1}, "near_miss_hunger_threshold"),
        ({"food_survival_aux_loss_weight": -0.1}, "food_survival_aux_loss_weight"),
        ({"food_survival_aux_start_step": -1}, "food_survival_aux_start_step"),
        ({"food_within_k_steps": 0}, "food_within_k_steps"),
        ({"survival_horizon_steps": 0}, "survival_horizon_steps"),
    ],
)
def test_invalid_stage14_aux_and_near_miss_settings(
    overrides: dict[str, float | int],
    expected_fragment: str,
) -> None:
    errors = validate_config(overrides)
    assert any(expected_fragment in err for err in errors)


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"mask_apply_prob_start": -0.1}, "mask_apply_prob_start"),
        ({"mask_apply_prob_end": 1.1}, "mask_apply_prob_end"),
        (
            {"mask_schedule_start_step": 5000, "mask_schedule_end_step": 1000},
            "mask_schedule_end_step",
        ),
    ],
)
def test_invalid_mask_curriculum_settings(
    overrides: dict[str, float | int],
    expected_fragment: str,
) -> None:
    base = {
        "frame_stack": 4,
        "buffer_size": 50000,
        "batch_size": 256,
        "start_training": 10000,
        "use_potential_shaping": True,
        "shape_anneal_duration_steps": 100000,
        "food_speed_bonus_c": 0.5,
        "speed_anneal_duration_steps": 100000,
        "PER_alpha": 0.6,
        "PER_beta0": 0.4,
        "gamma": 0.99,
        "start_greedy": 1.0,
        "end_greedy": 0.05,
        "learning_rate": 0.0001,
        "target_update_type": "soft",
        "target_tau": 0.003,
        "width": 10,
        "height": 10,
    }

    errors = validate_config({**base, **overrides})
    assert any(expected_fragment in err for err in errors)


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"hunger_priority_start_ratio": 1.0}, "hunger_priority_start_ratio"),
        ({"hunger_priority_max_scale": 0.9}, "hunger_priority_max_scale"),
        ({"starvation_priority_scale": 0.9}, "starvation_priority_scale"),
    ],
)
def test_invalid_hunger_priority_settings(
    overrides: dict[str, float],
    expected_fragment: str,
) -> None:
    base = {
        "frame_stack": 4,
        "buffer_size": 50000,
        "batch_size": 256,
        "start_training": 10000,
        "use_potential_shaping": True,
        "shape_anneal_duration_steps": 100000,
        "food_speed_bonus_c": 0.5,
        "speed_anneal_duration_steps": 100000,
        "PER_alpha": 0.6,
        "PER_beta0": 0.4,
        "gamma": 0.99,
        "start_greedy": 1.0,
        "end_greedy": 0.05,
        "learning_rate": 0.0001,
        "target_update_type": "soft",
        "target_tau": 0.003,
        "width": 10,
        "height": 10,
    }

    errors = validate_config({**base, **overrides})
    assert any(expected_fragment in err for err in errors)


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"safe_greedy_distill_loss_weight": -0.1}, "safe_greedy_distill_loss_weight"),
        ({"safe_greedy_distill_start_step": -1}, "safe_greedy_distill_start_step"),
    ],
)
def test_invalid_safe_greedy_distill_settings(
    overrides: dict[str, float | int],
    expected_fragment: str,
) -> None:
    base = {
        "frame_stack": 4,
        "buffer_size": 50000,
        "batch_size": 256,
        "start_training": 10000,
        "use_potential_shaping": True,
        "shape_anneal_duration_steps": 100000,
        "food_speed_bonus_c": 0.5,
        "speed_anneal_duration_steps": 100000,
        "PER_alpha": 0.6,
        "PER_beta0": 0.4,
        "gamma": 0.99,
        "start_greedy": 1.0,
        "end_greedy": 0.05,
        "learning_rate": 0.0001,
        "target_update_type": "soft",
        "target_tau": 0.003,
        "width": 10,
        "height": 10,
    }

    errors = validate_config({**base, **overrides})
    assert any(expected_fragment in err for err in errors)


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"failure_mode_aux_loss_weight": -0.1}, "failure_mode_aux_loss_weight"),
        ({"failure_mode_aux_start_step": -1}, "failure_mode_aux_start_step"),
    ],
)
def test_invalid_failure_mode_aux_settings(
    overrides: dict[str, float | int],
    expected_fragment: str,
) -> None:
    base = {
        "frame_stack": 4,
        "buffer_size": 50000,
        "batch_size": 256,
        "start_training": 10000,
        "use_potential_shaping": True,
        "shape_anneal_duration_steps": 100000,
        "food_speed_bonus_c": 0.5,
        "speed_anneal_duration_steps": 100000,
        "PER_alpha": 0.6,
        "PER_beta0": 0.4,
        "gamma": 0.99,
        "start_greedy": 1.0,
        "end_greedy": 0.05,
        "learning_rate": 0.0001,
        "target_update_type": "soft",
        "target_tau": 0.003,
        "width": 10,
        "height": 10,
    }

    errors = validate_config({**base, **overrides})
    assert any(expected_fragment in err for err in errors)


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"safe_gap_penalty_weight": -0.1}, "safe_gap_penalty_weight"),
        ({"safe_gap_penalty_margin": -0.1}, "safe_gap_penalty_margin"),
        ({"safe_gap_penalty_start_step": -1}, "safe_gap_penalty_start_step"),
    ],
)
def test_invalid_safe_gap_penalty_settings(
    overrides: dict[str, float | int],
    expected_fragment: str,
) -> None:
    errors = validate_config(overrides)
    assert any(expected_fragment in err for err in errors)


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"state_cvar_alpha_open": 0.0}, "state_cvar_alpha_open"),
        ({"state_cvar_alpha_closed": 1.1}, "state_cvar_alpha_closed"),
        (
            {"state_cvar_alpha_open": 0.4, "state_cvar_alpha_closed": 0.5},
            "state_cvar_alpha_open",
        ),
        (
            {"state_cvar_safe_action_threshold": 4},
            "state_cvar_safe_action_threshold",
        ),
        ({"state_cvar_hunger_trigger": -0.1}, "state_cvar_hunger_trigger"),
    ],
)
def test_invalid_state_cvar_settings(
    overrides: dict[str, float | int],
    expected_fragment: str,
) -> None:
    errors = validate_config(overrides)
    assert any(expected_fragment in err for err in errors)


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"adaptive_n_step_open": 0}, "adaptive_n_step_open"),
        ({"adaptive_n_step_risk": 0}, "adaptive_n_step_risk"),
        (
            {"adaptive_n_step_open": 1, "adaptive_n_step_risk": 2},
            "adaptive_n_step_open",
        ),
        (
            {"adaptive_n_step_safe_action_threshold": 4},
            "adaptive_n_step_safe_action_threshold",
        ),
        (
            {"adaptive_n_step_hunger_trigger": 1.1},
            "adaptive_n_step_hunger_trigger",
        ),
    ],
)
def test_invalid_adaptive_n_step_settings(
    overrides: dict[str, float | int],
    expected_fragment: str,
) -> None:
    errors = validate_config(overrides)
    assert any(expected_fragment in err for err in errors)
