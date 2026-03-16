"""Tests for configuration validation."""

import pytest

from mlsnake.config.validator import ensure_valid_config, validate_config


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
