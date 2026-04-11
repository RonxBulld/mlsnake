"""Tests for typed config loading and flat-key compatibility."""

from __future__ import annotations

from pathlib import Path

import pytest

from mlsnake.config import SnakeConfig, load_config, parse_config, resolve_model_path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _valid_flat_config() -> dict[str, object]:
    """Provide the minimal valid flat config used by typed-config tests."""

    return {
        "project_name": "typed-demo",
        "device": "cpu",
        "seed": 7,
        "env_seed": 11,
        "frame_stack": 4,
        "buffer_size": 512,
        "batch_size": 64,
        "start_training": 128,
        "learning_rate": 0.001,
        "gamma": 0.99,
        "start_greedy": 1.0,
        "end_greedy": 0.1,
        "use_potential_shaping": True,
        "shape_anneal_duration_steps": 100,
        "food_speed_bonus_c": 0.0,
        "speed_anneal_duration_steps": 100,
        "PER_alpha": 0.6,
        "PER_beta0": 0.4,
        "target_update_type": "soft",
        "target_tau": 0.01,
        "filters": [16, 32, 64],
        "fc_hidden_sizes": [128, 64],
        "num_envs": 4,
        "tui_enable": True,
        "visualizer_keep_last": 3,
        "log_dir": "./logs/demo/",
    }


def test_parse_config_returns_sectioned_contract() -> None:
    config = parse_config(_valid_flat_config())

    assert isinstance(config, SnakeConfig)
    assert config.runtime.project_name == "typed-demo"
    assert config.env.frame_stack == 4
    assert config.agent.filters == (16, 32, 64)
    assert config.agent.fc_hidden_sizes == (128, 64)
    assert config.vector.num_envs == 4
    assert config.agent.per_alpha == pytest.approx(0.6)
    assert config.paths.log_dir == "./logs/demo/"


def test_load_config_returns_sectioned_contract_for_yaml_file(tmp_path) -> None:
    cfg = tmp_path / "typed.yaml"
    cfg.write_text(
        "\n".join(
            [
                "seed: 9",
                "env_seed: 5",
                "frame_stack: 4",
                "buffer_size: 256",
                "batch_size: 32",
                "start_training: 64",
                "learning_rate: 0.001",
                "gamma: 0.99",
                "start_greedy: 1.0",
                "end_greedy: 0.05",
                "use_potential_shaping: true",
                "shape_anneal_duration_steps: 100",
                "food_speed_bonus_c: 0.0",
                "speed_anneal_duration_steps: 100",
                "PER_alpha: 0.6",
                "PER_beta0: 0.4",
                "target_update_type: \"soft\"",
                "target_tau: 0.01",
                "filters: [8, 16, 32]",
            ]
        ),
        encoding="utf-8",
    )

    config = load_config(str(cfg))

    assert isinstance(config, SnakeConfig)
    assert config.agent.filters == (8, 16, 32)
    assert config.runtime.seed == 9


def test_with_overrides_revalidates_updates() -> None:
    config = parse_config(_valid_flat_config())

    updated = config.with_overrides(
        render=True,
        food_curve_path="/tmp/typed-food-curve.png",
        num_envs=8,
    )

    assert updated.env.render is True
    assert updated.env.food_curve_path == "/tmp/typed-food-curve.png"
    assert updated.vector.num_envs == 8

    with pytest.raises(ValueError, match="frame_stack"):
        config.with_overrides(frame_stack=0)


def test_flatten_round_trips_typed_sections_back_to_flat_keys() -> None:
    config = parse_config(_valid_flat_config())

    flat = config.flatten()

    assert flat["batch_size"] == 64
    assert flat["buffer_size"] == 512
    assert flat["target_tau"] == pytest.approx(0.01)
    assert flat["PER_alpha"] == pytest.approx(0.6)
    assert flat["log_dir"] == "./logs/demo/"
    assert flat["use_hunger_shaping"] is False
    assert flat["lower_tail_quantile_fraction"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "config_name, expected_frame_stack",
    [
        ("configs/snake_env_default.yaml", 4),
        ("snake_env_config.yaml", 8),
    ],
)
def test_checked_in_configs_load_as_typed_contracts(
    config_name: str,
    expected_frame_stack: int,
) -> None:
    config = load_config(str(REPO_ROOT / config_name))

    assert isinstance(config, SnakeConfig)
    assert config.env.frame_stack == expected_frame_stack
    assert config.agent.filters
    assert config.paths.model_dir




def test_reward_settings_fallback_reads_legacy_agent_side_penalties() -> None:
    config = parse_config(
        {
            **_valid_flat_config(),
            "short_ep_min_len": 12,
            "short_ep_penalty": -0.4,
            "short_ep_from_steps": 500,
            "starvation_extra_penalty": -0.3,
            "starvation_extra_from_steps": 700,
        }
    )

    reward = config.env.reward if hasattr(config.env, 'reward') else None
    assert reward is None

    env_settings = __import__('mlsnake.env.settings', fromlist=['SnakeEnvSettings']).SnakeEnvSettings.from_sources(
        config.env,
        config.reward,
    )
    assert env_settings.reward.short_ep_min_len == 12
    assert env_settings.reward.short_ep_penalty == pytest.approx(-0.4)
    assert env_settings.reward.short_ep_from_steps == 500
    assert env_settings.reward.starvation_extra_penalty == pytest.approx(-0.3)
    assert env_settings.reward.starvation_extra_from_steps == 700


def test_parse_config_reads_hunger_and_lower_tail_settings() -> None:
    config = parse_config(
        {
            **_valid_flat_config(),
            "use_hunger_shaping": True,
            "hunger_shape_start_ratio": 0.6,
            "hunger_shape_max_multiplier": 1.8,
            "lower_tail_quantile_fraction": 0.2,
            "lower_tail_quantile_weight": 1.3,
            "use_actions_mask": True,
            "mask_hunger_bias": True,
            "mask_hunger_ratio": 0.75,
            "mask_food_distance_bonus": 0.2,
        }
    )

    assert config.reward.use_hunger_shaping is True
    assert config.reward.hunger_shape_start_ratio == pytest.approx(0.6)
    assert config.reward.hunger_shape_max_multiplier == pytest.approx(1.8)
    assert config.agent.lower_tail_quantile_fraction == pytest.approx(0.2)
    assert config.agent.lower_tail_quantile_weight == pytest.approx(1.3)
    assert config.agent.use_actions_mask is True
    assert config.agent.mask_hunger_bias is True
    assert config.agent.mask_hunger_ratio == pytest.approx(0.75)
    assert config.agent.mask_food_distance_bonus == pytest.approx(0.2)
