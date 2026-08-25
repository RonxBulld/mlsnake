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


def test_load_config_partial_yaml_inherits_mainline_defaults(tmp_path) -> None:
    cfg = tmp_path / "partial.yaml"
    cfg.write_text('project_name: "Partial_Minimal"\n', encoding="utf-8")

    config = load_config(str(cfg))

    # Keys omitted by a partial YAML inherit the committed mainline config
    # (overlaid by load_config), not the stale schema defaults (dqn / narrow
    # / relu / 51 quantiles).
    assert config.agent.algo == "qrdqn"
    assert config.agent.filters == (32, 64, 64)
    assert config.agent.num_quantiles == 31
    assert config.agent.use_noisy is True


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
    assert flat["use_hunger_gated_speed_bonus"] is False
    assert flat["speed_hunger_start_ratio"] == pytest.approx(0.60)
    assert flat["speed_hunger_min_scale"] == pytest.approx(0.40)
    assert flat["speed_hunger_power"] == pytest.approx(2.0)
    assert flat["lower_tail_quantile_fraction"] == pytest.approx(0.0)
    assert flat["use_state_conditional_cvar"] is False
    assert flat["state_cvar_alpha_open"] == pytest.approx(0.85)
    assert flat["state_cvar_alpha_closed"] == pytest.approx(0.45)
    assert flat["state_cvar_safe_action_threshold"] == 1
    assert flat["state_cvar_hunger_trigger"] == pytest.approx(0.75)
    assert flat["state_cvar_use_for_targets"] is True
    assert flat["use_adaptive_n_step"] is False
    assert flat["adaptive_n_step_open"] == 3
    assert flat["adaptive_n_step_risk"] == 1
    assert flat["adaptive_n_step_safe_action_threshold"] == 1
    assert flat["adaptive_n_step_hunger_trigger"] == pytest.approx(0.70)
    assert flat["mask_apply_prob_start"] == pytest.approx(1.0)
    assert flat["mask_apply_prob_end"] == pytest.approx(1.0)
    assert flat["mask_schedule_start_step"] == 0
    assert flat["mask_schedule_end_step"] == 0
    assert flat["use_hunger_priority_bias"] is False
    assert flat["hunger_priority_start_ratio"] == pytest.approx(0.55)
    assert flat["hunger_priority_max_scale"] == pytest.approx(1.25)
    assert flat["starvation_priority_scale"] == pytest.approx(1.10)
    assert flat["use_episode_outcome_stratified_replay"] is False
    assert flat["episode_outcome_replay_fraction"] == pytest.approx(0.30)
    assert flat["episode_outcome_hit_wall_share"] == pytest.approx(0.35)
    assert flat["episode_outcome_hit_self_share"] == pytest.approx(0.35)
    assert flat["episode_outcome_starvation_share"] == pytest.approx(0.30)
    assert flat["episode_outcome_min_bucket_size"] == 256
    assert flat["use_safe_greedy_distill"] is False
    assert flat["safe_greedy_distill_loss_weight"] == pytest.approx(0.05)
    assert flat["safe_greedy_distill_start_step"] == 5000
    assert flat["use_safe_gap_penalty"] is False
    assert flat["safe_gap_penalty_weight"] == pytest.approx(0.05)
    assert flat["safe_gap_penalty_margin"] == pytest.approx(0.25)
    assert flat["safe_gap_penalty_start_step"] == 5000
    assert flat["use_failure_mode_aux_head"] is False
    assert flat["failure_mode_aux_loss_weight"] == pytest.approx(0.05)
    assert flat["failure_mode_aux_start_step"] == 10000
    assert flat["use_safety_aware_epsilon"] is False
    assert flat["safety_epsilon_trigger_rate"] == pytest.approx(0.08)
    assert flat["safety_epsilon_boost"] == pytest.approx(0.10)
    assert flat["safety_epsilon_max"] == pytest.approx(0.14)
    assert flat["safety_epsilon_ema_alpha"] == pytest.approx(0.15)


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
            "use_hunger_gated_speed_bonus": True,
            "speed_hunger_start_ratio": 0.55,
            "speed_hunger_min_scale": 0.35,
            "speed_hunger_power": 2.5,
            "lower_tail_quantile_fraction": 0.2,
            "lower_tail_quantile_weight": 1.3,
            "use_actions_mask": True,
            "mask_apply_prob_start": 0.8,
            "mask_apply_prob_end": 0.2,
            "mask_schedule_start_step": 1000,
            "mask_schedule_end_step": 5000,
            "use_hunger_priority_bias": True,
            "hunger_priority_start_ratio": 0.6,
            "hunger_priority_max_scale": 1.3,
            "starvation_priority_scale": 1.2,
            "use_episode_outcome_stratified_replay": True,
            "episode_outcome_replay_fraction": 0.4,
            "episode_outcome_hit_wall_share": 0.25,
            "episode_outcome_hit_self_share": 0.5,
            "episode_outcome_starvation_share": 0.25,
            "episode_outcome_min_bucket_size": 128,
            "use_safe_greedy_distill": True,
            "safe_greedy_distill_loss_weight": 0.08,
            "safe_greedy_distill_start_step": 6000,
            "use_safe_gap_penalty": True,
            "safe_gap_penalty_weight": 0.06,
            "safe_gap_penalty_margin": 0.3,
            "safe_gap_penalty_start_step": 7000,
            "use_failure_mode_aux_head": True,
            "failure_mode_aux_loss_weight": 0.07,
            "failure_mode_aux_start_step": 8000,
            "mask_hunger_bias": True,
            "mask_hunger_ratio": 0.75,
            "mask_food_distance_bonus": 0.2,
        }
    )

    assert config.reward.use_hunger_shaping is True
    assert config.reward.hunger_shape_start_ratio == pytest.approx(0.6)
    assert config.reward.hunger_shape_max_multiplier == pytest.approx(1.8)
    assert config.reward.use_hunger_gated_speed_bonus is True
    assert config.reward.speed_hunger_start_ratio == pytest.approx(0.55)
    assert config.reward.speed_hunger_min_scale == pytest.approx(0.35)
    assert config.reward.speed_hunger_power == pytest.approx(2.5)
    assert config.agent.lower_tail_quantile_fraction == pytest.approx(0.2)
    assert config.agent.lower_tail_quantile_weight == pytest.approx(1.3)
    assert config.agent.use_actions_mask is True
    assert config.agent.mask_apply_prob_start == pytest.approx(0.8)
    assert config.agent.mask_apply_prob_end == pytest.approx(0.2)
    assert config.agent.mask_schedule_start_step == 1000
    assert config.agent.mask_schedule_end_step == 5000
    assert config.agent.use_hunger_priority_bias is True
    assert config.agent.hunger_priority_start_ratio == pytest.approx(0.6)
    assert config.agent.hunger_priority_max_scale == pytest.approx(1.3)
    assert config.agent.starvation_priority_scale == pytest.approx(1.2)
    assert config.agent.use_episode_outcome_stratified_replay is True
    assert config.agent.episode_outcome_replay_fraction == pytest.approx(0.4)
    assert config.agent.episode_outcome_hit_wall_share == pytest.approx(0.25)
    assert config.agent.episode_outcome_hit_self_share == pytest.approx(0.5)
    assert config.agent.episode_outcome_starvation_share == pytest.approx(0.25)
    assert config.agent.episode_outcome_min_bucket_size == 128
    assert config.agent.use_safe_greedy_distill is True
    assert config.agent.safe_greedy_distill_loss_weight == pytest.approx(0.08)
    assert config.agent.safe_greedy_distill_start_step == 6000
    assert config.agent.use_safe_gap_penalty is True
    assert config.agent.safe_gap_penalty_weight == pytest.approx(0.06)
    assert config.agent.safe_gap_penalty_margin == pytest.approx(0.3)
    assert config.agent.safe_gap_penalty_start_step == 7000
    assert config.agent.use_failure_mode_aux_head is True
    assert config.agent.failure_mode_aux_loss_weight == pytest.approx(0.07)
    assert config.agent.failure_mode_aux_start_step == 8000
    assert config.agent.mask_hunger_bias is True
    assert config.agent.mask_hunger_ratio == pytest.approx(0.75)
    assert config.agent.mask_food_distance_bonus == pytest.approx(0.2)


def test_parse_config_reads_safety_aware_epsilon_settings() -> None:
    config = parse_config(
        {
            **_valid_flat_config(),
            "use_safety_aware_epsilon": True,
            "safety_epsilon_trigger_rate": 0.06,
            "safety_epsilon_boost": 0.12,
            "safety_epsilon_max": 0.18,
            "safety_epsilon_ema_alpha": 0.25,
        }
    )

    assert config.agent.use_safety_aware_epsilon is True
    assert config.agent.safety_epsilon_trigger_rate == pytest.approx(0.06)
    assert config.agent.safety_epsilon_boost == pytest.approx(0.12)
    assert config.agent.safety_epsilon_max == pytest.approx(0.18)
    assert config.agent.safety_epsilon_ema_alpha == pytest.approx(0.25)


def test_parse_config_reads_state_cvar_and_adaptive_n_step_settings() -> None:
    config = parse_config(
        {
            **_valid_flat_config(),
            "use_state_conditional_cvar": True,
            "state_cvar_alpha_open": 0.9,
            "state_cvar_alpha_closed": 0.4,
            "state_cvar_safe_action_threshold": 2,
            "state_cvar_hunger_trigger": 0.65,
            "state_cvar_use_for_targets": False,
            "use_adaptive_n_step": True,
            "adaptive_n_step_open": 5,
            "adaptive_n_step_risk": 1,
            "adaptive_n_step_safe_action_threshold": 2,
            "adaptive_n_step_hunger_trigger": 0.6,
        }
    )

    assert config.agent.use_state_conditional_cvar is True
    assert config.agent.state_cvar_alpha_open == pytest.approx(0.9)
    assert config.agent.state_cvar_alpha_closed == pytest.approx(0.4)
    assert config.agent.state_cvar_safe_action_threshold == 2
    assert config.agent.state_cvar_hunger_trigger == pytest.approx(0.65)
    assert config.agent.state_cvar_use_for_targets is False
    assert config.agent.use_adaptive_n_step is True
    assert config.agent.adaptive_n_step_open == 5
    assert config.agent.adaptive_n_step_risk == 1
    assert config.agent.adaptive_n_step_safe_action_threshold == 2
    assert config.agent.adaptive_n_step_hunger_trigger == pytest.approx(0.6)
