"""Typed configuration schema for the Snake training stack."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


def _as_optional_int(value: Any, default: int | None = None) -> int | None:
    if value is None:
        return default
    try:
        return int(value)
    except Exception:
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _as_optional_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    try:
        return float(value)
    except Exception:
        return default


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        return bool(default)
    if value is None:
        return bool(default)
    return bool(value)


def _as_str(value: Any, default: str) -> str:
    if value is None:
        return default
    return str(value)


def _as_optional_str(value: Any, default: str | None = None) -> str | None:
    if value is None:
        return default
    return str(value)


def _as_int_tuple(value: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(value, (list, tuple)):
        try:
            return tuple(int(item) for item in value)
        except Exception:
            return tuple(default)
    return tuple(default)


@dataclass(frozen=True)
class RuntimeConfig:
    """Top-level runtime and logging toggles."""

    project_name: str = "Snake_DQN"
    logger: str = "tensorboard"
    device: str = "cpu"
    seed: int = 1
    torch_num_threads: int | None = None
    console_progress: bool = True


@dataclass(frozen=True)
class EnvConfig:
    """Environment contract and rendering settings."""

    width: int = 10
    height: int = 10
    env_seed: int = 1
    max_episode_steps: int = 500
    time_limit_is_terminal: bool = True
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


@dataclass(frozen=True)
class RewardConfig:
    """Reward shaping hyperparameters."""

    step_penalty: float = -0.003
    base_food_reward: float = 1.0
    len_bonus_coef: float = 0.04
    max_starvation_steps: int = 200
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
    food_speed_bonus_c: float = 0.3
    food_speed_bonus_T: int = 50
    shape_anneal_from_steps: int = 100_000
    shape_anneal_duration_steps: int = 400_000
    speed_anneal_from_steps: int = 100_000
    speed_anneal_duration_steps: int = 400_000
    short_ep_min_len: int = 0
    short_ep_penalty: float = 0.0
    short_ep_from_steps: int = 0
    starvation_extra_penalty: float = 0.0
    starvation_extra_from_steps: int = 0


@dataclass(frozen=True)
class AgentConfig:
    """Algorithm, optimizer, replay, and scheduling settings."""

    algo: str = "dqn"
    kernels: tuple[int, ...] = (3, 3, 3)
    strides: tuple[int, ...] = (1, 1, 2)
    filters: tuple[int, ...] = (8, 16, 32)
    fc_hidden_sizes: tuple[int, ...] = (32, 16)
    activation: str = "relu"
    use_coord_channels: bool = False
    # (use_reachability_channel removed — Track 2 NO-GO, see docs/negative_results.md)
    num_quantiles: int = 51
    cvar_alpha: float = 1.0
    qrdqn_target_agg: str = "mean"
    qrdqn_target_cvar_alpha: float | None = None
    use_state_conditional_cvar: bool = False
    state_cvar_alpha_open: float = 0.85
    state_cvar_alpha_closed: float = 0.45
    state_cvar_safe_action_threshold: int = 1
    state_cvar_hunger_trigger: float = 0.75
    state_cvar_use_for_targets: bool = True
    use_noisy: bool = False
    noisy_std_init: float = 0.5
    n_step: int = 1
    use_adaptive_n_step: bool = False
    adaptive_n_step_open: int = 3
    adaptive_n_step_risk: int = 1
    adaptive_n_step_safe_action_threshold: int = 1
    adaptive_n_step_hunger_trigger: float = 0.70
    buffer_size: int = 50_000
    batch_size: int = 256
    learning_rate: float = 2e-4
    lr_warmup_steps: int = 0
    lr_decay_from_steps: int = 0
    lr_decay_steps: int = 0
    lr_final_factor: float = 1.0
    gamma: float = 0.99
    start_greedy: float = 1.0
    end_greedy: float = 0.05
    decay_step_greedy: int = 150_000
    sync_frequency: int = 500
    training_frequency: int = 8
    running_steps: int = 200_000
    start_training: int = 10_000
    episode_log_interval: int = 100
    progress_interval_steps: int | None = None
    use_grad_clip: bool = True
    grad_clip_norm: float = 0.3
    use_actions_mask: bool = False
    mask_apply_prob_start: float = 1.0
    mask_apply_prob_end: float = 1.0
    mask_schedule_start_step: int = 0
    mask_schedule_end_step: int = 0
    use_hunger_priority_bias: bool = False
    hunger_priority_start_ratio: float = 0.55
    hunger_priority_max_scale: float = 1.25
    starvation_priority_scale: float = 1.10
    use_episode_outcome_stratified_replay: bool = False
    episode_outcome_replay_fraction: float = 0.30
    episode_outcome_hit_wall_share: float = 0.35
    episode_outcome_hit_self_share: float = 0.35
    episode_outcome_starvation_share: float = 0.30
    episode_outcome_min_bucket_size: int = 256
    use_safe_greedy_distill: bool = False
    safe_greedy_distill_loss_weight: float = 0.05
    safe_greedy_distill_start_step: int = 5_000
    use_near_miss_replay: bool = False
    near_miss_replay_fraction: float = 0.20
    near_miss_gap_threshold: float = 0.15
    near_miss_hunger_threshold: float = 0.65
    use_safe_gap_penalty: bool = False
    safe_gap_penalty_weight: float = 0.05
    safe_gap_penalty_margin: float = 0.25
    safe_gap_penalty_start_step: int = 5_000
    use_failure_mode_aux_head: bool = False
    failure_mode_aux_loss_weight: float = 0.05
    failure_mode_aux_start_step: int = 10_000
    use_food_survival_aux_heads: bool = False
    food_survival_aux_loss_weight: float = 0.02
    food_survival_aux_start_step: int = 10_000
    food_within_k_steps: int = 15
    survival_horizon_steps: int = 40
    use_safety_aware_epsilon: bool = False
    safety_epsilon_trigger_rate: float = 0.08
    safety_epsilon_boost: float = 0.10
    safety_epsilon_max: float = 0.14
    safety_epsilon_ema_alpha: float = 0.15
    # Track 3: per-step reward for preserving safe action options.
    # Counts how many of {left, straight, right} lead to non-wall/non-body
    # cells and penalizes the agent when this count drops.
    use_safety_margin_reward: bool = False
    safety_margin_gain: float = 0.005
    safety_margin_loss: float = -0.02
    # Multiply safety_margin_loss by (1 + scale * body_occupancy_ratio)
    # so longer snakes are penalised more heavily for losing escape options.
    safety_margin_length_scale: float = 0.0
    # Spatial self-attention on conv feature map for global receptive field.
    use_spatial_attention: bool = False
    mask_hunger_bias: bool = False
    mask_hunger_ratio: float = 0.70
    mask_food_distance_bonus: float = 0.15
    use_amp: bool = True
    per_alpha: float = 0.6
    per_beta0: float = 0.6
    per_beta_steps: int = 150_000
    target_update_type: str = "soft"
    target_tau: float = 0.003
    target_tau_warmup_value: float | None = None
    target_tau_warmup_steps: int = 0
    recency_bias: float = 0.0
    recency_power: float = 1.0
    lower_tail_quantile_fraction: float = 0.0
    lower_tail_quantile_weight: float = 1.0


@dataclass(frozen=True)
class VectorConfig:
    """Parallel environment execution settings."""

    num_envs: int = 1
    vector_backend: str = "async"
    vector_shared_memory: bool = True


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem output locations."""

    log_dir: str = "./logs/snake_dqn/"
    model_dir: str = "./models/snake_dqn/"


@dataclass(frozen=True)
class VisualizerConfig:
    """Live preview dashboard settings."""

    enable_training_visualizer: bool = False
    visualizer_interval_episodes: int = 200
    visualizer_max_steps: int = 180
    visualizer_fps: int = 12
    visualizer_output_dir: str = "./logs/snake_dqn/previews/"
    visualizer_keep_last: int = 5
    visualizer_save_gif: bool = True
    visualizer_log_to_tensorboard: bool = True
    visualizer_history_size: int = 120
    visualizer_fig_width: float = 11.0
    visualizer_fig_height: float = 6.0
    visualizer_dpi: int = 110
    visualizer_eval_seed: int | None = None


@dataclass(frozen=True)
class TuiConfig:
    """Terminal observer settings."""

    tui_enable: bool = False
    tui_update_interval_steps: int = 0


@dataclass(frozen=True)
class SnakeConfig:
    """Immutable typed config used after boundary validation."""

    runtime: RuntimeConfig
    env: EnvConfig
    reward: RewardConfig
    agent: AgentConfig
    vector: VectorConfig
    paths: PathsConfig
    visualizer: VisualizerConfig
    tui: TuiConfig
    extras: dict[str, Any]

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "SnakeConfig":
        """Build a typed config from the existing flat YAML structure."""

        source = dict(data)
        return cls(
            runtime=RuntimeConfig(
                project_name=_as_str(source.get("project_name"), "Snake_DQN"),
                logger=_as_str(source.get("logger"), "tensorboard"),
                device=_as_str(source.get("device"), "cpu"),
                seed=_as_int(source.get("seed"), 1),
                torch_num_threads=_as_optional_int(source.get("torch_num_threads")),
                console_progress=_as_bool(source.get("console_progress"), True),
            ),
            env=EnvConfig(
                width=_as_int(source.get("width"), 10),
                height=_as_int(source.get("height"), 10),
                env_seed=_as_int(source.get("env_seed"), 1),
                max_episode_steps=_as_int(source.get("max_episode_steps"), 500),
                time_limit_is_terminal=_as_bool(source.get("time_limit_is_terminal"), True),
                frame_stack=_as_int(source.get("frame_stack"), 4),
                render=_as_bool(source.get("render"), False),
                render_mode=_as_str(source.get("render_mode"), "human"),
                fps=_as_int(source.get("fps"), 30),
                render_cell=_as_int(source.get("render_cell"), 32),
                render_tensor_panel=_as_bool(source.get("render_tensor_panel"), False),
                render_tensor_show_values=_as_bool(
                    source.get("render_tensor_show_values"),
                    True,
                ),
                auto_plot_food_curve=_as_bool(source.get("auto_plot_food_curve"), False),
                food_curve_path=_as_optional_str(source.get("food_curve_path")),
                food_curve_update_every_episodes=_as_int(
                    source.get("food_curve_update_every_episodes"),
                    100,
                ),
                max_starvation_steps=_as_int(source.get("max_starvation_steps"), 200),
            ),
            reward=RewardConfig(
                step_penalty=_as_float(source.get("step_penalty"), -0.003),
                base_food_reward=_as_float(source.get("base_food_reward"), 1.0),
                len_bonus_coef=_as_float(source.get("len_bonus_coef"), 0.04),
                max_starvation_steps=_as_int(source.get("max_starvation_steps"), 200),
                use_potential_shaping=_as_bool(source.get("use_potential_shaping"), True),
                distance_coef=_as_float(source.get("distance_coef"), 0.02),
                shape_gamma=_as_float(source.get("shape_gamma"), 0.99),
                use_hunger_shaping=_as_bool(source.get("use_hunger_shaping"), False),
                hunger_shape_start_ratio=_as_float(
                    source.get("hunger_shape_start_ratio"),
                    0.70,
                ),
                hunger_shape_max_multiplier=_as_float(
                    source.get("hunger_shape_max_multiplier"),
                    2.0,
                ),
                use_hunger_gated_speed_bonus=_as_bool(
                    source.get("use_hunger_gated_speed_bonus"),
                    False,
                ),
                speed_hunger_start_ratio=_as_float(
                    source.get("speed_hunger_start_ratio"),
                    0.60,
                ),
                speed_hunger_min_scale=_as_float(
                    source.get("speed_hunger_min_scale"),
                    0.40,
                ),
                speed_hunger_power=_as_float(
                    source.get("speed_hunger_power"),
                    2.0,
                ),
                food_speed_bonus_c=_as_float(source.get("food_speed_bonus_c"), 0.3),
                food_speed_bonus_T=_as_int(source.get("food_speed_bonus_T"), 50),
                shape_anneal_from_steps=_as_int(
                    source.get("shape_anneal_from_steps"),
                    100_000,
                ),
                shape_anneal_duration_steps=_as_int(
                    source.get("shape_anneal_duration_steps"),
                    400_000,
                ),
                speed_anneal_from_steps=_as_int(
                    source.get("speed_anneal_from_steps"),
                    100_000,
                ),
                speed_anneal_duration_steps=_as_int(
                    source.get("speed_anneal_duration_steps"),
                    400_000,
                ),
                short_ep_min_len=_as_int(source.get("short_ep_min_len"), 0),
                short_ep_penalty=_as_float(source.get("short_ep_penalty"), 0.0),
                short_ep_from_steps=_as_int(source.get("short_ep_from_steps"), 0),
                starvation_extra_penalty=_as_float(
                    source.get("starvation_extra_penalty"),
                    0.0,
                ),
                starvation_extra_from_steps=_as_int(
                    source.get("starvation_extra_from_steps"),
                    0,
                ),
            ),
            agent=AgentConfig(
                algo=_as_str(source.get("algo"), "dqn"),
                kernels=_as_int_tuple(source.get("kernels"), (3, 3, 3)),
                strides=_as_int_tuple(source.get("strides"), (1, 1, 2)),
                filters=_as_int_tuple(source.get("filters"), (8, 16, 32)),
                fc_hidden_sizes=_as_int_tuple(source.get("fc_hidden_sizes"), (32, 16)),
                activation=_as_str(source.get("activation"), "relu"),
                use_coord_channels=_as_bool(source.get("use_coord_channels"), False),
                use_spatial_attention=_as_bool(
                    source.get("use_spatial_attention"),
                    False,
                ),
                # use_reachability_channel removed — Track 2 NO-GO
                num_quantiles=_as_int(source.get("num_quantiles"), 51),
                cvar_alpha=_as_float(source.get("cvar_alpha"), 1.0),
                qrdqn_target_agg=_as_str(source.get("qrdqn_target_agg"), "mean"),
                qrdqn_target_cvar_alpha=_as_optional_float(
                    source.get("qrdqn_target_cvar_alpha"),
                ),
                use_state_conditional_cvar=_as_bool(
                    source.get("use_state_conditional_cvar"),
                    False,
                ),
                state_cvar_alpha_open=_as_float(
                    source.get("state_cvar_alpha_open"),
                    0.85,
                ),
                state_cvar_alpha_closed=_as_float(
                    source.get("state_cvar_alpha_closed"),
                    0.45,
                ),
                state_cvar_safe_action_threshold=_as_int(
                    source.get("state_cvar_safe_action_threshold"),
                    1,
                ),
                state_cvar_hunger_trigger=_as_float(
                    source.get("state_cvar_hunger_trigger"),
                    0.75,
                ),
                state_cvar_use_for_targets=_as_bool(
                    source.get("state_cvar_use_for_targets"),
                    True,
                ),
                use_noisy=_as_bool(source.get("use_noisy"), False),
                noisy_std_init=_as_float(source.get("noisy_std_init"), 0.5),
                n_step=_as_int(source.get("n_step"), 1),
                use_adaptive_n_step=_as_bool(
                    source.get("use_adaptive_n_step"),
                    False,
                ),
                adaptive_n_step_open=_as_int(
                    source.get("adaptive_n_step_open"),
                    3,
                ),
                adaptive_n_step_risk=_as_int(
                    source.get("adaptive_n_step_risk"),
                    1,
                ),
                adaptive_n_step_safe_action_threshold=_as_int(
                    source.get("adaptive_n_step_safe_action_threshold"),
                    1,
                ),
                adaptive_n_step_hunger_trigger=_as_float(
                    source.get("adaptive_n_step_hunger_trigger"),
                    0.70,
                ),
                buffer_size=_as_int(source.get("buffer_size"), 50_000),
                batch_size=_as_int(source.get("batch_size"), 256),
                learning_rate=_as_float(source.get("learning_rate"), 2e-4),
                lr_warmup_steps=_as_int(source.get("lr_warmup_steps"), 0),
                lr_decay_from_steps=_as_int(source.get("lr_decay_from_steps"), 0),
                lr_decay_steps=_as_int(source.get("lr_decay_steps"), 0),
                lr_final_factor=_as_float(source.get("lr_final_factor"), 1.0),
                gamma=_as_float(source.get("gamma"), 0.99),
                start_greedy=_as_float(source.get("start_greedy"), 1.0),
                end_greedy=_as_float(source.get("end_greedy"), 0.05),
                decay_step_greedy=_as_int(source.get("decay_step_greedy"), 150_000),
                sync_frequency=_as_int(source.get("sync_frequency"), 500),
                training_frequency=_as_int(source.get("training_frequency"), 8),
                running_steps=_as_int(source.get("running_steps"), 200_000),
                start_training=_as_int(source.get("start_training"), 10_000),
                episode_log_interval=_as_int(source.get("episode_log_interval"), 100),
                progress_interval_steps=_as_optional_int(
                    source.get("progress_interval_steps"),
                ),
                use_grad_clip=_as_bool(source.get("use_grad_clip"), True),
                grad_clip_norm=_as_float(source.get("grad_clip_norm"), 0.3),
                use_actions_mask=_as_bool(source.get("use_actions_mask"), False),
                mask_apply_prob_start=_as_float(
                    source.get("mask_apply_prob_start"),
                    1.0,
                ),
                mask_apply_prob_end=_as_float(
                    source.get("mask_apply_prob_end"),
                    1.0,
                ),
                mask_schedule_start_step=_as_int(
                    source.get("mask_schedule_start_step"),
                    0,
                ),
                mask_schedule_end_step=_as_int(
                    source.get("mask_schedule_end_step"),
                    0,
                ),
                use_hunger_priority_bias=_as_bool(
                    source.get("use_hunger_priority_bias"),
                    False,
                ),
                hunger_priority_start_ratio=_as_float(
                    source.get("hunger_priority_start_ratio"),
                    0.55,
                ),
                hunger_priority_max_scale=_as_float(
                    source.get("hunger_priority_max_scale"),
                    1.25,
                ),
                starvation_priority_scale=_as_float(
                    source.get("starvation_priority_scale"),
                    1.10,
                ),
                use_episode_outcome_stratified_replay=_as_bool(
                    source.get("use_episode_outcome_stratified_replay"),
                    False,
                ),
                episode_outcome_replay_fraction=_as_float(
                    source.get("episode_outcome_replay_fraction"),
                    0.30,
                ),
                episode_outcome_hit_wall_share=_as_float(
                    source.get("episode_outcome_hit_wall_share"),
                    0.35,
                ),
                episode_outcome_hit_self_share=_as_float(
                    source.get("episode_outcome_hit_self_share"),
                    0.35,
                ),
                episode_outcome_starvation_share=_as_float(
                    source.get("episode_outcome_starvation_share"),
                    0.30,
                ),
                episode_outcome_min_bucket_size=_as_int(
                    source.get("episode_outcome_min_bucket_size"),
                    256,
                ),
                use_safe_greedy_distill=_as_bool(
                    source.get("use_safe_greedy_distill"),
                    False,
                ),
                safe_greedy_distill_loss_weight=_as_float(
                    source.get("safe_greedy_distill_loss_weight"),
                    0.05,
                ),
                safe_greedy_distill_start_step=_as_int(
                    source.get("safe_greedy_distill_start_step"),
                    5_000,
                ),
                use_near_miss_replay=_as_bool(
                    source.get("use_near_miss_replay"),
                    False,
                ),
                near_miss_replay_fraction=_as_float(
                    source.get("near_miss_replay_fraction"),
                    0.20,
                ),
                near_miss_gap_threshold=_as_float(
                    source.get("near_miss_gap_threshold"),
                    0.15,
                ),
                near_miss_hunger_threshold=_as_float(
                    source.get("near_miss_hunger_threshold"),
                    0.65,
                ),
                use_safe_gap_penalty=_as_bool(
                    source.get("use_safe_gap_penalty"),
                    False,
                ),
                safe_gap_penalty_weight=_as_float(
                    source.get("safe_gap_penalty_weight"),
                    0.05,
                ),
                safe_gap_penalty_margin=_as_float(
                    source.get("safe_gap_penalty_margin"),
                    0.25,
                ),
                safe_gap_penalty_start_step=_as_int(
                    source.get("safe_gap_penalty_start_step"),
                    5_000,
                ),
                use_failure_mode_aux_head=_as_bool(
                    source.get("use_failure_mode_aux_head"),
                    False,
                ),
                failure_mode_aux_loss_weight=_as_float(
                    source.get("failure_mode_aux_loss_weight"),
                    0.05,
                ),
                failure_mode_aux_start_step=_as_int(
                    source.get("failure_mode_aux_start_step"),
                    10_000,
                ),
                use_food_survival_aux_heads=_as_bool(
                    source.get("use_food_survival_aux_heads"),
                    False,
                ),
                food_survival_aux_loss_weight=_as_float(
                    source.get("food_survival_aux_loss_weight"),
                    0.02,
                ),
                food_survival_aux_start_step=_as_int(
                    source.get("food_survival_aux_start_step"),
                    10_000,
                ),
                food_within_k_steps=_as_int(
                    source.get("food_within_k_steps"),
                    15,
                ),
                survival_horizon_steps=_as_int(
                    source.get("survival_horizon_steps"),
                    40,
                ),
                use_safety_aware_epsilon=_as_bool(
                    source.get("use_safety_aware_epsilon"),
                    False,
                ),
                safety_epsilon_trigger_rate=_as_float(
                    source.get("safety_epsilon_trigger_rate"),
                    0.08,
                ),
                safety_epsilon_boost=_as_float(
                    source.get("safety_epsilon_boost"),
                    0.10,
                ),
                safety_epsilon_max=_as_float(
                    source.get("safety_epsilon_max"),
                    0.14,
                ),
                safety_epsilon_ema_alpha=_as_float(
                    source.get("safety_epsilon_ema_alpha"),
                    0.15,
                ),
                use_safety_margin_reward=_as_bool(
                    source.get("use_safety_margin_reward"),
                    False,
                ),
                safety_margin_gain=_as_float(
                    source.get("safety_margin_gain"),
                    0.005,
                ),
                safety_margin_loss=_as_float(
                    source.get("safety_margin_loss"),
                    -0.02,
                ),
                safety_margin_length_scale=_as_float(
                    source.get("safety_margin_length_scale"),
                    0.0,
                ),
                mask_hunger_bias=_as_bool(source.get("mask_hunger_bias"), False),
                mask_hunger_ratio=_as_float(source.get("mask_hunger_ratio"), 0.70),
                mask_food_distance_bonus=_as_float(
                    source.get("mask_food_distance_bonus"),
                    0.15,
                ),
                use_amp=_as_bool(source.get("use_amp"), True),
                per_alpha=_as_float(source.get("PER_alpha"), 0.6),
                per_beta0=_as_float(source.get("PER_beta0"), 0.6),
                per_beta_steps=_as_int(source.get("PER_beta_steps"), 150_000),
                target_update_type=_as_str(source.get("target_update_type"), "soft"),
                target_tau=_as_float(source.get("target_tau"), 0.003),
                target_tau_warmup_value=_as_optional_float(
                    source.get("target_tau_warmup_value"),
                ),
                target_tau_warmup_steps=_as_int(source.get("target_tau_warmup_steps"), 0),
                recency_bias=_as_float(source.get("recency_bias"), 0.0),
                recency_power=_as_float(source.get("recency_power"), 1.0),
                lower_tail_quantile_fraction=_as_float(
                    source.get("lower_tail_quantile_fraction"),
                    0.0,
                ),
                lower_tail_quantile_weight=_as_float(
                    source.get("lower_tail_quantile_weight"),
                    1.0,
                ),
            ),
            vector=VectorConfig(
                num_envs=_as_int(source.get("num_envs"), 1),
                vector_backend=_as_str(source.get("vector_backend"), "async"),
                vector_shared_memory=_as_bool(source.get("vector_shared_memory"), True),
            ),
            paths=PathsConfig(
                log_dir=_as_str(source.get("log_dir"), "./logs/snake_dqn/"),
                model_dir=_as_str(source.get("model_dir"), "./models/snake_dqn/"),
            ),
            visualizer=VisualizerConfig(
                enable_training_visualizer=_as_bool(
                    source.get("enable_training_visualizer"),
                    False,
                ),
                visualizer_interval_episodes=_as_int(
                    source.get("visualizer_interval_episodes"),
                    200,
                ),
                visualizer_max_steps=_as_int(source.get("visualizer_max_steps"), 180),
                visualizer_fps=_as_int(source.get("visualizer_fps"), 12),
                visualizer_output_dir=_as_str(
                    source.get("visualizer_output_dir"),
                    "./logs/snake_dqn/previews/",
                ),
                visualizer_keep_last=_as_int(source.get("visualizer_keep_last"), 5),
                visualizer_save_gif=_as_bool(source.get("visualizer_save_gif"), True),
                visualizer_log_to_tensorboard=_as_bool(
                    source.get("visualizer_log_to_tensorboard"),
                    True,
                ),
                visualizer_history_size=_as_int(
                    source.get("visualizer_history_size"),
                    120,
                ),
                visualizer_fig_width=_as_float(
                    source.get("visualizer_fig_width"),
                    11.0,
                ),
                visualizer_fig_height=_as_float(
                    source.get("visualizer_fig_height"),
                    6.0,
                ),
                visualizer_dpi=_as_int(source.get("visualizer_dpi"), 110),
                visualizer_eval_seed=_as_optional_int(
                    source.get("visualizer_eval_seed"),
                ),
            ),
            tui=TuiConfig(
                tui_enable=_as_bool(source.get("tui_enable"), False),
                tui_update_interval_steps=_as_int(
                    source.get("tui_update_interval_steps"),
                    0,
                ),
            ),
            extras={
                key: value
                for key, value in source.items()
                if key not in _KNOWN_KEYS
            },
        )

    def _to_flat_dict(self) -> dict[str, Any]:
        """Flatten typed sections back to the single-level validation mapping."""

        flat: dict[str, Any] = {}
        flat.update(asdict(self.runtime))
        flat.update(asdict(self.env))
        flat.update(asdict(self.reward))
        flat.update(asdict(self.agent))
        flat["PER_alpha"] = flat.pop("per_alpha")
        flat["PER_beta0"] = flat.pop("per_beta0")
        flat["PER_beta_steps"] = flat.pop("per_beta_steps")
        flat.update(asdict(self.vector))
        flat.update(asdict(self.paths))
        flat.update(asdict(self.visualizer))
        flat.update(asdict(self.tui))
        flat.update(dict(self.extras))
        return flat

    def flatten(self) -> dict[str, Any]:
        """Public compatibility helper for callers expecting flat config keys."""

        return self._to_flat_dict()

    def with_overrides(self, **overrides: Any) -> "SnakeConfig":
        """Return a re-validated config with flat-key overrides applied."""

        from .validator import ensure_valid_config

        merged = self._to_flat_dict()
        merged.update(overrides)
        ensure_valid_config(merged)
        return SnakeConfig.from_mapping(merged)


_SECTION_TYPES = (RuntimeConfig, EnvConfig, RewardConfig, AgentConfig, VectorConfig, PathsConfig, VisualizerConfig, TuiConfig)

_KNOWN_KEYS = {
    field.name
    for section in _SECTION_TYPES
    for field in fields(section)
}
_KNOWN_KEYS.update({"PER_alpha", "PER_beta0", "PER_beta_steps"})


__all__ = ["AgentConfig", "EnvConfig", "PathsConfig", "RewardConfig", "RuntimeConfig", "SnakeConfig", "TuiConfig", "VectorConfig", "VisualizerConfig"]
