"""Configuration validation utilities."""

from __future__ import annotations

from typing import Any, Mapping


def validate_config(config: Mapping[str, Any]) -> list[str]:
    """Validate training configuration and return list of errors.
    
    验证训练配置并返回错误列表。
    """
    errors = []
    
    # Frame stacking
    frame_stack = config.get("frame_stack", 4)
    if not isinstance(frame_stack, int) or frame_stack < 1:
        errors.append(
            f"frame_stack must be >= 1, got {frame_stack} "
            f"(frame_stack 必须 >= 1)"
        )
    
    # Buffer and batch size
    buffer_size = config.get("buffer_size", 50000)
    batch_size = config.get("batch_size", 256)
    if buffer_size < batch_size:
        errors.append(
            f"buffer_size ({buffer_size}) must be >= batch_size ({batch_size}) "
            f"(buffer_size 必须 >= batch_size)"
        )
    
    # Batch size vs start_training
    start_training = config.get("start_training", 10000)
    if start_training < batch_size:
        errors.append(
            f"start_training ({start_training}) should be >= batch_size ({batch_size}) "
            f"(start_training 应该 >= batch_size)"
        )
    
    # Potential shaping annealing
    use_potential_shaping = config.get("use_potential_shaping", False)
    shape_anneal_duration = config.get("shape_anneal_duration_steps", 0)
    if use_potential_shaping and shape_anneal_duration <= 0:
        errors.append(
            "When use_potential_shaping is enabled, shape_anneal_duration_steps should be > 0 "
            "(启用 potential_shaping 时 shape_anneal_duration_steps 应 > 0)"
        )

    use_hunger_shaping = config.get("use_hunger_shaping", False)
    hunger_start_ratio = config.get("hunger_shape_start_ratio", 0.70)
    if use_hunger_shaping and not (0.0 <= hunger_start_ratio < 1.0):
        errors.append(
            "When use_hunger_shaping is enabled, hunger_shape_start_ratio should be in [0, 1) "
            "(启用 hunger_shaping 时 hunger_shape_start_ratio 应在 [0,1) 范围内)"
        )

    hunger_max_multiplier = config.get("hunger_shape_max_multiplier", 2.0)
    if use_hunger_shaping and float(hunger_max_multiplier) < 1.0:
        errors.append(
            "When use_hunger_shaping is enabled, hunger_shape_max_multiplier should be >= 1 "
            "(启用 hunger_shaping 时 hunger_shape_max_multiplier 应 >= 1)"
        )

    use_hunger_gated_speed_bonus = config.get("use_hunger_gated_speed_bonus", False)
    speed_hunger_start_ratio = config.get("speed_hunger_start_ratio", 0.60)
    if use_hunger_gated_speed_bonus and not (0.0 <= float(speed_hunger_start_ratio) < 1.0):
        errors.append(
            "When use_hunger_gated_speed_bonus is enabled, speed_hunger_start_ratio should be in [0, 1) "
            "(启用 hunger_gated_speed_bonus 时 speed_hunger_start_ratio 应在 [0,1) 范围内)"
        )

    speed_hunger_min_scale = config.get("speed_hunger_min_scale", 0.40)
    if use_hunger_gated_speed_bonus and not (0.0 <= float(speed_hunger_min_scale) <= 1.0):
        errors.append(
            "When use_hunger_gated_speed_bonus is enabled, speed_hunger_min_scale should be in [0, 1] "
            "(启用 hunger_gated_speed_bonus 时 speed_hunger_min_scale 应在 [0,1] 范围内)"
        )

    speed_hunger_power = config.get("speed_hunger_power", 2.0)
    if use_hunger_gated_speed_bonus and float(speed_hunger_power) < 1.0:
        errors.append(
            "When use_hunger_gated_speed_bonus is enabled, speed_hunger_power should be >= 1 "
            "(启用 hunger_gated_speed_bonus 时 speed_hunger_power 应 >= 1)"
        )
    
    # Speed bonus annealing
    speed_bonus_c = config.get("food_speed_bonus_c", 0.0)
    speed_anneal_duration = config.get("speed_anneal_duration_steps", 0)
    if speed_bonus_c > 0 and speed_anneal_duration <= 0:
        errors.append(
            "When food_speed_bonus_c > 0, speed_anneal_duration_steps should be > 0 "
            "(启用速度加成时 speed_anneal_duration_steps 应 > 0)"
        )
    
    # PER parameters
    per_alpha = config.get("PER_alpha", 0.6)
    if not (0.0 <= per_alpha <= 1.0):
        errors.append(
            f"PER_alpha must be in [0, 1], got {per_alpha} "
            f"(PER_alpha 必须在 [0, 1] 范围内)"
        )
    
    per_beta0 = config.get("PER_beta0", 0.4)
    if not (0.0 <= per_beta0 <= 1.0):
        errors.append(
            f"PER_beta0 must be in [0, 1], got {per_beta0} "
            f"(PER_beta0 必须在 [0, 1] 范围内)"
        )
    
    # Gamma
    gamma = config.get("gamma", 0.99)
    if not (0.0 < gamma <= 1.0):
        errors.append(
            f"gamma must be in (0, 1], got {gamma} "
            f"(gamma 必须在 (0, 1] 范围内)"
        )
    
    # Epsilon greedy
    start_greedy = config.get("start_greedy", 1.0)
    end_greedy = config.get("end_greedy", 0.05)
    if start_greedy < end_greedy:
        errors.append(
            f"start_greedy ({start_greedy}) should be >= end_greedy ({end_greedy}) "
            f"(start_greedy 应该 >= end_greedy)"
        )
    
    # Learning rate
    learning_rate = config.get("learning_rate", 0.0001)
    if learning_rate <= 0:
        errors.append(
            f"learning_rate must be > 0, got {learning_rate} "
            f"(learning_rate 必须 > 0)"
        )
    
    # Target update
    target_update_type = config.get("target_update_type", "soft")
    if target_update_type not in ("soft", "hard"):
        errors.append(
            f"target_update_type must be 'soft' or 'hard', got '{target_update_type}' "
            f"(target_update_type 必须是 'soft' 或 'hard')"
        )
    
    if target_update_type == "soft":
        tau = config.get("target_tau", 0.003)
        if not (0.0 < tau <= 1.0):
            errors.append(
                f"target_tau must be in (0, 1], got {tau} "
                f"(target_tau 必须在 (0, 1] 范围内)"
            )
    
    # Recency bias
    recency_bias = config.get("recency_bias", 0.0)
    if not (0.0 <= recency_bias <= 1.0):
        errors.append(
            f"recency_bias must be in [0, 1], got {recency_bias} "
            f"(recency_bias 必须在 [0, 1] 范围内)"
        )
    
    recency_power = config.get("recency_power", 1.0)
    if recency_power < 0:
        errors.append(
            f"recency_power must be >= 0, got {recency_power} "
            f"(recency_power 必须 >= 0)"
        )

    mask_hunger_ratio = config.get("mask_hunger_ratio", 0.70)
    if not (0.0 <= float(mask_hunger_ratio) <= 1.0):
        errors.append(
            "mask_hunger_ratio must be in [0, 1] "
            "(mask_hunger_ratio 必须在 [0,1] 范围内)"
        )

    mask_food_distance_bonus = config.get("mask_food_distance_bonus", 0.15)
    if float(mask_food_distance_bonus) < 0.0:
        errors.append(
            "mask_food_distance_bonus must be >= 0 "
            "(mask_food_distance_bonus 必须 >= 0)"
        )

    use_actions_mask = bool(config.get("use_actions_mask", False))
    mask_apply_prob_start = config.get("mask_apply_prob_start", 1.0)
    if not (0.0 <= float(mask_apply_prob_start) <= 1.0):
        errors.append(
            "mask_apply_prob_start must be in [0, 1] "
            "(mask_apply_prob_start 必须在 [0,1] 范围内)"
        )

    mask_apply_prob_end = config.get("mask_apply_prob_end", 1.0)
    if not (0.0 <= float(mask_apply_prob_end) <= 1.0):
        errors.append(
            "mask_apply_prob_end must be in [0, 1] "
            "(mask_apply_prob_end 必须在 [0,1] 范围内)"
        )

    mask_schedule_start_step = config.get("mask_schedule_start_step", 0)
    mask_schedule_end_step = config.get("mask_schedule_end_step", 0)
    if int(mask_schedule_end_step) < int(mask_schedule_start_step):
        errors.append(
            "mask_schedule_end_step must be >= mask_schedule_start_step "
            "(mask_schedule_end_step 必须 >= mask_schedule_start_step)"
        )

    hunger_priority_start_ratio = config.get("hunger_priority_start_ratio", 0.55)
    if not (0.0 <= float(hunger_priority_start_ratio) < 1.0):
        errors.append(
            "hunger_priority_start_ratio must be in [0, 1) "
            "(hunger_priority_start_ratio 必须在 [0,1) 范围内)"
        )

    hunger_priority_max_scale = config.get("hunger_priority_max_scale", 1.25)
    if float(hunger_priority_max_scale) < 1.0:
        errors.append(
            "hunger_priority_max_scale must be >= 1 "
            "(hunger_priority_max_scale 必须 >= 1)"
        )

    starvation_priority_scale = config.get("starvation_priority_scale", 1.10)
    if float(starvation_priority_scale) < 1.0:
        errors.append(
            "starvation_priority_scale must be >= 1 "
            "(starvation_priority_scale 必须 >= 1)"
        )

    use_episode_outcome_stratified_replay = bool(
        config.get("use_episode_outcome_stratified_replay", False)
    )
    episode_outcome_replay_fraction = config.get("episode_outcome_replay_fraction", 0.30)
    if not (0.0 <= float(episode_outcome_replay_fraction) <= 1.0):
        errors.append(
            "episode_outcome_replay_fraction must be in [0, 1] "
            "(episode_outcome_replay_fraction 必须在 [0,1] 范围内)"
        )

    outcome_shares = {
        "episode_outcome_hit_wall_share": config.get("episode_outcome_hit_wall_share", 0.35),
        "episode_outcome_hit_self_share": config.get("episode_outcome_hit_self_share", 0.35),
        "episode_outcome_starvation_share": config.get("episode_outcome_starvation_share", 0.30),
    }
    for key, value in outcome_shares.items():
        if float(value) < 0.0:
            errors.append(f"{key} must be >= 0 ({key} 必须 >= 0)")
    if use_episode_outcome_stratified_replay and sum(float(v) for v in outcome_shares.values()) <= 0.0:
        errors.append(
            "episode outcome replay shares must sum to > 0 when stratified replay is enabled "
            "(启用 episode outcome stratified replay 时 share 总和必须 > 0)"
        )

    episode_outcome_min_bucket_size = config.get("episode_outcome_min_bucket_size", 256)
    if int(episode_outcome_min_bucket_size) < 1:
        errors.append(
            "episode_outcome_min_bucket_size must be >= 1 "
            "(episode_outcome_min_bucket_size 必须 >= 1)"
        )
    if use_episode_outcome_stratified_replay and int(config.get("n_step", 1)) != 1:
        errors.append(
            "use_episode_outcome_stratified_replay currently requires n_step == 1 "
            "(use_episode_outcome_stratified_replay 当前要求 n_step == 1)"
        )

    safe_greedy_distill_loss_weight = config.get("safe_greedy_distill_loss_weight", 0.05)
    if float(safe_greedy_distill_loss_weight) < 0.0:
        errors.append(
            "safe_greedy_distill_loss_weight must be >= 0 "
            "(safe_greedy_distill_loss_weight 必须 >= 0)"
        )

    safe_greedy_distill_start_step = config.get("safe_greedy_distill_start_step", 5000)
    if int(safe_greedy_distill_start_step) < 0:
        errors.append(
            "safe_greedy_distill_start_step must be >= 0 "
            "(safe_greedy_distill_start_step 必须 >= 0)"
        )

    near_miss_replay_fraction = config.get("near_miss_replay_fraction", 0.20)
    if not (0.0 <= float(near_miss_replay_fraction) <= 1.0):
        errors.append(
            "near_miss_replay_fraction must be in [0, 1] "
            "(near_miss_replay_fraction 必须在 [0,1] 范围内)"
        )

    near_miss_gap_threshold = config.get("near_miss_gap_threshold", 0.15)
    if float(near_miss_gap_threshold) < 0.0:
        errors.append(
            "near_miss_gap_threshold must be >= 0 "
            "(near_miss_gap_threshold 必须 >= 0)"
        )

    near_miss_hunger_threshold = config.get("near_miss_hunger_threshold", 0.65)
    if not (0.0 <= float(near_miss_hunger_threshold) <= 1.0):
        errors.append(
            "near_miss_hunger_threshold must be in [0, 1] "
            "(near_miss_hunger_threshold 必须在 [0,1] 范围内)"
        )

    safe_gap_penalty_weight = config.get("safe_gap_penalty_weight", 0.05)
    if float(safe_gap_penalty_weight) < 0.0:
        errors.append(
            "safe_gap_penalty_weight must be >= 0 "
            "(safe_gap_penalty_weight 必须 >= 0)"
        )

    safe_gap_penalty_margin = config.get("safe_gap_penalty_margin", 0.25)
    if float(safe_gap_penalty_margin) < 0.0:
        errors.append(
            "safe_gap_penalty_margin must be >= 0 "
            "(safe_gap_penalty_margin 必须 >= 0)"
        )

    safe_gap_penalty_start_step = config.get("safe_gap_penalty_start_step", 5000)
    if int(safe_gap_penalty_start_step) < 0:
        errors.append(
            "safe_gap_penalty_start_step must be >= 0 "
            "(safe_gap_penalty_start_step 必须 >= 0)"
        )

    failure_mode_aux_loss_weight = config.get("failure_mode_aux_loss_weight", 0.05)
    if float(failure_mode_aux_loss_weight) < 0.0:
        errors.append(
            "failure_mode_aux_loss_weight must be >= 0 "
            "(failure_mode_aux_loss_weight 必须 >= 0)"
        )

    failure_mode_aux_start_step = config.get("failure_mode_aux_start_step", 10000)
    if int(failure_mode_aux_start_step) < 0:
        errors.append(
            "failure_mode_aux_start_step must be >= 0 "
            "(failure_mode_aux_start_step 必须 >= 0)"
        )

    food_survival_aux_loss_weight = config.get("food_survival_aux_loss_weight", 0.02)
    if float(food_survival_aux_loss_weight) < 0.0:
        errors.append(
            "food_survival_aux_loss_weight must be >= 0 "
            "(food_survival_aux_loss_weight 必须 >= 0)"
        )

    food_survival_aux_start_step = config.get("food_survival_aux_start_step", 10000)
    if int(food_survival_aux_start_step) < 0:
        errors.append(
            "food_survival_aux_start_step must be >= 0 "
            "(food_survival_aux_start_step 必须 >= 0)"
        )

    food_within_k_steps = config.get("food_within_k_steps", 15)
    if int(food_within_k_steps) < 1:
        errors.append(
            "food_within_k_steps must be >= 1 "
            "(food_within_k_steps 必须 >= 1)"
        )

    survival_horizon_steps = config.get("survival_horizon_steps", 40)
    if int(survival_horizon_steps) < 1:
        errors.append(
            "survival_horizon_steps must be >= 1 "
            "(survival_horizon_steps 必须 >= 1)"
        )

    use_safety_aware_epsilon = bool(config.get("use_safety_aware_epsilon", False))
    if use_actions_mask and use_safety_aware_epsilon:
        errors.append(
            "use_actions_mask and use_safety_aware_epsilon cannot both be true "
            "(use_actions_mask 与 use_safety_aware_epsilon 不能同时启用)"
        )

    safety_epsilon_trigger_rate = config.get("safety_epsilon_trigger_rate", 0.08)
    if not (0.0 <= float(safety_epsilon_trigger_rate) < 1.0):
        errors.append(
            "safety_epsilon_trigger_rate must be in [0, 1) "
            "(safety_epsilon_trigger_rate 必须在 [0,1) 范围内)"
        )

    safety_epsilon_boost = config.get("safety_epsilon_boost", 0.10)
    if float(safety_epsilon_boost) < 0.0:
        errors.append(
            "safety_epsilon_boost must be >= 0 "
            "(safety_epsilon_boost 必须 >= 0)"
        )

    safety_epsilon_max = config.get("safety_epsilon_max", 0.14)
    if float(safety_epsilon_max) < float(end_greedy):
        errors.append(
            "safety_epsilon_max must be >= end_greedy "
            "(safety_epsilon_max 必须 >= end_greedy)"
        )

    safety_epsilon_ema_alpha = config.get("safety_epsilon_ema_alpha", 0.15)
    if not (0.0 < float(safety_epsilon_ema_alpha) <= 1.0):
        errors.append(
            "safety_epsilon_ema_alpha must be in (0, 1] "
            "(safety_epsilon_ema_alpha 必须在 (0,1] 范围内)"
        )

    lower_tail_quantile_fraction = config.get("lower_tail_quantile_fraction", 0.0)
    if not (0.0 <= float(lower_tail_quantile_fraction) <= 1.0):
        errors.append(
            "lower_tail_quantile_fraction must be in [0, 1] "
            "(lower_tail_quantile_fraction 必须在 [0,1] 范围内)"
        )

    lower_tail_quantile_weight = config.get("lower_tail_quantile_weight", 1.0)
    if float(lower_tail_quantile_weight) < 1.0:
        errors.append(
            "lower_tail_quantile_weight must be >= 1 "
            "(lower_tail_quantile_weight 必须 >= 1)"
        )

    state_cvar_alpha_open = config.get("state_cvar_alpha_open", 0.85)
    if not (0.0 < float(state_cvar_alpha_open) <= 1.0):
        errors.append(
            "state_cvar_alpha_open must be in (0, 1] "
            "(state_cvar_alpha_open 必须在 (0,1] 范围内)"
        )

    state_cvar_alpha_closed = config.get("state_cvar_alpha_closed", 0.45)
    if not (0.0 < float(state_cvar_alpha_closed) <= 1.0):
        errors.append(
            "state_cvar_alpha_closed must be in (0, 1] "
            "(state_cvar_alpha_closed 必须在 (0,1] 范围内)"
        )
    if float(state_cvar_alpha_open) < float(state_cvar_alpha_closed):
        errors.append(
            "state_cvar_alpha_open must be >= state_cvar_alpha_closed "
            "(state_cvar_alpha_open 必须 >= state_cvar_alpha_closed)"
        )

    state_cvar_safe_action_threshold = config.get(
        "state_cvar_safe_action_threshold",
        1,
    )
    if not (0 <= int(state_cvar_safe_action_threshold) <= 3):
        errors.append(
            "state_cvar_safe_action_threshold must be in [0, 3] "
            "(state_cvar_safe_action_threshold 必须在 [0,3] 范围内)"
        )

    state_cvar_hunger_trigger = config.get("state_cvar_hunger_trigger", 0.75)
    if not (0.0 <= float(state_cvar_hunger_trigger) <= 1.0):
        errors.append(
            "state_cvar_hunger_trigger must be in [0, 1] "
            "(state_cvar_hunger_trigger 必须在 [0,1] 范围内)"
        )

    adaptive_n_step_open = config.get("adaptive_n_step_open", 3)
    if int(adaptive_n_step_open) < 1:
        errors.append(
            "adaptive_n_step_open must be >= 1 "
            "(adaptive_n_step_open 必须 >= 1)"
        )

    adaptive_n_step_risk = config.get("adaptive_n_step_risk", 1)
    if int(adaptive_n_step_risk) < 1:
        errors.append(
            "adaptive_n_step_risk must be >= 1 "
            "(adaptive_n_step_risk 必须 >= 1)"
        )
    if int(adaptive_n_step_open) < int(adaptive_n_step_risk):
        errors.append(
            "adaptive_n_step_open must be >= adaptive_n_step_risk "
            "(adaptive_n_step_open 必须 >= adaptive_n_step_risk)"
        )

    adaptive_n_step_safe_action_threshold = config.get(
        "adaptive_n_step_safe_action_threshold",
        1,
    )
    if not (0 <= int(adaptive_n_step_safe_action_threshold) <= 3):
        errors.append(
            "adaptive_n_step_safe_action_threshold must be in [0, 3] "
            "(adaptive_n_step_safe_action_threshold 必须在 [0,3] 范围内)"
        )

    adaptive_n_step_hunger_trigger = config.get(
        "adaptive_n_step_hunger_trigger",
        0.70,
    )
    if not (0.0 <= float(adaptive_n_step_hunger_trigger) <= 1.0):
        errors.append(
            "adaptive_n_step_hunger_trigger must be in [0, 1] "
            "(adaptive_n_step_hunger_trigger 必须在 [0,1] 范围内)"
        )
    
    # Grid dimensions
    width = config.get("width", 10)
    height = config.get("height", 10)
    if width < 3 or height < 3:
        errors.append(
            f"width and height must be >= 3, got width={width}, height={height} "
            f"(width 和 height 必须 >= 3)"
        )
    
    return errors


def ensure_valid_config(config: Mapping[str, Any]) -> None:
    """Raise a single error when config validation fails."""

    errors = validate_config(config)
    if not errors:
        return
    bullet_list = "\n".join(f"- {item}" for item in errors)
    raise ValueError(f"Invalid training config:\n{bullet_list}")


def validate_replay_stamping_capacity(config: Mapping[str, Any]) -> list[str]:
    """Check buffer capacity can hold the transitions a single episode may touch.

    Episode-outcome / aux labels are stamped at episode end onto replay slots.
    If ``num_envs * max_episode_steps`` exceeds ``buffer_size`` the ring can
    wrap mid-episode and the labels land on unrelated newer transitions, so the
    fleet's in-flight budget must fit inside the buffer. Kept out of the generic
    config validator on purpose: unit/smoke configs use small buffers but never
    train, while real training entry validates this explicitly.
    """

    if not (
        bool(config.get("use_episode_outcome_stratified_replay", False))
        or bool(config.get("use_failure_mode_aux_head", False))
        or bool(config.get("use_food_survival_aux_heads", False))
    ):
        return []
    buffer_size = int(config.get("buffer_size", 50000))
    min_capacity = int(config.get("num_envs", 256)) * int(
        config.get("max_episode_steps", 500)
    )
    if buffer_size >= min_capacity:
        return []
    return [
        f"buffer_size ({buffer_size}) must be >= num_envs * max_episode_steps "
        f"({min_capacity}) when episode-outcome/aux heads are enabled "
        "(开启 episode-outcome/aux 头时 buffer_size 必须足够大以避免环覆盖)"
    ]
