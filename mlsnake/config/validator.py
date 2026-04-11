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
