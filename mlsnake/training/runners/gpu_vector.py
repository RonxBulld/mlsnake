"""GPU-backed vector-environment training loop for DQN-family agents."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from mlsnake.env.settings import RewardSettings
from mlsnake.env.tensor_snake_env import TensorSnakeEnv
from mlsnake.state_conditioning import (
    resolve_effective_n_step,
    summarize_effective_n_step,
    summarize_state_conditional_cvar,
)
from mlsnake.training.action_mask import (
    epsilon_greedy_actions,
    log_action_safety_metrics,
    mask_application_probability,
    masked_epsilon_greedy_actions,
    safe_greedy_teacher_targets,
    summarize_action_safety,
    update_safety_aware_epsilon,
)
from mlsnake.training.progress import SPSEstimator, emit_episode_end_progress, emit_step_progress
from mlsnake.training.episode_outcome import (
    log_episode_outcome_metrics,
    outcome_codes_from_reason_codes,
    summarize_episode_outcomes,
)
from mlsnake.training.replay_priority import (
    compute_hunger_priority_scale_batch,
    log_replay_priority_metrics,
    summarize_priority_scales,
)
from mlsnake.training.runners.nstep import (
    batched_nstep_priority_scale,
    batched_nstep_return,
    batched_nstep_teacher_metadata,
)
from mlsnake.training.stop_event import _stop_event


def _count_learning_updates(
    *,
    base_step: int,
    batch_env_steps: int,
    start_training: int,
    frequency: int,
) -> int:
    """Count learn calls triggered by the per-env cadence inside one outer loop."""

    if int(batch_env_steps) <= 0:
        return 0
    if int(frequency) <= 0:
        raise ValueError(f"frequency must be positive, got {frequency}")

    first_step = max(int(base_step), int(start_training))
    last_step = int(base_step) + int(batch_env_steps) - 1
    if last_step < first_step:
        return 0

    first_learn = ((first_step + int(frequency) - 1) // int(frequency)) * int(frequency)
    if first_learn > last_step:
        return 0
    return 1 + (last_step - first_learn) // int(frequency)


def _q_values_batch_with_state(
    agent: Any,
    obs_batch: torch.Tensor,
    *,
    safe_mask: torch.Tensor | None = None,
    hunger_ratio: torch.Tensor | None = None,
) -> torch.Tensor:
    """Call ``agent._q_values_batch`` with state metadata when supported."""

    try:
        return agent._q_values_batch(
            obs_batch,
            safe_mask=safe_mask,
            hunger_ratio=hunger_ratio,
        )
    except TypeError:
        return agent._q_values_batch(obs_batch)


def _buffer_add_batch_compat(
    buffer: Any,
    obs: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    next_obs: torch.Tensor,
    dones: torch.Tensor,
    discounts: torch.Tensor,
    priority_scales: torch.Tensor,
    teacher_actions: torch.Tensor,
    teacher_valid: torch.Tensor,
    *,
    next_safe_masks: torch.Tensor,
    next_hunger_ratios: torch.Tensor,
    next_state_meta_valid: torch.Tensor,
) -> Any:
    """Call ``add_batch`` with Stage 12 metadata and fall back when unsupported."""

    try:
        return buffer.add_batch(
            obs,
            actions,
            rewards,
            next_obs,
            dones,
            discounts,
            priority_scales,
            teacher_actions,
            teacher_valid,
            next_safe_masks=next_safe_masks,
            next_hunger_ratios=next_hunger_ratios,
            next_state_meta_valid=next_state_meta_valid,
        )
    except TypeError:
        return buffer.add_batch(
            obs,
            actions,
            rewards,
            next_obs,
            dones,
            discounts,
            priority_scales,
            teacher_actions,
            teacher_valid,
        )


def _act_batch(
    agent: Any,
    obs_batch: torch.Tensor,
    *,
    agent_cfg: Any | None = None,
    safe_mask: torch.Tensor | None = None,
    distance_delta: torch.Tensor | None = None,
    hunger_ratio: torch.Tensor | None = None,
    distill_enabled: bool = False,
) -> tuple[torch.Tensor, dict[str, float] | None, torch.Tensor | None, torch.Tensor | None]:
    """Vectorized epsilon-greedy action selection that stays on the device."""

    base_eps = float(agent._epsilon())
    agent._effective_epsilon = float(base_eps)
    teacher_actions = None
    teacher_valid = None
    if safe_mask is None:
        q = agent._q_values_batch(obs_batch)
        return (
            epsilon_greedy_actions(
                q_values=q,
                epsilon=base_eps,
                n_actions=int(agent.n_actions),
            ),
            None,
            None,
            None,
        )

    q = _q_values_batch_with_state(
        agent,
        obs_batch,
        safe_mask=safe_mask,
        hunger_ratio=hunger_ratio,
    )
    state_cvar_stats = None
    if bool(getattr(agent_cfg, "use_state_conditional_cvar", False)) and hasattr(
        agent,
        "_effective_cvar_alpha",
    ):
        alpha = agent._effective_cvar_alpha(
            safe_mask=safe_mask,
            hunger_ratio=hunger_ratio,
            batch_size=int(obs_batch.shape[0]),
        )
        state_cvar_stats = summarize_state_conditional_cvar(
            effective_alpha=alpha,
            safe_mask=safe_mask,
            hunger_ratio=hunger_ratio,
            safe_action_threshold=int(
                getattr(agent_cfg, "state_cvar_safe_action_threshold", 0)
            ),
            hunger_trigger=float(
                getattr(agent_cfg, "state_cvar_hunger_trigger", 1.0)
            ),
        )

    if distill_enabled:
        teacher_actions, teacher_valid, _ = safe_greedy_teacher_targets(
            q_values=q,
            safe_mask=safe_mask,
        )

    if bool(getattr(agent_cfg, "use_actions_mask", False)):
        mask_prob = mask_application_probability(
            step=int(getattr(agent, "global_step", 0)),
            start_prob=float(getattr(agent_cfg, "mask_apply_prob_start", 1.0)),
            end_prob=float(getattr(agent_cfg, "mask_apply_prob_end", 1.0)),
            start_step=int(getattr(agent_cfg, "mask_schedule_start_step", 0)),
            end_step=int(getattr(agent_cfg, "mask_schedule_end_step", 0)),
        )
        apply_mask = bool(mask_prob >= 1.0 or (mask_prob > 0.0 and float(np.random.rand()) < mask_prob))
        if apply_mask:
            chosen, stats = masked_epsilon_greedy_actions(
                q_values=q,
                epsilon=base_eps,
                n_actions=int(agent.n_actions),
                safe_mask=safe_mask,
                hunger_ratio=hunger_ratio,
                mask_hunger_bias=bool(getattr(agent_cfg, "mask_hunger_bias", False)),
                mask_hunger_ratio=float(getattr(agent_cfg, "mask_hunger_ratio", 0.70)),
                mask_food_distance_bonus=float(
                    getattr(agent_cfg, "mask_food_distance_bonus", 0.15)
                ),
                distance_delta=distance_delta,
            )
        else:
            stats = summarize_action_safety(q_values=q, safe_mask=safe_mask)
            stats.pop("masked_step_rate", None)
            chosen = epsilon_greedy_actions(
                q_values=q,
                epsilon=base_eps,
                n_actions=int(agent.n_actions),
            )
        stats["mask_apply_rate"] = 1.0 if apply_mask else 0.0
        if state_cvar_stats is not None:
            stats.update(state_cvar_stats)
        return chosen, stats, teacher_actions, teacher_valid

    stats = summarize_action_safety(q_values=q, safe_mask=safe_mask)
    stats.pop("masked_step_rate", None)
    effective_eps = float(base_eps)
    if bool(getattr(agent_cfg, "use_safety_aware_epsilon", False)):
        safety_eps = update_safety_aware_epsilon(
            base_epsilon=base_eps,
            greedy_unsafe_rate=float(stats["greedy_unsafe_rate"]),
            ema_value=getattr(agent, "_safety_epsilon_ema", None),
            trigger_rate=float(getattr(agent_cfg, "safety_epsilon_trigger_rate", 0.08)),
            epsilon_boost=float(getattr(agent_cfg, "safety_epsilon_boost", 0.10)),
            epsilon_max=float(getattr(agent_cfg, "safety_epsilon_max", 0.14)),
            ema_alpha=float(getattr(agent_cfg, "safety_epsilon_ema_alpha", 0.15)),
        )
        agent._safety_epsilon_ema = float(safety_eps.ema_greedy_unsafe_rate)
        effective_eps = float(safety_eps.effective_epsilon)
        stats["effective_epsilon"] = float(safety_eps.effective_epsilon)
        stats["epsilon_boost"] = float(safety_eps.epsilon_boost)
    agent._effective_epsilon = float(effective_eps)

    chosen = epsilon_greedy_actions(
        q_values=q,
        epsilon=effective_eps,
        n_actions=int(agent.n_actions),
    )
    if state_cvar_stats is not None:
        stats.update(state_cvar_stats)
    return chosen, stats, teacher_actions, teacher_valid


def _next_obs_for_replay(
    next_obs: torch.Tensor,
    final_obs: torch.Tensor,
    episode_ends: torch.Tensor,
    terminals: torch.Tensor,
    truncs: torch.Tensor,
    *,
    time_limit_is_terminal: bool,
) -> torch.Tensor:
    """Select the observation that should be stored for bootstrapping."""

    if time_limit_is_terminal:
        return next_obs

    use_final = episode_ends & (~terminals) & truncs
    if not bool(use_final.any()):
        return next_obs
    return torch.where(use_final.view(-1, 1, 1, 1), final_obs, next_obs)


def _init_batched_nstep_state(obs_batch: torch.Tensor, n_step: int) -> dict[str, torch.Tensor]:
    """Allocate the small rolling history needed for vectorized n-step replay."""

    n_envs = int(obs_batch.shape[0])
    return {
        "obs": torch.zeros((n_step,) + tuple(obs_batch.shape), dtype=obs_batch.dtype, device=obs_batch.device),
        "actions": torch.zeros((n_step, n_envs), dtype=torch.int64, device=obs_batch.device),
        "rewards": torch.zeros((n_step, n_envs), dtype=torch.float32, device=obs_batch.device),
        "next_obs": torch.zeros((n_step,) + tuple(obs_batch.shape), dtype=obs_batch.dtype, device=obs_batch.device),
        "dones": torch.zeros((n_step, n_envs), dtype=torch.bool, device=obs_batch.device),
        "priority_scales": torch.ones((n_step, n_envs), dtype=torch.float32, device=obs_batch.device),
        "teacher_actions": torch.zeros((n_step, n_envs), dtype=torch.int64, device=obs_batch.device),
        "teacher_valid": torch.zeros((n_step, n_envs), dtype=torch.bool, device=obs_batch.device),
        "next_safe_masks": torch.zeros((n_step, n_envs, 3), dtype=torch.bool, device=obs_batch.device),
        "next_hunger_ratios": torch.zeros((n_step, n_envs), dtype=torch.float32, device=obs_batch.device),
        "next_state_meta_valid": torch.zeros((n_step, n_envs), dtype=torch.bool, device=obs_batch.device),
        "requested_n": torch.full((n_step, n_envs), n_step, dtype=torch.int64, device=obs_batch.device),
        "counts": torch.zeros((n_envs,), dtype=torch.int64, device=obs_batch.device),
    }


def _record_batched_nstep(
    state: dict[str, torch.Tensor],
    obs: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    next_obs: torch.Tensor,
    dones: torch.Tensor,
    priority_scales: torch.Tensor,
    teacher_actions: torch.Tensor,
    teacher_valid: torch.Tensor,
    next_safe_masks: torch.Tensor,
    next_hunger_ratios: torch.Tensor,
    next_state_meta_valid: torch.Tensor,
    requested_n: torch.Tensor,
) -> None:
    """Insert the newest step at slot zero and age the previous history."""

    n_step = int(state["obs"].shape[0])
    if n_step > 1:
        # ``n_step`` is intentionally small, so a local shift keeps the logic
        # clear without reintroducing a per-environment Python loop.
        state["obs"][1:].copy_(state["obs"][:-1].clone())
        state["actions"][1:].copy_(state["actions"][:-1].clone())
        state["rewards"][1:].copy_(state["rewards"][:-1].clone())
        state["next_obs"][1:].copy_(state["next_obs"][:-1].clone())
        state["dones"][1:].copy_(state["dones"][:-1].clone())
        state["priority_scales"][1:].copy_(state["priority_scales"][:-1].clone())
        state["teacher_actions"][1:].copy_(state["teacher_actions"][:-1].clone())
        state["teacher_valid"][1:].copy_(state["teacher_valid"][:-1].clone())
        state["next_safe_masks"][1:].copy_(state["next_safe_masks"][:-1].clone())
        state["next_hunger_ratios"][1:].copy_(state["next_hunger_ratios"][:-1].clone())
        state["next_state_meta_valid"][1:].copy_(state["next_state_meta_valid"][:-1].clone())
        state["requested_n"][1:].copy_(state["requested_n"][:-1].clone())

    state["obs"][0].copy_(obs)
    state["actions"][0].copy_(actions)
    state["rewards"][0].copy_(rewards)
    state["next_obs"][0].copy_(next_obs)
    state["dones"][0].copy_(dones)
    state["priority_scales"][0].copy_(priority_scales)
    state["teacher_actions"][0].copy_(teacher_actions)
    state["teacher_valid"][0].copy_(teacher_valid)
    state["next_safe_masks"][0].copy_(next_safe_masks)
    state["next_hunger_ratios"][0].copy_(next_hunger_ratios)
    state["next_state_meta_valid"][0].copy_(next_state_meta_valid)
    state["requested_n"][0].copy_(requested_n)
    state["counts"] = torch.clamp(state["counts"] + 1, max=n_step)


def _gather_history_slot(history: torch.Tensor, slot_indices: torch.Tensor) -> torch.Tensor:
    """Gather one time slot per environment from a newest-first history tensor."""

    view_shape = (1, int(slot_indices.shape[0])) + (1,) * (history.ndim - 2)
    gather_index = slot_indices.view(view_shape).expand((1, int(slot_indices.shape[0])) + tuple(history.shape[2:]))
    return history.gather(0, gather_index).squeeze(0)


def _emit_batched_nstep_replay(
    agent: Any,
    state: dict[str, torch.Tensor],
    episode_ends: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Emit every replay transition made available by the updated history window."""

    counts = state["counts"]
    n_step = int(state["obs"].shape[0])
    batch_ids = torch.arange(int(counts.shape[0]), device=counts.device, dtype=torch.int64)
    obs_batches: list[torch.Tensor] = []
    action_batches: list[torch.Tensor] = []
    reward_batches: list[torch.Tensor] = []
    next_obs_batches: list[torch.Tensor] = []
    done_batches: list[torch.Tensor] = []
    discount_batches: list[torch.Tensor] = []
    priority_scale_batches: list[torch.Tensor] = []
    teacher_action_batches: list[torch.Tensor] = []
    teacher_valid_batches: list[torch.Tensor] = []
    next_safe_mask_batches: list[torch.Tensor] = []
    next_hunger_ratio_batches: list[torch.Tensor] = []
    next_state_meta_valid_batches: list[torch.Tensor] = []
    env_id_batches: list[torch.Tensor] = []

    for start_idx in range(n_step):
        requested_n = state["requested_n"][start_idx].clamp_(1, start_idx + 1)
        emit_mask = (counts > start_idx) & (
            episode_ends | (requested_n == (start_idx + 1))
        )
        if not bool(emit_mask.any()):
            continue

        rewards_seq = torch.flip(state["rewards"][: start_idx + 1], dims=(0,))
        dones_seq = torch.flip(state["dones"][: start_idx + 1], dims=(0,))
        returns, effective_n, discounts = batched_nstep_return(
            rewards_seq,
            dones_seq,
            gamma=float(agent.gamma),
            requested_n=requested_n,
        )
        priority_scales = batched_nstep_priority_scale(
            torch.flip(state["priority_scales"][: start_idx + 1], dims=(0,)),
            effective_n,
        )
        teacher_actions, teacher_valid = batched_nstep_teacher_metadata(
            torch.flip(state["teacher_actions"][: start_idx + 1], dims=(0,)),
            torch.flip(state["teacher_valid"][: start_idx + 1], dims=(0,)),
            effective_n,
        )

        terminal_slots = (start_idx - effective_n + 1).to(dtype=torch.int64)
        next_obs = _gather_history_slot(state["next_obs"], terminal_slots)
        next_safe_masks = _gather_history_slot(state["next_safe_masks"], terminal_slots)
        next_hunger_ratios = _gather_history_slot(
            state["next_hunger_ratios"],
            terminal_slots,
        )
        next_state_meta_valid = _gather_history_slot(
            state["next_state_meta_valid"],
            terminal_slots,
        )
        terminals = dones_seq.any(dim=0)

        obs_batches.append(state["obs"][start_idx, emit_mask])
        action_batches.append(state["actions"][start_idx, emit_mask])
        reward_batches.append(returns[emit_mask])
        next_obs_batches.append(next_obs[emit_mask])
        done_batches.append(terminals[emit_mask])
        discount_batches.append(discounts[emit_mask])
        priority_scale_batches.append(priority_scales[emit_mask])
        teacher_action_batches.append(teacher_actions[emit_mask])
        teacher_valid_batches.append(teacher_valid[emit_mask])
        next_safe_mask_batches.append(next_safe_masks[emit_mask])
        next_hunger_ratio_batches.append(next_hunger_ratios[emit_mask])
        next_state_meta_valid_batches.append(next_state_meta_valid[emit_mask])
        env_id_batches.append(batch_ids[emit_mask])

    if not obs_batches:
        return None

    replay_indices = _buffer_add_batch_compat(
        agent.buffer,
        torch.cat(obs_batches, dim=0),
        torch.cat(action_batches, dim=0),
        torch.cat(reward_batches, dim=0),
        torch.cat(next_obs_batches, dim=0),
        torch.cat(done_batches, dim=0),
        torch.cat(discount_batches, dim=0),
        torch.cat(priority_scale_batches, dim=0),
        torch.cat(teacher_action_batches, dim=0),
        torch.cat(teacher_valid_batches, dim=0),
        next_safe_masks=torch.cat(next_safe_mask_batches, dim=0),
        next_hunger_ratios=torch.cat(next_hunger_ratio_batches, dim=0),
        next_state_meta_valid=torch.cat(next_state_meta_valid_batches, dim=0),
    )
    return replay_indices, torch.cat(env_id_batches, dim=0)


def train_gpu_vector_env(
    agent: Any,
    env: Any,
    total_env_steps: int,
    *,
    num_envs: int,
    progress_callback: Any,
    progress_interval: int,
) -> None:
    """Run the training loop with a batched tensor environment on ``agent.device``."""

    del env  # Specs are already baked into the agent; the GPU env is built here.

    # Build the tensor env from config instead of reusing the CPU preview env.
    env_cfg = agent.config.env
    reward_settings = RewardSettings.from_source(agent.config.reward, agent.config.env)
    time_limit_is_terminal = bool(env_cfg.time_limit_is_terminal)

    tenv = TensorSnakeEnv(
        num_envs=int(num_envs),
        width=int(env_cfg.width),
        height=int(env_cfg.height),
        max_episode_steps=int(env_cfg.max_episode_steps),
        max_starvation_steps=int(env_cfg.max_starvation_steps),
        device=agent.device,
        frame_stack=int(env_cfg.frame_stack),
        seed=int(env_cfg.env_seed),
        reward_settings=reward_settings,
        use_reachability_channel=bool(
            getattr(
                getattr(agent.config, "agent", None),
                "use_reachability_channel",
                False,
            ),
        ),
    )

    obs, _ = tenv.reset()
    n_envs = int(num_envs)
    ep_rewards = torch.zeros((n_envs,), dtype=torch.float32, device=agent.device)
    ep_lengths = torch.zeros((n_envs,), dtype=torch.int64, device=agent.device)
    ep_foods = torch.zeros((n_envs,), dtype=torch.int32, device=agent.device)
    sps_est = SPSEstimator()
    start_t = time.perf_counter()
    agent_cfg = getattr(agent, "agent_config", getattr(agent.config, "agent", None))
    adaptive_n_step_enabled = bool(getattr(agent_cfg, "use_adaptive_n_step", False))
    rollout_n_step = int(agent.n_step)
    if adaptive_n_step_enabled:
        rollout_n_step = max(
            rollout_n_step,
            int(getattr(agent_cfg, "adaptive_n_step_open", rollout_n_step)),
        )
    batched_nstep_state = None
    if rollout_n_step > 1:
        batched_nstep_state = _init_batched_nstep_state(obs, rollout_n_step)
    use_safety_info = bool(getattr(agent_cfg, "use_actions_mask", False)) or bool(
        getattr(agent_cfg, "use_safety_aware_epsilon", False)
    )
    use_safety_info = use_safety_info or bool(
        getattr(agent_cfg, "use_state_conditional_cvar", False)
    )
    use_safe_greedy_distill = bool(getattr(agent_cfg, "use_safe_greedy_distill", False))
    use_safety_info = use_safety_info or use_safe_greedy_distill
    use_safety_info = use_safety_info or adaptive_n_step_enabled
    use_hunger_priority_bias = bool(getattr(agent_cfg, "use_hunger_priority_bias", False))
    use_episode_outcome_metadata = bool(
        getattr(agent_cfg, "use_episode_outcome_stratified_replay", False)
    ) or bool(getattr(agent_cfg, "use_failure_mode_aux_head", False))
    episode_replay_indices = [[] for _ in range(n_envs)] if use_episode_outcome_metadata else None

    try:
        while int(agent.global_step) < int(total_env_steps):
            if _stop_event.is_set():
                break

            # One loop iteration equals ``num_envs`` environment transitions.
            # Action selection and env stepping stay on the tensor device.
            safety_stats = None
            safety_info = None
            teacher_actions = None
            teacher_valid = None
            if use_safety_info:
                safety_info = tenv.action_safety_info()
                actions, safety_stats, teacher_actions, teacher_valid = _act_batch(
                    agent,
                    obs,
                    agent_cfg=agent_cfg,
                    safe_mask=safety_info["safe_mask"],
                    distance_delta=safety_info["distance_delta"],
                    hunger_ratio=safety_info["hunger_ratio"],
                    distill_enabled=use_safe_greedy_distill,
                )
            else:
                actions, safety_stats, teacher_actions, teacher_valid = _act_batch(
                    agent,
                    obs,
                    agent_cfg=agent_cfg,
                )
            if safety_stats is not None:
                log_action_safety_metrics(agent, safety_stats)
                if agent.logger is not None:
                    try:
                        state_metric_tags = {
                            "state_cvar_alpha_mean": "policy/state_cvar_alpha_mean",
                            "state_cvar_closed_rate": "policy/state_cvar_closed_rate",
                            "state_cvar_low_safe_rate": "policy/state_cvar_low_safe_rate",
                            "state_cvar_hunger_trigger_rate": "policy/state_cvar_hunger_trigger_rate",
                        }
                        for key, tag in state_metric_tags.items():
                            if key in safety_stats:
                                agent.logger.add_scalar(
                                    tag,
                                    float(safety_stats[key]),
                                    int(agent.global_step),
                                )
                    except Exception:
                        pass
            next_obs, rewards, terms, truncs, infos = tenv.step(actions)

            episode_ends = terms | truncs
            terminals = episode_ends if time_limit_is_terminal else terms

            # Episode-side aggregates stay on the env device for cheap updates.
            ep_lengths += 1
            ep_rewards += rewards
            ep_foods += infos["ate_food"].to(torch.int32)

            shaped_rewards = rewards
            if use_hunger_priority_bias:
                priority_scales = compute_hunger_priority_scale_batch(
                    hunger_ratio=infos["hunger_ratio"],
                    starvation_mask=infos["starvation"],
                    start_ratio=float(getattr(agent_cfg, "hunger_priority_start_ratio", 0.55)),
                    max_scale=float(getattr(agent_cfg, "hunger_priority_max_scale", 1.25)),
                    starvation_scale=float(getattr(agent_cfg, "starvation_priority_scale", 1.10)),
                )
                log_replay_priority_metrics(
                    agent,
                    summarize_priority_scales(
                        priority_scales=priority_scales,
                        starvation_mask=infos["starvation"],
                    ),
                )
            else:
                priority_scales = torch.ones((n_envs,), dtype=torch.float32, device=agent.device)
            if teacher_actions is None:
                teacher_actions = torch.zeros((n_envs,), dtype=torch.int64, device=agent.device)
            if teacher_valid is None:
                teacher_valid = torch.zeros((n_envs,), dtype=torch.bool, device=agent.device)
            if adaptive_n_step_enabled:
                effective_n = resolve_effective_n_step(
                    default_n_step=int(agent.n_step),
                    use_adaptive_n_step=True,
                    safe_mask=None if safety_info is None else safety_info["safe_mask"],
                    hunger_ratio=None if safety_info is None else safety_info["hunger_ratio"],
                    adaptive_n_step_open=int(
                        getattr(agent_cfg, "adaptive_n_step_open", int(agent.n_step))
                    ),
                    adaptive_n_step_risk=int(
                        getattr(agent_cfg, "adaptive_n_step_risk", int(agent.n_step))
                    ),
                    safe_action_threshold=int(
                        getattr(agent_cfg, "adaptive_n_step_safe_action_threshold", 0)
                    ),
                    hunger_trigger=float(
                        getattr(agent_cfg, "adaptive_n_step_hunger_trigger", 1.0)
                    ),
                    batch_size=n_envs,
                    device=agent.device,
                )
                if agent.logger is not None:
                    try:
                        effective_n_stats = summarize_effective_n_step(
                            effective_n,
                            risk_n_step=int(
                                getattr(agent_cfg, "adaptive_n_step_risk", int(agent.n_step))
                            ),
                        )
                        agent.logger.add_scalar(
                            "replay/effective_n_mean",
                            float(effective_n_stats["effective_n_mean"]),
                            int(agent.global_step),
                        )
                        agent.logger.add_scalar(
                            "replay/effective_n_risk_rate",
                            float(effective_n_stats["effective_n_risk_rate"]),
                            int(agent.global_step),
                        )
                    except Exception:
                        pass
            else:
                effective_n = torch.full(
                    (n_envs,),
                    int(agent.n_step),
                    dtype=torch.int64,
                    device=agent.device,
                )

            next_obs_buffer = _next_obs_for_replay(
                next_obs,
                infos["final_observation"],
                episode_ends,
                terminals,
                truncs,
                time_limit_is_terminal=time_limit_is_terminal,
            )

            if rollout_n_step <= 1:
                discounts = torch.full(
                    (n_envs,),
                    float(agent.gamma),
                    dtype=torch.float32,
                    device=agent.device,
                )
                replay_indices = _buffer_add_batch_compat(
                    agent.buffer,
                    obs,
                    actions,
                    shaped_rewards,
                    next_obs_buffer,
                    terminals,
                    discounts,
                    priority_scales,
                    teacher_actions,
                    teacher_valid,
                    next_safe_masks=infos["next_safe_mask"],
                    next_hunger_ratios=infos["next_hunger_ratio"],
                    next_state_meta_valid=infos["next_state_meta_valid"],
                )
                if episode_replay_indices is not None:
                    for env_idx, replay_idx in enumerate(replay_indices.detach().cpu().tolist()):
                        episode_replay_indices[env_idx].append(int(replay_idx))
            else:
                _record_batched_nstep(
                    batched_nstep_state,
                    obs,
                    actions,
                    shaped_rewards,
                    next_obs_buffer,
                    terminals,
                    priority_scales,
                    teacher_actions,
                    teacher_valid,
                    infos["next_safe_mask"],
                    infos["next_hunger_ratio"],
                    infos["next_state_meta_valid"],
                    effective_n,
                )
                emitted = _emit_batched_nstep_replay(agent, batched_nstep_state, episode_ends)
                if episode_replay_indices is not None and emitted is not None:
                    replay_indices, env_ids = emitted
                    for replay_idx, env_idx in zip(
                        replay_indices.detach().cpu().tolist(),
                        env_ids.detach().cpu().tolist(),
                    ):
                        episode_replay_indices[int(env_idx)].append(int(replay_idx))
                batched_nstep_state["counts"] = torch.where(
                    episode_ends,
                    torch.zeros_like(batched_nstep_state["counts"]),
                    batched_nstep_state["counts"],
                )

            # Learning cadence still follows per-env global-step accounting.
            base = int(agent.global_step)
            learn_calls = _count_learning_updates(
                base_step=base,
                batch_env_steps=n_envs,
                start_training=int(agent.start_training),
                frequency=int(agent.training_frequency),
            )
            for _ in range(learn_calls):
                agent._learn_step()

            agent.global_step += n_envs
            obs = next_obs

            # Progress sampling uses the updated global step after the batch.
            # Step progress stays batch-level, matching the CPU vector runner.
            if progress_callback is not None and (int(agent.global_step) % max(1, int(progress_interval)) == 0):
                emit_step_progress(
                    agent,
                    progress_callback,
                    start_t=start_t,
                    total_env_steps=int(total_env_steps),
                    foods_this_ep=0,
                    ep_len=0,
                    ep_return=0.0,
                    sps_estimator=sps_est,
                )

            if bool(episode_ends.any()):
                replay_outcome_codes = None
                replay_outcome_valid = None
                if episode_replay_indices is not None:
                    replay_outcome_codes, replay_outcome_valid = outcome_codes_from_reason_codes(
                        infos["reason_codes"]
                    )
                stamped_codes: list[int] = []
                stamped_valid: list[bool] = []

                # Bulk-transfer all done-env stats in one go to avoid
                # per-env CUDA syncs (~7 syncs/env → 5 syncs total).
                done_mask = episode_ends
                done_indices_gpu = torch.nonzero(done_mask, as_tuple=False).flatten()
                done_foods_cpu = ep_foods[done_indices_gpu].cpu()
                done_lengths_cpu = ep_lengths[done_indices_gpu].cpu()
                done_rewards_cpu = ep_rewards[done_indices_gpu].cpu()
                done_terms_cpu = terms[done_indices_gpu].cpu()
                done_idx = done_indices_gpu.cpu().tolist()
                max_foods_ever = int(done_foods_cpu.max().item()) if done_foods_cpu.numel() > 0 else 0

                # Episode-end logging remains per-env so the rest of the
                # training UX does not need a backend-specific code path.
                for j, i in enumerate(done_idx):
                    agent.episode += 1
                    if episode_replay_indices is not None:
                        code = int(replay_outcome_codes[i].item())
                        valid = bool(replay_outcome_valid[i].item())
                        if episode_replay_indices[i]:
                            agent.buffer.set_episode_outcomes(
                                episode_replay_indices[i],
                                outcome_code=code,
                                outcome_valid=valid,
                            )
                            stamped_codes.extend([code] * len(episode_replay_indices[i]))
                            stamped_valid.extend([valid] * len(episode_replay_indices[i]))
                        episode_replay_indices[i].clear()

                    end_reason = infos["reason"][i]
                    if end_reason is None:
                        end_reason = "terminal" if bool(done_terms_cpu[j]) else "time_limit"

                    foods_val = int(done_foods_cpu[j])
                    len_val = int(done_lengths_cpu[j])
                    ret_val = float(done_rewards_cpu[j])

                    if agent.logger is not None:
                        try:
                            agent.logger.add_scalar("episode/foods", foods_val, int(agent.global_step))
                            agent.logger.add_scalar("episode/length", len_val, int(agent.global_step))
                            agent.logger.add_scalar("episode/return", ret_val, int(agent.global_step))
                        except Exception:
                            pass

                    # Emit one progress event per finished episode, just like
                    # the existing single-env and CPU-vector runners.
                    emit_episode_end_progress(
                        agent,
                        progress_callback,
                        start_t=start_t,
                        total_env_steps=int(total_env_steps),
                        foods_this_ep=foods_val,
                        ep_len=len_val,
                        ep_return=ret_val,
                        end_reason=end_reason,
                        max_foods_ever=max_foods_ever,
                        sps_estimator=sps_est,
                    )

                    ep_rewards[i] = 0.0
                    ep_lengths[i] = 0
                    ep_foods[i] = 0

                if stamped_valid:
                    log_episode_outcome_metrics(
                        agent,
                        summarize_episode_outcomes(stamped_codes, stamped_valid),
                    )
    finally:
        # ``TensorSnakeEnv`` is resource-light, but we still mirror the
        # runner contract and close it during teardown.
        tenv.close()
