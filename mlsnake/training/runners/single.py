"""Single-env training loop for DQN-family agents."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from mlsnake.training.progress import emit_episode_end_progress, emit_step_progress
from mlsnake.training.action_mask import (
    epsilon_greedy_actions,
    log_action_safety_metrics,
    mask_application_probability,
    masked_epsilon_greedy_actions,
    safe_greedy_teacher_targets,
    summarize_action_safety,
    update_safety_aware_epsilon,
)
from mlsnake.training.episode_outcome import (
    log_episode_outcome_metrics,
    outcome_code_from_reason,
    summarize_episode_outcomes,
)
from mlsnake.training.stop_event import _stop_event
from mlsnake.training.replay_priority import (
    compute_hunger_priority_scale,
    log_replay_priority_metrics,
    summarize_priority_scales,
)
from mlsnake.training.runners.nstep import _NStepAdder, _StepItem


def train_single_env(
    agent: Any,
    env: Any,
    total_env_steps: int,
    progress_callback: Any,
    progress_interval: int,
) -> None:
    """Run the single-environment training loop for an algorithm instance."""

    obs, _ = env.reset()
    ep_reward = 0.0
    foods_this_ep = 0
    ep_len = 0

    nstep = _NStepAdder(n_step=int(agent.n_step), gamma=float(agent.gamma))
    time_limit_is_terminal = bool(agent.config.env.time_limit_is_terminal)
    agent_cfg = getattr(agent, "agent_config", getattr(agent.config, "agent", None))
    use_actions_mask = bool(getattr(agent_cfg, "use_actions_mask", False))
    use_safety_aware_epsilon = bool(getattr(agent_cfg, "use_safety_aware_epsilon", False))
    use_safe_greedy_distill = bool(getattr(agent_cfg, "use_safe_greedy_distill", False))
    use_state_conditional_cvar = bool(
        getattr(agent_cfg, "use_state_conditional_cvar", False)
    )
    use_hunger_priority_bias = bool(getattr(agent_cfg, "use_hunger_priority_bias", False))
    use_episode_outcome_metadata = bool(
        getattr(agent_cfg, "use_episode_outcome_stratified_replay", False)
    ) or bool(getattr(agent_cfg, "use_failure_mode_aux_head", False))
    episode_replay_indices: list[int] = []
    start_t = time.perf_counter()

    while int(agent.global_step) < int(total_env_steps):
        if _stop_event.is_set():  # SIGTERM received — exit cleanly
            break
        teacher_action = 0
        teacher_valid = False
        if (
            use_actions_mask
            or use_safety_aware_epsilon
            or use_safe_greedy_distill
            or use_state_conditional_cvar
        ):
            safety_info = env.action_safety_info()
            safe_mask = np.expand_dims(safety_info["safe_mask"], axis=0)
            hunger_ratio_batch = np.asarray(
                [safety_info["hunger_ratio"]],
                dtype=np.float32,
            )
            q_values = agent._q_values_batch(
                np.expand_dims(obs, axis=0),
                safe_mask=safe_mask,
                hunger_ratio=hunger_ratio_batch,
            )
            base_eps = float(agent._epsilon())
            agent._effective_epsilon = float(base_eps)
            if use_safe_greedy_distill:
                teacher_actions, teacher_valid_mask, _ = safe_greedy_teacher_targets(
                    q_values=q_values,
                    safe_mask=safe_mask,
                )
                teacher_action = int(teacher_actions.item())
                teacher_valid = bool(teacher_valid_mask.item())
            if use_actions_mask:
                mask_prob = mask_application_probability(
                    step=int(getattr(agent, "global_step", 0)),
                    start_prob=float(getattr(agent_cfg, "mask_apply_prob_start", 1.0)),
                    end_prob=float(getattr(agent_cfg, "mask_apply_prob_end", 1.0)),
                    start_step=int(getattr(agent_cfg, "mask_schedule_start_step", 0)),
                    end_step=int(getattr(agent_cfg, "mask_schedule_end_step", 0)),
                )
                apply_mask = bool(mask_prob >= 1.0 or (mask_prob > 0.0 and np.random.rand() < mask_prob))
                if apply_mask:
                    chosen, safety_stats = masked_epsilon_greedy_actions(
                        q_values=q_values,
                        epsilon=base_eps,
                        n_actions=int(agent.n_actions),
                        safe_mask=safe_mask,
                        hunger_ratio=hunger_ratio_batch,
                        mask_hunger_bias=bool(getattr(agent_cfg, "mask_hunger_bias", False)),
                        mask_hunger_ratio=float(getattr(agent_cfg, "mask_hunger_ratio", 0.70)),
                        mask_food_distance_bonus=float(
                            getattr(agent_cfg, "mask_food_distance_bonus", 0.15)
                        ),
                        distance_delta=np.expand_dims(safety_info["distance_delta"], axis=0),
                    )
                else:
                    safety_stats = summarize_action_safety(q_values=q_values, safe_mask=safe_mask)
                    safety_stats.pop("masked_step_rate", None)
                    chosen = epsilon_greedy_actions(
                        q_values=q_values,
                        epsilon=base_eps,
                        n_actions=int(agent.n_actions),
                    )
                safety_stats["mask_apply_rate"] = 1.0 if apply_mask else 0.0
            else:
                safety_stats = summarize_action_safety(q_values=q_values, safe_mask=safe_mask)
                safety_stats.pop("masked_step_rate", None)
                safety_eps = update_safety_aware_epsilon(
                    base_epsilon=base_eps,
                    greedy_unsafe_rate=float(safety_stats["greedy_unsafe_rate"]),
                    ema_value=getattr(agent, "_safety_epsilon_ema", None),
                    trigger_rate=float(getattr(agent_cfg, "safety_epsilon_trigger_rate", 0.08)),
                    epsilon_boost=float(getattr(agent_cfg, "safety_epsilon_boost", 0.10)),
                    epsilon_max=float(getattr(agent_cfg, "safety_epsilon_max", 0.14)),
                    ema_alpha=float(getattr(agent_cfg, "safety_epsilon_ema_alpha", 0.15)),
                )
                agent._safety_epsilon_ema = float(safety_eps.ema_greedy_unsafe_rate)
                agent._effective_epsilon = float(safety_eps.effective_epsilon)
                safety_stats["effective_epsilon"] = float(safety_eps.effective_epsilon)
                safety_stats["epsilon_boost"] = float(safety_eps.epsilon_boost)
                chosen = epsilon_greedy_actions(
                    q_values=q_values,
                    epsilon=float(safety_eps.effective_epsilon),
                    n_actions=int(agent.n_actions),
                )
            log_action_safety_metrics(agent, safety_stats)
            action = int(chosen.item())
        else:
            agent._effective_epsilon = float(agent._epsilon())
            action = int(agent.act(obs))
        next_obs, reward, terminated, truncated, info = env.step(action)

        episode_end = bool(terminated or truncated)
        terminal = bool(terminated or (truncated and time_limit_is_terminal))

        ep_len += 1
        if bool(info.get("ate_food", False)):
            foods_this_ep += 1

        base_reward = float(reward)
        ep_reward += base_reward

        shaped_reward = base_reward
        priority_scale = 1.0
        if use_hunger_priority_bias:
            priority_scale = compute_hunger_priority_scale(
                hunger_ratio=float(info.get("hunger_ratio", 0.0)),
                start_ratio=float(getattr(agent_cfg, "hunger_priority_start_ratio", 0.55)),
                max_scale=float(getattr(agent_cfg, "hunger_priority_max_scale", 1.25)),
                starvation_scale=float(getattr(agent_cfg, "starvation_priority_scale", 1.10)),
                end_reason=str(info.get("reason")) if info.get("reason") is not None else None,
            )
            log_replay_priority_metrics(
                agent,
                summarize_priority_scales(
                    priority_scales=[priority_scale],
                    starvation_mask=[str(info.get("reason")) == "starvation"],
                ),
            )

        for tr in nstep.push(
            _StepItem(
                obs=obs,
                action=int(action),
                reward=float(shaped_reward),
                next_obs=next_obs,
                done=bool(terminal),
                priority_scale=float(priority_scale),
                teacher_action=int(teacher_action),
                teacher_valid=bool(teacher_valid),
                next_safe_mask=info.get("next_safe_mask"),
                next_hunger_ratio=float(info.get("next_hunger_ratio", 0.0)),
                next_state_meta_valid=bool(info.get("next_state_meta_valid", False)),
            )
        ):
            replay_idx = agent.buffer.add(tr)
            if use_episode_outcome_metadata:
                episode_replay_indices.append(int(replay_idx))

        if episode_end:
            for tr in nstep.flush():
                replay_idx = agent.buffer.add(tr)
                if use_episode_outcome_metadata:
                    episode_replay_indices.append(int(replay_idx))

        obs = next_obs

        if int(agent.global_step) >= int(agent.start_training) and (
            int(agent.global_step) % int(agent.training_frequency) == 0
        ):
            agent._learn_step()

        agent.global_step += 1

        if progress_callback is not None and (
            int(agent.global_step) % max(1, int(progress_interval)) == 0
        ):
            emit_step_progress(
                agent,
                progress_callback,
                start_t=start_t,
                total_env_steps=int(total_env_steps),
                foods_this_ep=int(foods_this_ep),
                ep_len=int(ep_len),
                ep_return=float(ep_reward),
            )

        if episode_end:
            agent.episode += 1
            try:
                end_reason = info.get("reason", None)
            except Exception:
                end_reason = None
            if use_episode_outcome_metadata:
                outcome_code = outcome_code_from_reason(end_reason)
                outcome_valid = outcome_code > 0
                if episode_replay_indices:
                    agent.buffer.set_episode_outcomes(
                        episode_replay_indices,
                        outcome_code=outcome_code,
                        outcome_valid=outcome_valid,
                    )
                    log_episode_outcome_metrics(
                        agent,
                        summarize_episode_outcomes(
                            [outcome_code] * len(episode_replay_indices),
                            [outcome_valid] * len(episode_replay_indices),
                        ),
                    )
                episode_replay_indices.clear()

            obs, _ = env.reset()

            if agent.logger is not None:
                try:
                    agent.logger.add_scalar("episode/foods", int(foods_this_ep), int(agent.global_step))
                    agent.logger.add_scalar("episode/length", int(ep_len), int(agent.global_step))
                    agent.logger.add_scalar("episode/return", float(ep_reward), int(agent.global_step))
                except Exception:
                    pass

            try:
                if hasattr(env, "episode_scores_history") and env.episode_scores_history:
                    max_foods_ever = int(max(env.episode_scores_history))
                else:
                    max_foods_ever = int(foods_this_ep)
            except Exception:
                max_foods_ever = int(foods_this_ep)

            emit_episode_end_progress(
                agent,
                progress_callback,
                start_t=start_t,
                total_env_steps=int(total_env_steps),
                foods_this_ep=int(foods_this_ep),
                ep_len=int(ep_len),
                ep_return=float(ep_reward),
                end_reason=end_reason,
                max_foods_ever=int(max_foods_ever),
            )

            ep_reward = 0.0
            foods_this_ep = 0
            ep_len = 0
