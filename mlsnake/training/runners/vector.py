"""Vectorized env training loop for DQN-family agents."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from mlsnake.env import SnakeEnvSettings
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
from mlsnake.training.progress import emit_episode_end_progress, emit_step_progress
from mlsnake.training.replay_priority import (
    compute_hunger_priority_scale,
    log_replay_priority_metrics,
    summarize_priority_scales,
)
from mlsnake.training.stop_event import _stop_event
from mlsnake.training.runners.nstep import _NStepAdder, _StepItem
from mlsnake.training.runners.vector_info import (
    _extract_ate_food,
    _extract_end_reason,
    _extract_final_observation,
)


def train_vector_env(
    agent: Any,
    env: Any,
    total_env_steps: int,
    *,
    num_envs: int,
    backend: str,
    shared_memory: bool,
    progress_callback: Any,
    progress_interval: int,
) -> None:
    """Run the vector-environment training loop for an algorithm instance."""

    from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv

    time_limit_is_terminal = bool(agent.config.env.time_limit_is_terminal)

    base_seed = int(agent.config.env.env_seed)
    base_config = agent.config.with_overrides(
        render=False,
        auto_plot_food_curve=False,
    )

    def make_env(i: int):
        def _thunk():
            env_config = base_config.with_overrides(env_seed=int(base_seed + i))
            env_settings = SnakeEnvSettings.from_sources(env_config.env, env_config.reward)
            return env.__class__(env_settings)

        return _thunk

    env_fns = [make_env(i) for i in range(int(num_envs))]
    if str(backend).lower() == "sync":
        venv = SyncVectorEnv(env_fns)
    else:
        try:
            venv = AsyncVectorEnv(env_fns, shared_memory=bool(shared_memory))
        except (PermissionError, OSError) as exc:
            print(
                f"[train_vector_env] AsyncVectorEnv init failed "
                f"({type(exc).__name__}: {exc}); falling back to SyncVectorEnv."
            )
            venv = SyncVectorEnv(env_fns)

    obs, _infos = venv.reset()
    n_envs = int(num_envs)

    ep_rewards = np.zeros((n_envs,), dtype=np.float32)
    ep_lengths = np.zeros((n_envs,), dtype=np.int64)
    ep_foods = np.zeros((n_envs,), dtype=np.int32)
    nstep_adders = [_NStepAdder(n_step=int(agent.n_step), gamma=float(agent.gamma)) for _ in range(n_envs)]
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
    episode_replay_indices = [[] for _ in range(n_envs)] if use_episode_outcome_metadata else None

    start_t = time.perf_counter()
    n_actions = int(agent.n_actions)

    def _act_batch(obs_batch: np.ndarray) -> np.ndarray:
        base_eps = float(agent._epsilon())
        agent._effective_epsilon = float(base_eps)
        if (
            not use_actions_mask
            and not use_safety_aware_epsilon
            and not use_safe_greedy_distill
            and not use_state_conditional_cvar
        ):
            batch_size = int(obs_batch.shape[0])
            rnd = np.random.rand(batch_size)
            random_acts = np.random.randint(0, n_actions, size=batch_size, dtype=np.int64)
            if bool(np.all(rnd < base_eps)):
                return random_acts, None, None
            q = agent._q_values_batch(obs_batch)
            greedy = q.argmax(dim=1).detach().cpu().numpy().astype(np.int64)
            out = greedy
            if bool(np.any(rnd < base_eps)):
                out = out.copy()
                out[rnd < base_eps] = random_acts[rnd < base_eps]
            return out, None, None

        safety_infos = venv.call("action_safety_info")
        safe_mask = torch.as_tensor(
            np.stack([info["safe_mask"] for info in safety_infos], axis=0),
            dtype=torch.bool,
            device=agent.device,
        )
        distance_delta = torch.as_tensor(
            np.stack([info["distance_delta"] for info in safety_infos], axis=0),
            dtype=torch.float32,
            device=agent.device,
        )
        hunger_ratio = torch.as_tensor(
            [info["hunger_ratio"] for info in safety_infos],
            dtype=torch.float32,
            device=agent.device,
        )
        q = agent._q_values_batch(
            obs_batch,
            safe_mask=safe_mask,
            hunger_ratio=hunger_ratio,
        )
        teacher_actions = None
        teacher_valid = None
        if use_safe_greedy_distill:
            teacher_actions, teacher_valid, _ = safe_greedy_teacher_targets(
                q_values=q,
                safe_mask=safe_mask,
            )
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
                    q_values=q,
                    epsilon=base_eps,
                    n_actions=n_actions,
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
                safety_stats = summarize_action_safety(q_values=q, safe_mask=safe_mask)
                safety_stats.pop("masked_step_rate", None)
                chosen = epsilon_greedy_actions(
                    q_values=q,
                    epsilon=base_eps,
                    n_actions=n_actions,
                )
            safety_stats["mask_apply_rate"] = 1.0 if apply_mask else 0.0
        else:
            safety_stats = summarize_action_safety(q_values=q, safe_mask=safe_mask)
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
                q_values=q,
                epsilon=float(safety_eps.effective_epsilon),
                n_actions=n_actions,
            )
        log_action_safety_metrics(agent, safety_stats)
        teacher_actions_np = None if teacher_actions is None else teacher_actions.detach().cpu().numpy().astype(np.int64)
        teacher_valid_np = None if teacher_valid is None else teacher_valid.detach().cpu().numpy().astype(bool)
        return chosen.detach().cpu().numpy().astype(np.int64), teacher_actions_np, teacher_valid_np

    try:
        while int(agent.global_step) < int(total_env_steps):
            if _stop_event.is_set():  # SIGTERM received — exit cleanly
                break
            actions, teacher_actions_batch, teacher_valid_batch = _act_batch(obs)
            next_obs, rewards, terms, truncs, infos = venv.step(actions)

            episode_ends = np.logical_or(terms, truncs)
            if time_limit_is_terminal:
                terminals = np.logical_or(terms, truncs)
            else:
                terminals = np.asarray(terms, dtype=bool)

            for i in range(n_envs):
                base_reward = float(rewards[i])
                ep_lengths[i] += 1
                ep_rewards[i] += base_reward

                if _extract_ate_food(infos, i):
                    ep_foods[i] += 1

                shaped_reward = base_reward
                end_reason = None
                if bool(episode_ends[i]):
                    end_reason = _extract_end_reason(infos, i)
                priority_scale = 1.0
                if use_hunger_priority_bias:
                    hunger_ratio_val = 0.0
                    try:
                        if isinstance(infos, dict) and "hunger_ratio" in infos and infos["hunger_ratio"] is not None:
                            hunger_ratio_val = float(infos["hunger_ratio"][i])
                    except Exception:
                        hunger_ratio_val = 0.0
                    priority_scale = compute_hunger_priority_scale(
                        hunger_ratio=hunger_ratio_val,
                        start_ratio=float(getattr(agent_cfg, "hunger_priority_start_ratio", 0.55)),
                        max_scale=float(getattr(agent_cfg, "hunger_priority_max_scale", 1.25)),
                        starvation_scale=float(getattr(agent_cfg, "starvation_priority_scale", 1.10)),
                        end_reason=str(end_reason) if end_reason is not None else None,
                    )

                teacher_action = 0
                teacher_valid = False
                if teacher_actions_batch is not None and teacher_valid_batch is not None:
                    teacher_action = int(teacher_actions_batch[i])
                    teacher_valid = bool(teacher_valid_batch[i])

                next_obs_for_buffer = next_obs[i]
                if (not time_limit_is_terminal) and bool(episode_ends[i]) and (
                    not bool(terminals[i])
                ) and bool(truncs[i]):
                    next_obs_for_buffer = _extract_final_observation(
                        infos,
                        i,
                        next_obs_for_buffer,
                    )

                for tr in nstep_adders[i].push(
                    _StepItem(
                        obs=obs[i],
                        action=int(actions[i]),
                        reward=float(shaped_reward),
                        next_obs=next_obs_for_buffer,
                        done=bool(terminals[i]),
                        priority_scale=float(priority_scale),
                        teacher_action=int(teacher_action),
                        teacher_valid=bool(teacher_valid),
                        next_safe_mask=(
                            None
                            if not isinstance(infos, dict) or "next_safe_mask" not in infos
                            else np.asarray(infos["next_safe_mask"][i], dtype=bool)
                        ),
                        next_hunger_ratio=(
                            float(infos["next_hunger_ratio"][i])
                            if isinstance(infos, dict) and "next_hunger_ratio" in infos
                            else 0.0
                        ),
                        next_state_meta_valid=(
                            bool(infos["next_state_meta_valid"][i])
                            if isinstance(infos, dict) and "next_state_meta_valid" in infos
                            else False
                        ),
                    )
                ):
                    replay_idx = agent.buffer.add(tr)
                    if episode_replay_indices is not None:
                        episode_replay_indices[i].append(int(replay_idx))

                if bool(episode_ends[i]):
                    for tr in nstep_adders[i].flush():
                        replay_idx = agent.buffer.add(tr)
                        if episode_replay_indices is not None:
                            episode_replay_indices[i].append(int(replay_idx))

            if use_hunger_priority_bias:
                scales: list[float] = []
                starvation_flags: list[bool] = []
                for i in range(n_envs):
                    reason = _extract_end_reason(infos, i) if bool(episode_ends[i]) else None
                    starvation_flags.append(str(reason) == "starvation")
                    hunger_ratio_val = 0.0
                    try:
                        if isinstance(infos, dict) and "hunger_ratio" in infos and infos["hunger_ratio"] is not None:
                            hunger_ratio_val = float(infos["hunger_ratio"][i])
                    except Exception:
                        hunger_ratio_val = 0.0
                    scales.append(
                        compute_hunger_priority_scale(
                            hunger_ratio=hunger_ratio_val,
                            start_ratio=float(getattr(agent_cfg, "hunger_priority_start_ratio", 0.55)),
                            max_scale=float(getattr(agent_cfg, "hunger_priority_max_scale", 1.25)),
                            starvation_scale=float(getattr(agent_cfg, "starvation_priority_scale", 1.10)),
                            end_reason=str(reason) if reason is not None else None,
                        )
                    )
                log_replay_priority_metrics(
                    agent,
                    summarize_priority_scales(priority_scales=scales, starvation_mask=starvation_flags),
                )

            base = int(agent.global_step)
            for k in range(n_envs):
                step_i = base + k
                if step_i >= int(agent.start_training) and (
                    step_i % int(agent.training_frequency) == 0
                ):
                    agent._learn_step()

            agent.global_step += n_envs
            obs = next_obs

            if progress_callback is not None and (
                int(agent.global_step) % max(1, int(progress_interval)) == 0
            ):
                emit_step_progress(
                    agent,
                    progress_callback,
                    start_t=start_t,
                    total_env_steps=int(total_env_steps),
                    foods_this_ep=0,
                    ep_len=0,
                    ep_return=0.0,
                )

            if bool(np.any(episode_ends)):
                done_idx = np.where(episode_ends)[0].tolist()
                stamped_codes: list[int] = []
                stamped_valid: list[bool] = []
                for i in done_idx:
                    agent.episode += 1

                    end_reason = _extract_end_reason(infos, i)
                    if end_reason is None:
                        if bool(terms[i]):
                            end_reason = "terminal"
                        elif bool(truncs[i]):
                            end_reason = "time_limit"
                    if episode_replay_indices is not None:
                        outcome_code = outcome_code_from_reason(end_reason)
                        outcome_valid = outcome_code > 0
                        if episode_replay_indices[i]:
                            agent.buffer.set_episode_outcomes(
                                episode_replay_indices[i],
                                outcome_code=outcome_code,
                                outcome_valid=outcome_valid,
                            )
                            stamped_codes.extend([outcome_code] * len(episode_replay_indices[i]))
                            stamped_valid.extend([outcome_valid] * len(episode_replay_indices[i]))
                        episode_replay_indices[i].clear()

                    if agent.logger is not None:
                        try:
                            agent.logger.add_scalar(
                                "episode/foods",
                                int(ep_foods[i]),
                                int(agent.global_step),
                            )
                            agent.logger.add_scalar(
                                "episode/length",
                                int(ep_lengths[i]),
                                int(agent.global_step),
                            )
                            agent.logger.add_scalar(
                                "episode/return",
                                float(ep_rewards[i]),
                                int(agent.global_step),
                            )
                        except Exception:
                            pass

                    try:
                        max_foods_ever = int(np.max(ep_foods))
                    except Exception:
                        max_foods_ever = int(ep_foods[i])

                    emit_episode_end_progress(
                        agent,
                        progress_callback,
                        start_t=start_t,
                        total_env_steps=int(total_env_steps),
                        foods_this_ep=int(ep_foods[i]),
                        ep_len=int(ep_lengths[i]),
                        ep_return=float(ep_rewards[i]),
                        end_reason=end_reason,
                        max_foods_ever=int(max_foods_ever),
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
        try:
            venv.close()
        except Exception:
            pass
