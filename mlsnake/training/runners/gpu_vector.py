"""GPU-backed vector-environment training loop for DQN-family agents."""

from __future__ import annotations

import time
from typing import Any

import torch

from mlsnake.env.settings import RewardSettings
from mlsnake.env.tensor_snake_env import TensorSnakeEnv
from mlsnake.training.action_mask import log_action_safety_metrics, masked_epsilon_greedy_actions
from mlsnake.training.progress import SPSEstimator, emit_episode_end_progress, emit_step_progress
from mlsnake.training.runners.nstep import batched_nstep_return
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


def _act_batch(
    agent: Any,
    obs_batch: torch.Tensor,
    *,
    agent_cfg: Any | None = None,
    safe_mask: torch.Tensor | None = None,
    distance_delta: torch.Tensor | None = None,
    hunger_ratio: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float] | None]:
    """Vectorized epsilon-greedy action selection that stays on the device."""

    eps = float(agent._epsilon())
    q = agent._q_values_batch(obs_batch)
    if safe_mask is None:
        batch_size = int(obs_batch.shape[0])
        random_actions = torch.randint(0, int(agent.n_actions), (batch_size,), device=obs_batch.device)
        if eps <= 0.0:
            return q.argmax(dim=1).to(torch.int64), None

        random_mask = torch.rand((batch_size,), device=obs_batch.device) < eps
        if bool(torch.all(random_mask)):
            return random_actions, None

        greedy_actions = q.argmax(dim=1).to(torch.int64)
        return torch.where(random_mask, random_actions, greedy_actions), None

    chosen, stats = masked_epsilon_greedy_actions(
        q_values=q,
        epsilon=eps,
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
    return chosen, stats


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
        "counts": torch.zeros((n_envs,), dtype=torch.int64, device=obs_batch.device),
    }


def _record_batched_nstep(
    state: dict[str, torch.Tensor],
    obs: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    next_obs: torch.Tensor,
    dones: torch.Tensor,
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

    state["obs"][0].copy_(obs)
    state["actions"][0].copy_(actions)
    state["rewards"][0].copy_(rewards)
    state["next_obs"][0].copy_(next_obs)
    state["dones"][0].copy_(dones)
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
) -> None:
    """Emit every replay transition made available by the updated history window."""

    counts = state["counts"]
    n_step = int(state["obs"].shape[0])
    obs_batches: list[torch.Tensor] = []
    action_batches: list[torch.Tensor] = []
    reward_batches: list[torch.Tensor] = []
    next_obs_batches: list[torch.Tensor] = []
    done_batches: list[torch.Tensor] = []
    discount_batches: list[torch.Tensor] = []

    for start_idx in range(n_step):
        emit_mask = counts > start_idx
        if start_idx == (n_step - 1):
            emit_mask = emit_mask & (counts == n_step)
        else:
            emit_mask = emit_mask & episode_ends
        if not bool(emit_mask.any()):
            continue

        rewards_seq = torch.flip(state["rewards"][: start_idx + 1], dims=(0,))
        dones_seq = torch.flip(state["dones"][: start_idx + 1], dims=(0,))
        returns, effective_n, discounts = batched_nstep_return(
            rewards_seq,
            dones_seq,
            gamma=float(agent.gamma),
        )

        terminal_slots = (start_idx - effective_n + 1).to(dtype=torch.int64)
        next_obs = _gather_history_slot(state["next_obs"], terminal_slots)
        terminals = dones_seq.any(dim=0)

        obs_batches.append(state["obs"][start_idx, emit_mask])
        action_batches.append(state["actions"][start_idx, emit_mask])
        reward_batches.append(returns[emit_mask])
        next_obs_batches.append(next_obs[emit_mask])
        done_batches.append(terminals[emit_mask])
        discount_batches.append(discounts[emit_mask])

    if not obs_batches:
        return

    agent.buffer.add_batch(
        torch.cat(obs_batches, dim=0),
        torch.cat(action_batches, dim=0),
        torch.cat(reward_batches, dim=0),
        torch.cat(next_obs_batches, dim=0),
        torch.cat(done_batches, dim=0),
        torch.cat(discount_batches, dim=0),
    )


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
    )

    obs, _ = tenv.reset()
    n_envs = int(num_envs)
    ep_rewards = torch.zeros((n_envs,), dtype=torch.float32, device=agent.device)
    ep_lengths = torch.zeros((n_envs,), dtype=torch.int64, device=agent.device)
    ep_foods = torch.zeros((n_envs,), dtype=torch.int32, device=agent.device)
    n_step = int(agent.n_step)
    batched_nstep_state = None
    if n_step > 1:
        batched_nstep_state = _init_batched_nstep_state(obs, n_step)
    sps_est = SPSEstimator()
    start_t = time.perf_counter()
    agent_cfg = getattr(agent, "agent_config", getattr(agent.config, "agent", None))

    try:
        while int(agent.global_step) < int(total_env_steps):
            if _stop_event.is_set():
                break

            # One loop iteration equals ``num_envs`` environment transitions.
            # Action selection and env stepping stay on the tensor device.
            safety_stats = None
            if bool(getattr(agent_cfg, "use_actions_mask", False)):
                safety_info = tenv.action_safety_info()
                actions, safety_stats = _act_batch(
                    agent,
                    obs,
                    agent_cfg=agent_cfg,
                    safe_mask=safety_info["safe_mask"],
                    distance_delta=safety_info["distance_delta"],
                    hunger_ratio=safety_info["hunger_ratio"],
                )
            else:
                actions, safety_stats = _act_batch(agent, obs, agent_cfg=agent_cfg)
            if safety_stats is not None:
                log_action_safety_metrics(agent, safety_stats)
            next_obs, rewards, terms, truncs, infos = tenv.step(actions)

            episode_ends = terms | truncs
            terminals = episode_ends if time_limit_is_terminal else terms

            # Episode-side aggregates stay on the env device for cheap updates.
            ep_lengths += 1
            ep_rewards += rewards
            ep_foods += infos["ate_food"].to(torch.int32)

            shaped_rewards = rewards

            next_obs_buffer = _next_obs_for_replay(
                next_obs,
                infos["final_observation"],
                episode_ends,
                terminals,
                truncs,
                time_limit_is_terminal=time_limit_is_terminal,
            )

            if n_step <= 1:
                discounts = torch.full(
                    (n_envs,),
                    float(agent.gamma),
                    dtype=torch.float32,
                    device=agent.device,
                )
                agent.buffer.add_batch(
                    obs,
                    actions,
                    shaped_rewards,
                    next_obs_buffer,
                    terminals,
                    discounts,
                )
            else:
                _record_batched_nstep(
                    batched_nstep_state,
                    obs,
                    actions,
                    shaped_rewards,
                    next_obs_buffer,
                    terminals,
                )
                _emit_batched_nstep_replay(agent, batched_nstep_state, episode_ends)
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
    finally:
        # ``TensorSnakeEnv`` is resource-light, but we still mirror the
        # runner contract and close it during teardown.
        tenv.close()
