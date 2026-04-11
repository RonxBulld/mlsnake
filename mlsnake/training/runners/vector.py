"""Vectorized env training loop for DQN-family agents."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from mlsnake.env import SnakeEnvSettings
from mlsnake.training.action_mask import log_action_safety_metrics, masked_epsilon_greedy_actions
from mlsnake.training.progress import emit_episode_end_progress, emit_step_progress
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

    start_t = time.perf_counter()
    n_actions = int(agent.n_actions)

    def _act_batch(obs_batch: np.ndarray) -> np.ndarray:
        if not use_actions_mask:
            eps = float(agent._epsilon())
            batch_size = int(obs_batch.shape[0])
            rnd = np.random.rand(batch_size)
            random_acts = np.random.randint(0, n_actions, size=batch_size, dtype=np.int64)
            if bool(np.all(rnd < eps)):
                return random_acts
            q = agent._q_values_batch(obs_batch)
            greedy = q.argmax(dim=1).detach().cpu().numpy().astype(np.int64)
            out = greedy
            if bool(np.any(rnd < eps)):
                out = out.copy()
                out[rnd < eps] = random_acts[rnd < eps]
            return out

        eps = float(agent._epsilon())
        q = agent._q_values_batch(obs_batch)
        safety_infos = venv.call("action_safety_info")
        safe_mask = torch.as_tensor(
            np.stack([info["safe_mask"] for info in safety_infos], axis=0),
            dtype=torch.bool,
            device=q.device,
        )
        distance_delta = torch.as_tensor(
            np.stack([info["distance_delta"] for info in safety_infos], axis=0),
            dtype=torch.float32,
            device=q.device,
        )
        hunger_ratio = torch.as_tensor(
            [info["hunger_ratio"] for info in safety_infos],
            dtype=torch.float32,
            device=q.device,
        )
        chosen, safety_stats = masked_epsilon_greedy_actions(
            q_values=q,
            epsilon=eps,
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
        log_action_safety_metrics(agent, safety_stats)
        return chosen.detach().cpu().numpy().astype(np.int64)

    try:
        while int(agent.global_step) < int(total_env_steps):
            if _stop_event.is_set():  # SIGTERM received — exit cleanly
                break
            actions = _act_batch(obs)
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
                    )
                ):
                    agent.buffer.add(tr)

                if bool(episode_ends[i]):
                    for tr in nstep_adders[i].flush():
                        agent.buffer.add(tr)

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
                for i in done_idx:
                    agent.episode += 1

                    end_reason = _extract_end_reason(infos, i)
                    if end_reason is None:
                        if bool(terms[i]):
                            end_reason = "terminal"
                        elif bool(truncs[i]):
                            end_reason = "time_limit"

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
    finally:
        try:
            venv.close()
        except Exception:
            pass
