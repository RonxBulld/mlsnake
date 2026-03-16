"""Single-env training loop for DQN-family agents."""

from __future__ import annotations

import time
from typing import Any

from mlsnake.training.progress import emit_episode_end_progress, emit_step_progress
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
    start_t = time.perf_counter()

    while int(agent.global_step) < int(total_env_steps):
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
        if episode_end:
            try:
                reason = info.get("reason", None)
            except Exception:
                reason = None
            shaped_reward = float(
                agent._apply_episode_end_shaping(
                    base_reward,
                    ep_len=int(ep_len),
                    foods_this_ep=int(foods_this_ep),
                    ep_reward=float(ep_reward),
                    reason=reason,
                )
            )
            ep_reward += float(shaped_reward - base_reward)

        for tr in nstep.push(
            _StepItem(
                obs=obs,
                action=int(action),
                reward=float(shaped_reward),
                next_obs=next_obs,
                done=bool(terminal),
            )
        ):
            agent.buffer.add(tr)

        if episode_end:
            for tr in nstep.flush():
                agent.buffer.add(tr)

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
