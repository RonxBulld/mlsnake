"""Single-env training loop for Snake DQN agents.

English: Keep this file focused on the single-environment case and reusable
utilities.
中文：本文件聚焦单环境训练流程，通用 n-step/进度工具已拆分到独立模块。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional
import time

from .dqn_train_nstep import _NStepAdder, _StepItem
from .dqn_train_progress import _DqnTrainProgressMixin


class _DqnTrainSingleEnvMixin(_DqnTrainProgressMixin):
    """Mixin that provides the single-environment training loop."""

    # NOTE: Concrete agent must define:
    # - self.env, self.buffer, self.gamma, self.global_step, self.episode
    # - self.start_training, self.training_frequency
    # - self.act(), self._learn_step(), self._epsilon(), self._apply_episode_end_shaping()

    def _train_single_env(
        self,
        total_env_steps: int,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]],
        progress_interval: int,
    ) -> None:
        obs, _ = self.env.reset()
        ep_reward = 0.0
        foods_this_ep = 0
        ep_len = 0

        nstep = _NStepAdder(n_step=int(getattr(self, "n_step", 1)), gamma=float(self.gamma))
        # Whether time-limit truncation should be treated as a true terminal.
        # Default=True matches the episodic objective (foods within max_episode_steps).
        time_limit_is_terminal = bool(getattr(self.config, "time_limit_is_terminal", True))
        start_t = time.perf_counter()

        while int(self.global_step) < int(total_env_steps):
            action = int(self.act(obs))
            next_obs, reward, terminated, truncated, info = self.env.step(action)

            # Truncation semantics are configurable:
            # - time_limit_is_terminal=True  -> treat truncation as terminal (episodic horizon)
            # - time_limit_is_terminal=False -> bootstrap through time limit (continuing task)
            episode_end = bool(terminated or truncated)
            terminal = bool(terminated or (truncated and time_limit_is_terminal))

            # Update episode stats first so shaping sees the full episode.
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
                    self._apply_episode_end_shaping(
                        base_reward,
                        ep_len=int(ep_len),
                        foods_this_ep=int(foods_this_ep),
                        ep_reward=float(ep_reward),
                        reason=reason,
                    )
                )
                ep_reward += float(shaped_reward - base_reward)

            # n-step add (emit 0..k transitions).
            for tr in nstep.push(
                _StepItem(
                    obs=obs,
                    action=int(action),
                    reward=float(shaped_reward),
                    next_obs=next_obs,
                    done=bool(terminal),
                )
            ):
                self.buffer.add(tr)

            if episode_end:
                for tr in nstep.flush():
                    self.buffer.add(tr)

            obs = next_obs

            # Learn (frequency defined on env-step index).
            if int(self.global_step) >= int(self.start_training) and (
                int(self.global_step) % int(self.training_frequency) == 0
            ):
                self._learn_step()

            self.global_step += 1

            if progress_callback is not None and (
                int(self.global_step) % max(1, int(progress_interval)) == 0
            ):
                self._emit_step_progress(
                    progress_callback,
                    start_t=start_t,
                    total_env_steps=int(total_env_steps),
                    foods_this_ep=int(foods_this_ep),
                    ep_len=int(ep_len),
                    ep_return=float(ep_reward),
                )

            if episode_end:
                self.episode += 1
                try:
                    end_reason = info.get("reason", None)
                except Exception:
                    end_reason = None

                # Reset env AFTER we have flushed n-step and recorded end info.
                obs, _ = self.env.reset()

                if self.logger is not None:
                    try:
                        self.logger.add_scalar("episode/foods", int(foods_this_ep), int(self.global_step))
                        self.logger.add_scalar("episode/length", int(ep_len), int(self.global_step))
                        self.logger.add_scalar("episode/return", float(ep_reward), int(self.global_step))
                    except Exception:
                        pass

                try:
                    if hasattr(self.env, "episode_scores_history") and self.env.episode_scores_history:
                        max_foods_ever = int(max(self.env.episode_scores_history))
                    else:
                        max_foods_ever = int(foods_this_ep)
                except Exception:
                    max_foods_ever = int(foods_this_ep)

                self._emit_episode_end_progress(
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
