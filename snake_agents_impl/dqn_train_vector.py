"""Vectorized env training loop for Snake DQN agents.

English: Multi-env sampling is critical for GPU utilization, but it also
introduces tricky edge cases (autoreset + final_observation on truncation).
中文：多环境采样能显著提升吞吐，但要正确处理 autoreset 与 time_limit 截断的 final_observation。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional
import time

import numpy as np

from .dqn_train_nstep import _NStepAdder, _StepItem
from .dqn_train_progress import _DqnTrainProgressMixin
from .dqn_train_vector_info import _extract_ate_food, _extract_end_reason, _extract_final_observation


class _DqnTrainVectorEnvMixin(_DqnTrainProgressMixin):
    """Mixin that provides the vector-environment training loop."""

    # NOTE: Concrete agent must define:
    # - self.env, self.buffer, self.gamma, self.global_step, self.episode, self.config
    # - self.start_training, self.training_frequency
    # - self._q_values_batch(), self._learn_step(), self._epsilon(), self._apply_episode_end_shaping()

    def _train_vector_env(
        self,
        total_env_steps: int,
        num_envs: int,
        backend: str,
        shared_memory: bool,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]],
        progress_interval: int,
    ) -> None:
        from argparse import Namespace
        from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv

        # Whether time-limit truncation should be treated as a true terminal.
        # Default=True matches the episodic objective (foods within max_episode_steps).
        time_limit_is_terminal = bool(getattr(self.config, "time_limit_is_terminal", True))

        # Build N env creators with seed offsets; force headless modes.
        base_seed = int(getattr(self.config, "env_seed", getattr(self.config, "seed", 1)))
        cfg_dict = dict(self.config.__dict__) if hasattr(self.config, "__dict__") else {}
        cfg_dict.update({"render": False, "auto_plot_food_curve": False})

        def make_env(i: int):
            def _thunk():
                cfg = Namespace(**cfg_dict)
                cfg.env_seed = int(base_seed + i)
                return self.env.__class__(cfg)

            return _thunk

        env_fns = [make_env(i) for i in range(int(num_envs))]
        if str(backend).lower() == "sync":
            venv = SyncVectorEnv(env_fns)
        else:
            try:
                venv = AsyncVectorEnv(env_fns, shared_memory=bool(shared_memory))
            except (PermissionError, OSError) as e:
                # Some containers disallow /dev/shm; fall back to sync envs.
                print(
                    f"[SnakePerDuelingDDQNAgent] AsyncVectorEnv init failed "
                    f"({type(e).__name__}: {e}); falling back to SyncVectorEnv."
                )
                venv = SyncVectorEnv(env_fns)

        obs, _infos = venv.reset()
        n_envs = int(num_envs)

        # Per-env episode trackers
        ep_rewards = np.zeros((n_envs,), dtype=np.float32)
        ep_lengths = np.zeros((n_envs,), dtype=np.int64)
        ep_foods = np.zeros((n_envs,), dtype=np.int32)
        nstep_adders = [_NStepAdder(n_step=int(getattr(self, "n_step", 1)), gamma=float(self.gamma)) for _ in range(n_envs)]

        start_t = time.perf_counter()
        n_actions = int(self.env.action_space.n)

        def _act_batch(obs_batch: np.ndarray) -> np.ndarray:
            # Epsilon-greedy on batch; random actions from NumPy (fast).
            eps = float(self._epsilon())
            n = int(obs_batch.shape[0])
            rnd = np.random.rand(n)
            random_acts = np.random.randint(0, n_actions, size=n, dtype=np.int64)
            if bool(np.all(rnd < eps)):
                return random_acts
            q = self._q_values_batch(obs_batch)  # (B, A) torch.Tensor
            greedy = q.argmax(dim=1).detach().cpu().numpy().astype(np.int64)
            out = greedy
            if bool(np.any(rnd < eps)):
                out = out.copy()
                out[rnd < eps] = random_acts[rnd < eps]
            return out

        while int(self.global_step) < int(total_env_steps):
            actions = _act_batch(obs)
            next_obs, rewards, terms, truncs, infos = venv.step(actions)

            # Truncation semantics are configurable:
            # - time_limit_is_terminal=True  -> treat truncation as terminal (episodic horizon)
            # - time_limit_is_terminal=False -> bootstrap through time limit (continuing task)
            episode_ends = np.logical_or(terms, truncs)
            if time_limit_is_terminal:
                terminals = np.logical_or(terms, truncs)
            else:
                terminals = np.asarray(terms, dtype=bool)

            # Add transitions (and update per-env trackers before shaping).
            for i in range(n_envs):
                base_reward = float(rewards[i])
                ep_lengths[i] += 1
                ep_rewards[i] += base_reward

                # Best-effort ate_food extraction (dict-of-arrays).
                if _extract_ate_food(infos, i):
                    ep_foods[i] += 1

                shaped_reward = base_reward
                end_reason = None
                if bool(episode_ends[i]):
                    # Extract end reason for shaping (optional).
                    end_reason = _extract_end_reason(infos, i)

                    shaped_reward = float(
                        self._apply_episode_end_shaping(
                            base_reward,
                            ep_len=int(ep_lengths[i]),
                            foods_this_ep=int(ep_foods[i]),
                            ep_reward=float(ep_rewards[i]),
                            reason=end_reason,
                        )
                    )
                    ep_rewards[i] += float(shaped_reward - base_reward)

                # VectorEnv may auto-reset and return reset obs in next_obs[i].
                # For time-limit truncation we need the true final observation to bootstrap.
                next_obs_for_buffer = next_obs[i]
                if (not time_limit_is_terminal) and bool(episode_ends[i]) and (not bool(terminals[i])) and bool(truncs[i]):
                    next_obs_for_buffer = _extract_final_observation(infos, i, next_obs_for_buffer)

                # n-step add (emit 0..k transitions for env i).
                for tr in nstep_adders[i].push(
                    _StepItem(
                        obs=obs[i],
                        action=int(actions[i]),
                        reward=float(shaped_reward),
                        next_obs=next_obs_for_buffer,
                        done=bool(terminals[i]),
                    )
                ):
                    self.buffer.add(tr)

                if bool(episode_ends[i]):
                    for tr in nstep_adders[i].flush():
                        self.buffer.add(tr)

            # Perform learning with the same frequency semantics as single-env.
            base = int(self.global_step)
            for k in range(n_envs):
                step_i = base + k
                if step_i >= int(self.start_training) and (step_i % int(self.training_frequency) == 0):
                    self._learn_step()

            # Advance global step by num_envs (each env produced one step).
            self.global_step += n_envs
            obs = next_obs

            # Periodic progress callback (aggregate context only).
            if progress_callback is not None and (
                int(self.global_step) % max(1, int(progress_interval)) == 0
            ):
                self._emit_step_progress(
                    progress_callback,
                    start_t=start_t,
                    total_env_steps=int(total_env_steps),
                    foods_this_ep=0,
                    ep_len=0,
                    ep_return=0.0,
                )

            # Handle per-env episode ends (logging + callbacks), then reset trackers.
            if bool(np.any(episode_ends)):
                done_idx = np.where(episode_ends)[0].tolist()
                for i in done_idx:
                    self.episode += 1

                    # Derive end reason if env didn't provide it.
                    end_reason = _extract_end_reason(infos, i)
                    if end_reason is None:
                        if bool(terms[i]):
                            end_reason = "terminal"
                        elif bool(truncs[i]):
                            end_reason = "time_limit"

                    if self.logger is not None:
                        try:
                            self.logger.add_scalar("episode/foods", int(ep_foods[i]), int(self.global_step))
                            self.logger.add_scalar("episode/length", int(ep_lengths[i]), int(self.global_step))
                            self.logger.add_scalar("episode/return", float(ep_rewards[i]), int(self.global_step))
                        except Exception:
                            pass

                    # best-so-far foods among active trackers (approximate).
                    try:
                        max_foods_ever = int(np.max(ep_foods))
                    except Exception:
                        max_foods_ever = int(ep_foods[i])

                    self._emit_episode_end_progress(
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

        try:
            venv.close()
        except Exception:
            pass
