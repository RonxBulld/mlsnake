"""Standalone PER + Dueling Double DQN agent without Xuance.

English: Minimal training loop and agent for the Snake Gym env.
中文：去除 Xuance 依赖的 PER+Dueling Double DQN 智能体与训练流程。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from types import SimpleNamespace
from typing import Callable, Optional, Dict, Any, Sequence
import time

from dqn_models import DuelingDQN
from replay_buffer import PrioritizedReplayBuffer, Transition


def _as_namespace(d: dict) -> SimpleNamespace:
    return SimpleNamespace(**d)


class SnakePerDuelingDDQNAgent:
    """Python-only DQN agent with PER, double targets and dueling heads.

    Logs to TensorBoard when a writer is provided via `logger`.
    """

    def __init__(self, config, env, logger=None):
        # Accept dict or Namespace
        if isinstance(config, dict):
            config = _as_namespace(config)
        self.config = config
        self.env = env
        self.logger = logger  # may be NoOpLogger

        # Device
        dev = str(getattr(config, "device", "cpu"))
        if dev.startswith("cuda") and not torch.cuda.is_available():
            dev = "cpu"
        self.device = torch.device(dev)
        if self.device.type == 'cuda':
            try:
                torch.backends.cudnn.benchmark = True  # 固定大小输入下可加速卷积
            except Exception:
                pass
        # AMP support (CUDA only by default)
        self.use_amp = bool(getattr(config, "use_amp", dev.startswith("cuda"))) and self.device.type == "cuda"
        if self.use_amp:
            # Prefer unified torch.amp API. If unavailable, disable AMP to avoid deprecation warnings.
            try:
                from torch import amp as torch_amp
                self._autocast_cm = lambda: torch_amp.autocast(device_type='cuda', enabled=True)
                try:
                    self.scaler = torch_amp.GradScaler('cuda')
                except Exception:
                    self.scaler = torch_amp.GradScaler(enabled=True)
            except Exception:
                # Disable AMP rather than falling back to deprecated torch.cuda.amp
                self.use_amp = False

        # Spaces
        c, h, w = env.observation_space.shape
        n_actions = env.action_space.n

        # Model
        self.online = DuelingDQN(
            in_shape=(c, h, w),
            n_actions=n_actions,
            kernels=getattr(config, "kernels", (3, 3, 3)),
            strides=getattr(config, "strides", (1, 1, 2)),
            filters=getattr(config, "filters", (8, 16, 32)),
            fc_hidden=getattr(config, "fc_hidden_sizes", (32, 16)),
            activation=getattr(config, "activation", "relu"),
        ).to(self.device)
        self.target = DuelingDQN(
            in_shape=(c, h, w),
            n_actions=n_actions,
            kernels=getattr(config, "kernels", (3, 3, 3)),
            strides=getattr(config, "strides", (1, 1, 2)),
            filters=getattr(config, "filters", (8, 16, 32)),
            fc_hidden=getattr(config, "fc_hidden_sizes", (32, 16)),
            activation=getattr(config, "activation", "relu"),
        ).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        # Optim
        lr = float(getattr(config, "learning_rate", 2e-4))
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr, eps=1e-5)
        self.gamma = float(getattr(config, "gamma", 0.99))
        self.criterion = nn.SmoothL1Loss(reduction="none")
        self.grad_clip = float(getattr(config, "grad_clip_norm", 0.3)) if getattr(config, "use_grad_clip", True) else None

        # Target updates
        self.sync_frequency = int(getattr(config, "sync_frequency", 500))
        self.soft = str(getattr(config, "target_update_type", "soft")).lower() == "soft"
        self.tau = float(getattr(config, "target_tau", 0.003))
        # Optional warmup schedule for tau: larger tau early -> faster target tracking
        self.tau_warmup_value = getattr(config, "target_tau_warmup_value", None)
        self.tau_warmup_steps = int(getattr(config, "target_tau_warmup_steps", 0))
        if self.tau_warmup_value is not None:
            try:
                self.tau_warmup_value = float(self.tau_warmup_value)
            except Exception:
                self.tau_warmup_value = None

        # Replay
        self.batch_size = int(getattr(config, "batch_size", 256))
        self.buffer = PrioritizedReplayBuffer(
            capacity=int(getattr(config, "buffer_size", 50000)),
            obs_shape=(c, h, w),
            alpha=float(getattr(config, "PER_alpha", 0.6)),
            beta0=float(getattr(config, "PER_beta0", 0.6)),
            beta_steps=int(getattr(config, "PER_beta_steps", getattr(config, "running_steps", 150000))),
            dtype=np.uint8,
            recency_bias=float(getattr(config, "recency_bias", 0.0)),
            recency_power=float(getattr(config, "recency_power", 1.0)),
        )

        # Epsilon schedule
        self.eps_start = float(getattr(config, "start_greedy", 1.0))
        self.eps_end = float(getattr(config, "end_greedy", 0.05))
        self.eps_decay_steps = int(getattr(config, "decay_step_greedy", 150000))

        # Frequencies
        self.training_frequency = int(getattr(config, "training_frequency", 8))
        self.start_training = int(getattr(config, "start_training", 10000))

        # Bookkeeping
        self.global_step = 0
        self.episode = 0
        self._updates = 0

    # ----- Public API -----
    def act(self, obs: np.ndarray) -> int:
        eps = self._epsilon()
        if np.random.rand() < eps:
            return int(self.env.action_space.sample())
        with torch.no_grad():
            x = torch.as_tensor(obs, device=self.device).unsqueeze(0)
            q = self.online(x)
            return int(q.argmax(dim=1).item())

    def train(
        self,
        total_env_steps: int,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        progress_interval: int = 1000,
    ) -> None:
        """Run environment interaction and learning.

        English: Supports an optional `progress_callback` invoked every
        `progress_interval` env steps and at episode end for live console updates.
        中文：支持可选的 `progress_callback`，按 `progress_interval` 步和每回合结束触发，便于实时进度显示。
        """
        # Branch: vectorized multi-env or single env
        num_envs = int(getattr(self.config, "num_envs", 1))
        if num_envs <= 1:
            self._train_single_env(total_env_steps, progress_callback, progress_interval)
        else:
            self._train_vector_env(
                total_env_steps,
                num_envs=num_envs,
                backend=str(getattr(self.config, "vector_backend", "async")).lower(),
                shared_memory=bool(getattr(self.config, "vector_shared_memory", True)),
                progress_callback=progress_callback,
                progress_interval=progress_interval,
            )

    def save_model(self, path: str) -> None:
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"online": self.online.state_dict()}, path)

    # ----- Internal -----
    def _epsilon(self) -> float:
        t = min(1.0, self.global_step / max(1, self.eps_decay_steps))
        return (1 - t) * self.eps_start + t * self.eps_end

    def _current_tau(self) -> float:
        if self.tau_warmup_value is not None and self.global_step < self.tau_warmup_steps:
            return float(self.tau_warmup_value)
        return self.tau

    def _soft_update(self) -> None:
        tau = self._current_tau()
        with torch.no_grad():
            for p, tp in zip(self.online.parameters(), self.target.parameters()):
                tp.data.mul_(1 - tau).add_(tau * p.data)

    def _hard_update_if_due(self) -> None:
        if self.global_step % max(1, self.sync_frequency) == 0:
            self.target.load_state_dict(self.online.state_dict())

    def _learn_step(self) -> None:
        batch = self.buffer.sample(self.batch_size)
        # Use non_blocking transfer when CUDA is enabled; safe fallback on CPU
        obs = torch.from_numpy(batch["obs"]).to(self.device, non_blocking=True)
        actions = torch.from_numpy(batch["actions"]).to(self.device, non_blocking=True)
        next_obs = torch.from_numpy(batch["obs_next"]).to(self.device, non_blocking=True)
        rewards = torch.from_numpy(batch["rewards"]).to(self.device, non_blocking=True)
        dones = torch.from_numpy(batch["terminals"]).to(self.device, non_blocking=True).float()
        weights = torch.from_numpy(batch["weights"]).to(self.device, non_blocking=True)
        indices = batch["indices"]

        # Forward + loss (AMP optional)
        if self.use_amp:
            with self._autocast_cm():
                q = self.online(obs)
                q_sa = q.gather(1, actions.view(-1, 1)).squeeze(1)
                with torch.no_grad():
                    next_q_online = self.online(next_obs)
                    next_actions = next_q_online.argmax(dim=1, keepdim=True)
                    next_q_target = self.target(next_obs)
                    next_q = next_q_target.gather(1, next_actions).squeeze(1)
                    target = rewards + (1.0 - dones) * self.gamma * next_q
                td = target - q_sa
                loss = (self.criterion(q_sa, target) * weights).mean()
        else:
            q = self.online(obs)
            q_sa = q.gather(1, actions.view(-1, 1)).squeeze(1)
            with torch.no_grad():
                next_q_online = self.online(next_obs)
                next_actions = next_q_online.argmax(dim=1, keepdim=True)
                next_q_target = self.target(next_obs)
                next_q = next_q_target.gather(1, next_actions).squeeze(1)
                target = rewards + (1.0 - dones) * self.gamma * next_q
            td = target - q_sa
            loss = (self.criterion(q_sa, target) * weights).mean()

        # Optim step
        self.optimizer.zero_grad(set_to_none=True)
        if self.use_amp:
            self.scaler.scale(loss).backward()
            if self.grad_clip is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
            self.optimizer.step()

        # Update PER priorities
        td_np = td.detach().abs().float().cpu().numpy()
        self.buffer.update_priorities(indices, td_np)

        # Target update
        if self.soft:
            self._soft_update()
        else:
            self._hard_update_if_due()

        # Logging
        self._updates += 1
        # Store last loss for external progress display
        try:
            self._last_td_loss = float(loss.item())
        except Exception:
            self._last_td_loss = float("nan")
        if self.logger is not None:
            try:
                lr = float(self.optimizer.param_groups[0].get("lr", 0.0))
                self.logger.add_scalar("loss/td_loss", float(loss.item()), self._updates)
                self.logger.add_scalars(
                    "q/means",
                    {
                        "predict": float(q_sa.detach().mean().item()),
                        "target": float(target.detach().mean().item()),
                    },
                    self._updates,
                )
                self.logger.add_scalars(
                    "td/abs_stats",
                    {
                        "mean": float(td.abs().mean().item()),
                        "std": float(td.abs().std(unbiased=False).item()),
                    },
                    self._updates,
                )
                self.logger.add_scalar("optim/lr", lr, self._updates)
                self.logger.add_scalar("charts/epsilon", self._epsilon(), self.global_step)
            except Exception:
                pass

    # ----- Training variants -----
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
        start_t = time.perf_counter()
        while self.global_step < total_env_steps:
            action = self.act(obs)
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = bool(terminated or truncated)
            self.buffer.add(Transition(obs=obs, action=action, reward=float(reward), next_obs=next_obs, done=done))

            obs = next_obs
            ep_reward += float(reward)
            ep_len += 1
            if info.get("ate_food", False):
                foods_this_ep += 1

            # Learn
            if self.global_step >= self.start_training and (self.global_step % self.training_frequency == 0):
                self._learn_step()

            self.global_step += 1

            # Periodic progress callback (per N steps)
            if progress_callback is not None and (self.global_step % max(1, progress_interval) == 0):
                elapsed = max(1e-6, time.perf_counter() - start_t)
                sps = self.global_step / elapsed
                remaining = max(0, total_env_steps - self.global_step)
                eta_sec = remaining / max(1e-6, sps)
                try:
                    progress_callback(
                        {
                            "event": "step",
                            "global_step": int(self.global_step),
                            "total_steps": int(total_env_steps),
                            "episode": int(self.episode),
                            "epsilon": float(self._epsilon()),
                            "updates": int(self._updates),
                            "last_td_loss": float(getattr(self, "_last_td_loss", float("nan"))),
                            "elapsed_sec": float(elapsed),
                            "eta_sec": float(eta_sec),
                            "sps": float(sps),
                            "foods_this_ep": int(foods_this_ep),
                            "ep_len": int(ep_len),
                            "ep_return": float(ep_reward),
                        }
                    )
                except Exception:
                    pass

            if done:
                self.episode += 1
                # 推断本局结束原因：优先使用环境 info 的 reason；若为时间上限则为 'time_limit'
                try:
                    end_reason = info.get("reason", None)
                except Exception:
                    end_reason = None
                # 计算后再重置环境，确保不丢失本局信息
                obs, _ = self.env.reset()
                if self.logger is not None:
                    try:
                        self.logger.add_scalar("episode/foods", foods_this_ep, self.global_step)
                        self.logger.add_scalar("episode/length", ep_len, self.global_step)
                        self.logger.add_scalar("episode/return", ep_reward, self.global_step)
                    except Exception:
                        pass
                # Episode-end progress callback
                if progress_callback is not None:
                    elapsed = max(1e-6, time.perf_counter() - start_t)
                    sps = self.global_step / elapsed
                    remaining = max(0, total_env_steps - self.global_step)
                    eta_sec = remaining / max(1e-6, sps)
                    try:
                        if hasattr(self.env, "episode_scores_history") and self.env.episode_scores_history:
                            max_foods_ever = int(max(self.env.episode_scores_history))
                        else:
                            max_foods_ever = int(foods_this_ep)
                    except Exception:
                        max_foods_ever = int(foods_this_ep)
                    try:
                        progress_callback(
                            {
                                "event": "episode_end",
                                "global_step": int(self.global_step),
                                "total_steps": int(total_env_steps),
                                "episode": int(self.episode),
                                "epsilon": float(self._epsilon()),
                                "updates": int(self._updates),
                                "last_td_loss": float(getattr(self, "_last_td_loss", float("nan"))),
                                "elapsed_sec": float(elapsed),
                                "eta_sec": float(eta_sec),
                                "sps": float(sps),
                                "foods_this_ep": int(foods_this_ep),
                                "max_foods_ever": int(max_foods_ever),
                                "ep_len": int(ep_len),
                                "ep_return": float(ep_reward),
                                # 新增：本局停止原因（'hit_wall'/'hit_self'/'starvation'/'time_limit'/None）
                                "end_reason": end_reason,
                            }
                        )
                    except Exception:
                        pass
                ep_reward = 0.0
                foods_this_ep = 0
                ep_len = 0

    def _train_vector_env(
        self,
        total_env_steps: int,
        num_envs: int,
        backend: str,
        shared_memory: bool,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]],
        progress_interval: int,
    ) -> None:
        import numpy as np
        from argparse import Namespace
        from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv

        # Build N env creators with seed offsets; disable rendering & autoplot to avoid conflicts.
        base_seed = int(getattr(self.config, "env_seed", getattr(self.config, "seed", 1)))
        cfg_dict = dict(self.config.__dict__) if hasattr(self.config, "__dict__") else {}
        cfg_dict.update({
            "render": False,
            "auto_plot_food_curve": False,
        })

        def make_env(i: int):
            def _thunk():
                cfg = Namespace(**cfg_dict)
                cfg.env_seed = int(base_seed + i)
                return self.env.__class__(cfg)
            return _thunk

        env_fns = [make_env(i) for i in range(num_envs)]
        if backend == "sync":
            venv = SyncVectorEnv(env_fns)
        else:
            # Avoid /dev/shm issues on some systems by allowing shared_memory toggle
            venv = AsyncVectorEnv(env_fns, shared_memory=bool(shared_memory))

        obs, _infos = venv.reset()

        # Per-env episode trackers
        ep_rewards = np.zeros((num_envs,), dtype=np.float32)
        ep_lengths = np.zeros((num_envs,), dtype=np.int64)
        ep_foods = np.zeros((num_envs,), dtype=np.int32)

        start_t = time.perf_counter()

        # Helper: batch epsilon-greedy
        def _act_batch(obs_batch: np.ndarray) -> np.ndarray:
            eps = self._epsilon()
            n = obs_batch.shape[0]
            # Random mask
            rnd = np.random.rand(n)
            random_acts = np.array([self.env.action_space.sample() for _ in range(n)], dtype=np.int64)
            if np.all(rnd < eps):
                return random_acts
            with torch.no_grad():
                x = torch.as_tensor(obs_batch, device=self.device)
                q = self.online(x)
                greedy = q.argmax(dim=1).detach().cpu().numpy().astype(np.int64)
            out = greedy
            if np.any(rnd < eps):
                out = out.copy()
                out[rnd < eps] = random_acts[rnd < eps]
            return out

        while self.global_step < total_env_steps:
            actions = _act_batch(obs)
            next_obs, rewards, terms, truncs, infos = venv.step(actions)
            dones = np.logical_or(terms, truncs)

            # Add transitions for each env
            for i in range(num_envs):
                self.buffer.add(
                    Transition(
                        obs=obs[i],
                        action=int(actions[i]),
                        reward=float(rewards[i]),
                        next_obs=next_obs[i],
                        done=bool(dones[i]),
                    )
                )

            # Update per-env trackers
            ep_rewards += rewards.astype(np.float32)
            ep_lengths += 1
            ate_vec = None
            try:
                if isinstance(infos, dict) and "ate_food" in infos:
                    ate_vec = infos["ate_food"]
            except Exception:
                ate_vec = None
            if ate_vec is not None:
                try:
                    ep_foods += np.asarray(ate_vec, dtype=np.int32)
                except Exception:
                    pass

            # Perform learning with the same frequency semantics as single-env
            # (simulate per-step checks for each env step just added)
            base = self.global_step
            for k in range(num_envs):
                step_i = base + k
                if step_i >= self.start_training and (step_i % self.training_frequency == 0):
                    self._learn_step()

            # Advance global step by num_envs (each env produced one step)
            self.global_step += num_envs
            obs = next_obs

            # Periodic progress callback (per ~N env steps total)
            if progress_callback is not None and (self.global_step % max(1, progress_interval) == 0):
                elapsed = max(1e-6, time.perf_counter() - start_t)
                sps = self.global_step / elapsed
                remaining = max(0, total_env_steps - self.global_step)
                eta_sec = remaining / max(1e-6, sps)
                try:
                    progress_callback(
                        {
                            "event": "step",
                            "global_step": int(self.global_step),
                            "total_steps": int(total_env_steps),
                            "episode": int(self.episode),
                            "epsilon": float(self._epsilon()),
                            "updates": int(self._updates),
                            "last_td_loss": float(getattr(self, "_last_td_loss", float("nan"))),
                            "elapsed_sec": float(elapsed),
                            "eta_sec": float(eta_sec),
                            "sps": float(sps),
                            # vector模式下，这里只提供聚合上下文；具体每回合在 episode_end 事件里汇报
                            "foods_this_ep": 0,
                            "ep_len": 0,
                            "ep_return": 0.0,
                        }
                    )
                except Exception:
                    pass

            # Handle episode ends for individual envs
            if np.any(dones):
                done_idx = np.where(dones)[0].tolist()
                for i in done_idx:
                    self.episode += 1
                    # 解析本局结束原因：优先从 infos 中提取；若无则根据 terminated/truncated 推断
                    end_reason = None
                    try:
                        # Gymnasium VectorEnv 在部分版本中会返回 dict of arrays；也可能包含 final_info
                        if isinstance(infos, dict):
                            if 'final_info' in infos and infos['final_info'] is not None:
                                fi = infos['final_info'][i]
                                if fi is not None and isinstance(fi, dict):
                                    end_reason = fi.get('reason', None)
                            if end_reason is None and 'reason' in infos:
                                # 直接取按 env 索引的 reason
                                rvec = infos['reason']
                                try:
                                    end_reason = rvec[i]
                                except Exception:
                                    pass
                    except Exception:
                        end_reason = None
                    # Fallback 基于终止/截断标志
                    try:
                        if end_reason is None:
                            if bool(terms[i]):
                                end_reason = 'terminal'
                            elif bool(truncs[i]):
                                end_reason = 'time_limit'
                    except Exception:
                        pass
                    # Log episode summaries per env
                    if self.logger is not None:
                        try:
                            self.logger.add_scalar("episode/foods", int(ep_foods[i]), self.global_step)
                            self.logger.add_scalar("episode/length", int(ep_lengths[i]), self.global_step)
                            self.logger.add_scalar("episode/return", float(ep_rewards[i]), self.global_step)
                        except Exception:
                            pass
                    if progress_callback is not None:
                        elapsed = max(1e-6, time.perf_counter() - start_t)
                        sps = self.global_step / elapsed
                        remaining = max(0, total_env_steps - self.global_step)
                        eta_sec = remaining / max(1e-6, sps)
                        # best-so-far foods over all envs we have access to (tracked locally)
                        try:
                            max_foods_ever = int(max(int(epf) for epf in ep_foods))
                        except Exception:
                            max_foods_ever = int(ep_foods[i])
                        try:
                            progress_callback(
                                {
                                    "event": "episode_end",
                                    "global_step": int(self.global_step),
                                    "total_steps": int(total_env_steps),
                                    "episode": int(self.episode),
                                    "epsilon": float(self._epsilon()),
                                    "updates": int(self._updates),
                                    "last_td_loss": float(getattr(self, "_last_td_loss", float("nan"))),
                                    "elapsed_sec": float(elapsed),
                                    "eta_sec": float(eta_sec),
                                    "sps": float(sps),
                                    "foods_this_ep": int(ep_foods[i]),
                                    "max_foods_ever": int(max_foods_ever),
                                    "ep_len": int(ep_lengths[i]),
                                    "ep_return": float(ep_rewards[i]),
                                    # 新增：本局停止原因（'hit_wall'/'hit_self'/'starvation'/'time_limit'/None/terminal）
                                    "end_reason": end_reason,
                                }
                            )
                        except Exception:
                            pass
                    # Reset local trackers for env i (venv autoreset handles obs)
                    ep_rewards[i] = 0.0
                    ep_lengths[i] = 0
                    ep_foods[i] = 0

        try:
            venv.close()
        except Exception:
            pass


__all__ = ["SnakePerDuelingDDQNAgent"]
