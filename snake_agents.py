"""Standalone PER + Dueling Double DQN agent without Xuance.

English: Minimal training loop and agent for the Snake Gym env.
中文：去除 Xuance 依赖的 PER+Dueling Double DQN 智能体与训练流程。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from typing import Callable, Optional, Dict, Any, Sequence
import time

from dqn_models import DuelingDQN, DuelingQRDQN
from replay_buffer import PrioritizedReplayBuffer, Transition
from schedules import (
    Schedule,
    constant_schedule,
    linear_schedule,
)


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

        # ----- Optim & schedules -----
        base_lr = float(getattr(config, "learning_rate", 2e-4))
        # Learning rate schedule：默认恒定，可选 warmup + 线性衰减
        warmup_steps = int(getattr(config, "lr_warmup_steps", 0))
        decay_from = int(getattr(config, "lr_decay_from_steps", 0))
        decay_steps = int(getattr(config, "lr_decay_steps", 0))
        lr_final_factor = float(getattr(config, "lr_final_factor", 1.0))

        if warmup_steps <= 0 and (decay_steps <= 0 or lr_final_factor == 1.0):
            # 纯常数学习率（保持与原始实现一致）
            self.lr_schedule: Schedule = constant_schedule(base_lr)
        else:
            # 分段：warmup -> plateau -> decay
            def _lr_fn(t: int) -> float:
                t = int(t)
                # 1) Warmup：从 0 -> base_lr
                if warmup_steps > 0 and t < warmup_steps:
                    return base_lr * (t / float(max(1, warmup_steps)))
                # 2) Plateau：保持 base_lr，直到进入衰减区间
                if decay_steps <= 0 or t < decay_from:
                    return base_lr
                # 3) Linear decay：base_lr -> base_lr * lr_final_factor
                x = (t - decay_from) / float(max(1, decay_steps))
                x = max(0.0, min(1.0, x))
                factor = (1.0 - x) + x * lr_final_factor
                return base_lr * factor

            self.lr_schedule = Schedule(_lr_fn)

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=base_lr, eps=1e-5)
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

        # ----- Exploration schedule (epsilon-greedy) -----
        eps_start = float(getattr(config, "start_greedy", 1.0))
        eps_end = float(getattr(config, "end_greedy", 0.05))
        eps_decay_steps = int(getattr(config, "decay_step_greedy", 150000))
        # 与原实现保持一致：linear(start -> end, duration=eps_decay_steps)
        self._eps_schedule: Schedule = linear_schedule(
            start=eps_start,
            end=eps_end,
            duration=max(1, eps_decay_steps),
            t0=0,
        )

        # ----- Tail-risk shaping (optional) -----
        # 仅在训练后期对“极差回合”做轻量惩罚，默认配置为 0 不生效。
        self.short_ep_min_len = int(getattr(config, "short_ep_min_len", 0))
        self.short_ep_penalty = float(getattr(config, "short_ep_penalty", 0.0))
        self.short_ep_from_steps = int(getattr(config, "short_ep_from_steps", 0))
        self.starv_extra_penalty = float(getattr(config, "starvation_extra_penalty", 0.0))
        self.starv_extra_from_steps = int(getattr(config, "starvation_extra_from_steps", 0))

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

    def _q_values_batch(self, obs_batch: np.ndarray) -> torch.Tensor:
        """Compute Q-values for a batch of observations.

        English: Default implementation calls the online network directly and
        returns (B, A) values; QR-DQN agents override this to apply CVaR/mean.
        中文：默认实现直接调用 online 网络并返回 (B, 动作数) 的 Q 值；
        QR-DQN 智能体会重写该方法以在分位数维度上做聚合。
        """
        with torch.no_grad():
            x = torch.as_tensor(obs_batch, device=self.device)
            q = self.online(x)
            # Standard DQN: q is already (B, A). If a distributional model is
            # accidentally used without override, fall back to期望值。
            if q.dim() == 3:
                q = q.mean(dim=-1)
            return q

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
        # 通过可配置的 schedule 计算当前探索率
        return float(self._eps_schedule(self.global_step))

    def _current_tau(self) -> float:
        if self.tau_warmup_value is not None and self.global_step < self.tau_warmup_steps:
            return float(self.tau_warmup_value)
        return self.tau

    def _apply_episode_end_shaping(
        self,
        base_reward: float,
        *,
        ep_len: int,
        foods_this_ep: int,
        ep_reward: float,
        reason: Optional[str],
    ) -> float:
        """Lightly penalize obviously bad episodes in late training.

        English: Add small negative bonuses for very short, zero-food episodes
        and starvation deaths after a warmup phase to tighten the tail.
        中文：在训练后期，对“步数很少且没吃到食物”的回合以及饿死回合附加轻微惩罚，
        以压缩奖励分布左尾；默认配置为 0 时完全不生效。
        """
        r = float(base_reward)
        gs = int(self.global_step)

        # 1) Very short episodes with zero food (clear failures).
        if (
            self.short_ep_min_len > 0
            and self.short_ep_penalty != 0.0
            and gs >= self.short_ep_from_steps
        ):
            if ep_len < self.short_ep_min_len and foods_this_ep <= 0:
                r += self.short_ep_penalty

        # 2) Starvation deaths: discourage long wandering with no food.
        if (
            self.starv_extra_penalty != 0.0
            and gs >= self.starv_extra_from_steps
            and isinstance(reason, str)
            and reason == "starvation"
        ):
            r += self.starv_extra_penalty

        return r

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
            # Update learning rate from schedule before stepping
            lr = float(self.lr_schedule(self.global_step))
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
            # Update learning rate from schedule before stepping
            lr = float(self.lr_schedule(self.global_step))
            for group in self.optimizer.param_groups:
                group["lr"] = lr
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
            # Update episode stats first so shaping sees the full episode length/foods.
            ep_len += 1
            if info.get("ate_food", False):
                foods_this_ep += 1
            base_reward = float(reward)
            ep_reward += base_reward

            # Late-phase shaping on terminal step (optional, controlled by config).
            shaped_reward = base_reward
            if done:
                try:
                    reason = info.get("reason", None)
                except Exception:
                    reason = None
                shaped_reward = self._apply_episode_end_shaping(
                    base_reward,
                    ep_len=ep_len,
                    foods_this_ep=foods_this_ep,
                    ep_reward=ep_reward,
                    reason=reason,
                )
                # Keep logged episode return consistent with the actually used reward.
                ep_reward += float(shaped_reward - base_reward)

            self.buffer.add(
                Transition(
                    obs=obs,
                    action=action,
                    reward=float(shaped_reward),
                    next_obs=next_obs,
                    done=done,
                )
            )

            obs = next_obs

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
        # Vectorized env backend selection with graceful fallback.
        if backend == "sync":
            venv = SyncVectorEnv(env_fns)
        else:
            try:
                # Prefer async when available; may use shared memory for speed.
                venv = AsyncVectorEnv(env_fns, shared_memory=bool(shared_memory))
            except (PermissionError, OSError) as e:
                # English: Some sandboxes (or containers) forbid /dev/shm or other
                # shared-memory primitives; fall back to SyncVectorEnv instead of
                # crashing so training can still proceed.
                # 中文：在不允许 /dev/shm 或共享内存的环境中，异步向量环境可能创建失败；
                # 这里回退到同步向量环境以保证训练脚本可直接运行。
                print(
                    f"[SnakePerDuelingDDQNAgent] AsyncVectorEnv init failed "
                    f"({type(e).__name__}: {e}); falling back to SyncVectorEnv."
                )
                venv = SyncVectorEnv(env_fns)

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
            q = self._q_values_batch(obs_batch)  # (B, A)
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

            # Add transitions for each env（在添加前先更新回合统计与尾部惩罚）
            for i in range(num_envs):
                base_reward = float(rewards[i])
                # Update per-env trackers so shaping sees full episode stats.
                ep_lengths[i] += 1
                ep_rewards[i] += base_reward

                # Update foods counter if we have per-env ate_food flags.
                # 这里沿用下方 ate_vec 的解析逻辑，确保向量化/字典形式都兼容。
                ate_flag = False
                try:
                    if isinstance(infos, dict) and "ate_food" in infos:
                        ate_vals = infos["ate_food"]
                        try:
                            ate_flag = bool(ate_vals[i])
                        except Exception:
                            ate_flag = False
                except Exception:
                    ate_flag = False
                if ate_flag:
                    ep_foods[i] += 1

                shaped_reward = base_reward
                if bool(dones[i]):
                    # Best-effort extraction of end reason for starvation handling.
                    end_reason = None
                    try:
                        if isinstance(infos, dict):
                            if "final_info" in infos and infos["final_info"] is not None:
                                fi = infos["final_info"][i]
                                if fi is not None and isinstance(fi, dict):
                                    end_reason = fi.get("reason", None)
                            if end_reason is None and "reason" in infos:
                                rvec = infos["reason"]
                                try:
                                    end_reason = rvec[i]
                                except Exception:
                                    pass
                    except Exception:
                        end_reason = None
                    shaped_reward = self._apply_episode_end_shaping(
                        base_reward,
                        ep_len=int(ep_lengths[i]),
                        foods_this_ep=int(ep_foods[i]),
                        ep_reward=float(ep_rewards[i]),
                        reason=end_reason,
                    )
                    ep_rewards[i] += float(shaped_reward - base_reward)

                self.buffer.add(
                    Transition(
                        obs=obs[i],
                        action=int(actions[i]),
                        reward=float(shaped_reward),
                        next_obs=next_obs[i],
                        done=bool(dones[i]),
                    )
                )

            # Update per-env trackers
            # 注：上面在循环中已逐个更新 ep_rewards/ep_lengths/ep_foods，这里无需重复。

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


class SnakePerQRDQNAgent(SnakePerDuelingDDQNAgent):
    """PER + Double QR-DQN agent with optional CVaR-based action selection.

    English: Distributional variant using quantile regression, reusing the same
    training loop structure as SnakePerDuelingDDQNAgent.
    中文：在原有 PER + Double DQN 框架上引入 QR-DQN 分布式 Q 函数，
    支持通过 CVaR(条件在险价值) 的方式选择动作以实现风险敏感策略。
    """

    def __init__(self, config, env, logger=None):
        super().__init__(config, env, logger)

        # Rebuild online / target networks as QR-DQN variants.
        c, h, w = env.observation_space.shape
        n_actions = env.action_space.n
        self.num_quantiles = int(getattr(self.config, "num_quantiles", 51))
        if self.num_quantiles <= 0:
            self.num_quantiles = 51

        self.online = DuelingQRDQN(
            in_shape=(c, h, w),
            n_actions=n_actions,
            num_quantiles=self.num_quantiles,
            kernels=getattr(self.config, "kernels", (3, 3, 3)),
            strides=getattr(self.config, "strides", (1, 1, 2)),
            filters=getattr(self.config, "filters", (8, 16, 32)),
            fc_hidden=getattr(self.config, "fc_hidden_sizes", (32, 16)),
            activation=getattr(self.config, "activation", "relu"),
        ).to(self.device)
        self.target = DuelingQRDQN(
            in_shape=(c, h, w),
            n_actions=n_actions,
            num_quantiles=self.num_quantiles,
            kernels=getattr(self.config, "kernels", (3, 3, 3)),
            strides=getattr(self.config, "strides", (1, 1, 2)),
            filters=getattr(self.config, "filters", (8, 16, 32)),
            fc_hidden=getattr(self.config, "fc_hidden_sizes", (32, 16)),
            activation=getattr(self.config, "activation", "relu"),
        ).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        # Quantile locations τ_i in (0,1) for QR loss; fixed uniform grid.
        # Note: defined on the same device as the model; we detach to avoid grads.
        taus = torch.linspace(
            0.0 + 0.5 / self.num_quantiles,
            1.0 - 0.5 / self.num_quantiles,
            self.num_quantiles,
            device=self.device,
        )
        self.register_buffer = getattr(self, "register_buffer", None)
        if self.register_buffer is not None and isinstance(self, nn.Module):
            # When used as nn.Module via aggregation, keep taus as buffer.
            self.register_buffer("taus", taus)
        else:
            # Fallback: ordinary attribute (sufficient for pure-Python agent usage).
            self.taus = taus

        # CVaR risk level for action selection in act():
        # alpha=1.0 -> risk-neutral (mean Q); smaller alpha -> more risk-averse.
        self.cvar_alpha = float(getattr(self.config, "cvar_alpha", 1.0))
        self.cvar_alpha = float(np.clip(self.cvar_alpha, 1e-3, 1.0))

        # Optimizer must be rebuilt to point to new QR-DQN parameters.
        base_lr = float(getattr(self.config, "learning_rate", 2e-4))
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=base_lr, eps=1e-5)

    # ----- Helpers -----
    def _get_taus(self) -> torch.Tensor:
        # Ensure taus is always on the correct device.
        taus = getattr(self, "taus", None)
        if taus is None:
            taus = torch.linspace(
                0.0 + 0.5 / self.num_quantiles,
                1.0 - 0.5 / self.num_quantiles,
                self.num_quantiles,
                device=self.device,
            )
            self.taus = taus
        return taus.to(self.device)

    def _cvar_from_dist(self, dist: torch.Tensor, alpha: float) -> torch.Tensor:
        """Aggregate quantile distribution into a CVaR-like scalar Q value.

        English: dist has shape (B, A, N); taus is (N,). We average quantiles
        with τ <= alpha, approximating CVaR of the lower tail.
        中文：对 (B, A, N) 的分位数输出，在 τ<=alpha 的部分做平均，
        近似计算左尾的条件期望，作为风险厌恶的 Q 值。
        """
        if alpha >= 1.0:
            # Risk-neutral: simple expectation over all quantiles.
            return dist.mean(dim=-1)
        taus = self._get_taus()  # (N,)
        mask = (taus <= alpha).float()
        if mask.sum() <= 0:
            # Degenerate case: fallback to mean
            return dist.mean(dim=-1)
        mask = mask / mask.sum()
        # (B, A, N) * (N,) -> (B, A)
        return (dist * mask.view(1, 1, -1)).sum(dim=-1)

    # ----- Public API overrides -----
    def act(self, obs: np.ndarray) -> int:
        eps = self._epsilon()
        if np.random.rand() < eps:
            return int(self.env.action_space.sample())
        with torch.no_grad():
            x = torch.as_tensor(obs, device=self.device).unsqueeze(0)
            dist = self.online(x)  # (1, A, N)
            q = self._cvar_from_dist(dist, self.cvar_alpha)
            return int(q.argmax(dim=1).item())

    def _q_values_batch(self, obs_batch: np.ndarray) -> torch.Tensor:
        """Batch Q-values for vector env epsilon-greedy (QR-DQN, CVaR policy)."""
        with torch.no_grad():
            x = torch.as_tensor(obs_batch, device=self.device)
            dist = self.online(x)  # (B, A, N)
            q = self._cvar_from_dist(dist, self.cvar_alpha)  # (B, A)
            return q

    def _learn_step(self) -> None:
        """QR-DQN learning step with PER and double targets.

        English: Uses quantile Huber loss between target and current
        distributions; PER importance weights are applied on per-sample loss.
        中文：使用分位数 Huber 损失对当前分布与目标分布进行回归，
        再与 PER 的重要性权重结合更新参数。
        """
        batch = self.buffer.sample(self.batch_size)
        # Use non_blocking transfer when CUDA is enabled; safe fallback on CPU
        obs = torch.from_numpy(batch["obs"]).to(self.device, non_blocking=True)
        actions = torch.from_numpy(batch["actions"]).to(self.device, non_blocking=True)
        next_obs = torch.from_numpy(batch["obs_next"]).to(self.device, non_blocking=True)
        rewards = torch.from_numpy(batch["rewards"]).to(self.device, non_blocking=True)
        dones = torch.from_numpy(batch["terminals"]).to(self.device, non_blocking=True).float()
        weights = torch.from_numpy(batch["weights"]).to(self.device, non_blocking=True)
        indices = batch["indices"]

        taus = self._get_taus()  # (N,)
        N = self.num_quantiles

        def _compute_loss():
            # dist: (B, A, N)
            dist = self.online(obs)
            # Select quantiles for taken actions: (B, N)
            dist_sa = dist.gather(
                1, actions.view(-1, 1, 1).expand(-1, 1, N)
            ).squeeze(1)

            with torch.no_grad():
                # Double DQN: online net for argmax, target net for evaluation.
                next_dist_online = self.online(next_obs)  # (B, A, N)
                next_q_mean = next_dist_online.mean(dim=-1)  # (B, A)
                next_actions = next_q_mean.argmax(dim=1, keepdim=True)  # (B, 1)

                next_dist_target = self.target(next_obs)  # (B, A, N)
                next_dist_sa = next_dist_target.gather(
                    1, next_actions.view(-1, 1, 1).expand(-1, 1, N)
                ).squeeze(1)  # (B, N)

                target_dist = rewards.unsqueeze(-1) + (1.0 - dones).unsqueeze(-1) * self.gamma * next_dist_sa

            # Pairwise TD errors delta_{ij} = T Z_j - Z_i
            # dist_sa: (B, N), target_dist: (B, N)
            td_errors = target_dist.unsqueeze(1) - dist_sa.unsqueeze(2)  # (B, N, N)

            # Smooth L1 (Huber) loss per (i,j) pair without relying on implicit
            # broadcasting to avoid PyTorch size mismatch warnings.
            abs_delta = td_errors.abs()
            # Default SmoothL1Loss with beta=1.0:
            # 0.5 * x^2  if |x| < 1
            # |x| - 0.5  otherwise
            huber = torch.where(
                abs_delta < 1.0,
                0.5 * td_errors * td_errors,
                abs_delta - 0.5,
            )  # (B, N, N)

            # Quantile regression weights |τ_i - 1_{delta<0}|
            tau = taus.view(1, N, 1)
            indicator = (td_errors.detach() < 0.0).float()
            quantile_weight = torch.abs(tau - indicator)

            loss_per_element = quantile_weight * huber  # (B, N, N)
            # Average over target quantiles, sum over current quantiles -> (B,)
            loss_per_sample = loss_per_element.mean(dim=2).sum(dim=1)
            # Apply PER importance sampling weights
            loss = (loss_per_sample * weights).mean()

            # For PER priorities / logging, compute expectation TD errors.
            current_q = dist_sa.mean(dim=1)  # (B,)
            target_q = target_dist.mean(dim=1)  # (B,)
            td_expectation = target_q - current_q
            return loss, td_expectation, current_q, target_q

        # Forward + loss (AMP optional)
        if self.use_amp:
            with self._autocast_cm():
                loss, td, current_q, target_q = _compute_loss()
        else:
            loss, td, current_q, target_q = _compute_loss()

        # Optim step
        self.optimizer.zero_grad(set_to_none=True)
        if self.use_amp:
            self.scaler.scale(loss).backward()
            if self.grad_clip is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
            # Update learning rate from schedule before stepping
            lr = float(self.lr_schedule(self.global_step))
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
            # Update learning rate from schedule before stepping
            lr = float(self.lr_schedule(self.global_step))
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.optimizer.step()

        # Update PER priorities using expectation TD error.
        td_np = td.detach().abs().float().cpu().numpy()
        self.buffer.update_priorities(indices, td_np)

        # Target update
        if self.soft:
            self._soft_update()
        else:
            self._hard_update_if_due()

        # Logging
        self._updates += 1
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
                        "predict": float(current_q.detach().mean().item()),
                        "target": float(target_q.detach().mean().item()),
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


__all__ = ["SnakePerDuelingDDQNAgent", "SnakePerQRDQNAgent"]
