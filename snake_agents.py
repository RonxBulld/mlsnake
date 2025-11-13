"""Standalone PER + Dueling Double DQN agent without Xuance.

English: Minimal training loop and agent for the Snake Gym env.
中文：去除 Xuance 依赖的 PER+Dueling Double DQN 智能体与训练流程。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from types import SimpleNamespace
from typing import Callable, Optional, Dict, Any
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
        self.tau = float(getattr(config, "target_tau", 0.005))

        # Replay
        self.batch_size = int(getattr(config, "batch_size", 256))
        self.buffer = PrioritizedReplayBuffer(
            capacity=int(getattr(config, "buffer_size", 50000)),
            obs_shape=(c, h, w),
            alpha=float(getattr(config, "PER_alpha", 0.6)),
            beta0=float(getattr(config, "PER_beta0", 0.4)),
            beta_steps=int(getattr(config, "decay_step_greedy", 150000)),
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
                obs, _ = self.env.reset()
                # 环境在 step() 里已在 episode 结束时记录 foods；
                # 避免重复追加导致计数翻倍，从而使 100 的触发条件永远不命中。
                # Log episode summaries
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
                    # 最大单回合吃到食物数（包含当前回合）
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
                            }
                        )
                    except Exception:
                        pass
                ep_reward = 0.0
                foods_this_ep = 0
                ep_len = 0

    def save_model(self, path: str) -> None:
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"online": self.online.state_dict()}, path)

    # ----- Internal -----
    def _epsilon(self) -> float:
        t = min(1.0, self.global_step / max(1, self.eps_decay_steps))
        return (1 - t) * self.eps_start + t * self.eps_end

    def _soft_update(self) -> None:
        tau = self.tau
        with torch.no_grad():
            for p, tp in zip(self.online.parameters(), self.target.parameters()):
                tp.data.mul_(1 - tau).add_(tau * p.data)

    def _hard_update_if_due(self) -> None:
        if self.global_step % max(1, self.sync_frequency) == 0:
            self.target.load_state_dict(self.online.state_dict())

    def _learn_step(self) -> None:
        batch = self.buffer.sample(self.batch_size)
        obs = torch.as_tensor(batch["obs"], device=self.device)
        actions = torch.as_tensor(batch["actions"], device=self.device)
        next_obs = torch.as_tensor(batch["obs_next"], device=self.device)
        rewards = torch.as_tensor(batch["rewards"], device=self.device)
        dones = torch.as_tensor(batch["terminals"], dtype=torch.float32, device=self.device)
        weights = torch.as_tensor(batch["weights"], device=self.device)
        indices = batch["indices"]

        # Q(s,a)
        q = self.online(obs)
        q_sa = q.gather(1, actions.view(-1, 1)).squeeze(1)

        with torch.no_grad():
            # Double DQN target: a* from online, Q' from target
            next_q_online = self.online(next_obs)
            next_actions = next_q_online.argmax(dim=1, keepdim=True)
            next_q_target = self.target(next_obs)
            next_q = next_q_target.gather(1, next_actions).squeeze(1)
            target = rewards + (1.0 - dones) * self.gamma * next_q

        td = target - q_sa
        loss = (self.criterion(q_sa, target) * weights).mean()

        self.optimizer.zero_grad(set_to_none=True)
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


__all__ = ["SnakePerDuelingDDQNAgent"]
