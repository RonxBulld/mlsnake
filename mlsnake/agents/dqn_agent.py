"""Standalone PER + Dueling Double DQN agent (core logic)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from mlsnake.config.schedules import Schedule, constant_schedule, linear_schedule
from mlsnake.models import DuelingDQN
from mlsnake.replay import PrioritizedReplayBuffer
from mlsnake.training.runners.single import _DqnTrainSingleEnvMixin
from mlsnake.training.runners.vector import _DqnTrainVectorEnvMixin

from .learning import _DqnLearningMixin


def _as_namespace(d: dict) -> SimpleNamespace:
    return SimpleNamespace(**d)


class SnakePerDuelingDDQNAgent(
    _DqnLearningMixin, _DqnTrainVectorEnvMixin, _DqnTrainSingleEnvMixin
):
    """Python-only DQN agent with PER, double targets and dueling heads."""

    def __init__(self, config: Any, env: Any, logger: Any = None) -> None:
        if isinstance(config, dict):
            config = _as_namespace(config)
        self.config = config
        self.env = env
        self.logger = logger

        dev = str(getattr(config, "device", "cpu"))
        if dev.startswith("cuda") and not torch.cuda.is_available():
            dev = "cpu"
        self.device = torch.device(dev)
        if self.device.type == "cuda":
            try:
                torch.backends.cudnn.benchmark = True
            except Exception:
                pass

        self.use_amp = bool(getattr(config, "use_amp", dev.startswith("cuda"))) and self.device.type == "cuda"
        if self.use_amp:
            try:
                from torch import amp as torch_amp

                self._autocast_cm = lambda: torch_amp.autocast(device_type="cuda", enabled=True)
                try:
                    self.scaler = torch_amp.GradScaler("cuda")
                except Exception:
                    self.scaler = torch_amp.GradScaler(enabled=True)
            except Exception:
                self.use_amp = False

        c, h, w = env.observation_space.shape
        n_actions = int(env.action_space.n)

        use_noisy = bool(getattr(config, "use_noisy", False))
        self.use_noisy = bool(use_noisy)
        noisy_std_init = float(getattr(config, "noisy_std_init", 0.5))
        self.online = DuelingDQN(
            in_shape=(c, h, w),
            n_actions=n_actions,
            kernels=getattr(config, "kernels", (3, 3, 3)),
            strides=getattr(config, "strides", (1, 1, 2)),
            filters=getattr(config, "filters", (8, 16, 32)),
            fc_hidden=getattr(config, "fc_hidden_sizes", (32, 16)),
            activation=getattr(config, "activation", "relu"),
            use_noisy=use_noisy,
            noisy_std_init=noisy_std_init,
        ).to(self.device)
        self.target = DuelingDQN(
            in_shape=(c, h, w),
            n_actions=n_actions,
            kernels=getattr(config, "kernels", (3, 3, 3)),
            strides=getattr(config, "strides", (1, 1, 2)),
            filters=getattr(config, "filters", (8, 16, 32)),
            fc_hidden=getattr(config, "fc_hidden_sizes", (32, 16)),
            activation=getattr(config, "activation", "relu"),
            use_noisy=use_noisy,
            noisy_std_init=noisy_std_init,
        ).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        base_lr = float(getattr(config, "learning_rate", 2e-4))
        warmup_steps = int(getattr(config, "lr_warmup_steps", 0))
        decay_from = int(getattr(config, "lr_decay_from_steps", 0))
        decay_steps = int(getattr(config, "lr_decay_steps", 0))
        lr_final_factor = float(getattr(config, "lr_final_factor", 1.0))

        if warmup_steps <= 0 and (decay_steps <= 0 or lr_final_factor == 1.0):
            self.lr_schedule: Schedule = constant_schedule(base_lr)
        else:
            def _lr_fn(t: int) -> float:
                t = int(t)
                if warmup_steps > 0 and t < warmup_steps:
                    return base_lr * (t / float(max(1, warmup_steps)))
                if decay_steps <= 0 or t < decay_from:
                    return base_lr
                x = (t - decay_from) / float(max(1, decay_steps))
                x = max(0.0, min(1.0, x))
                factor = (1.0 - x) + x * lr_final_factor
                return base_lr * factor

            self.lr_schedule = Schedule(_lr_fn)

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=base_lr, eps=1e-5)
        self.gamma = float(getattr(config, "gamma", 0.99))
        self.criterion = nn.SmoothL1Loss(reduction="none")
        self.grad_clip = (
            float(getattr(config, "grad_clip_norm", 0.3))
            if bool(getattr(config, "use_grad_clip", True))
            else None
        )

        self.sync_frequency = int(getattr(config, "sync_frequency", 500))
        self.soft = str(getattr(config, "target_update_type", "soft")).lower() == "soft"
        self.tau = float(getattr(config, "target_tau", 0.003))
        self.tau_warmup_value = getattr(config, "target_tau_warmup_value", None)
        self.tau_warmup_steps = int(getattr(config, "target_tau_warmup_steps", 0))
        if self.tau_warmup_value is not None:
            try:
                self.tau_warmup_value = float(self.tau_warmup_value)
            except Exception:
                self.tau_warmup_value = None

        self.batch_size = int(getattr(config, "batch_size", 256))
        self.buffer = PrioritizedReplayBuffer(
            capacity=int(getattr(config, "buffer_size", 50_000)),
            obs_shape=(c, h, w),
            alpha=float(getattr(config, "PER_alpha", 0.6)),
            beta0=float(getattr(config, "PER_beta0", 0.6)),
            beta_steps=int(getattr(config, "PER_beta_steps", getattr(config, "running_steps", 150_000))),
            dtype=np.uint8,
            recency_bias=float(getattr(config, "recency_bias", 0.0)),
            recency_power=float(getattr(config, "recency_power", 1.0)),
        )

        eps_start = float(getattr(config, "start_greedy", 1.0))
        eps_end = float(getattr(config, "end_greedy", 0.05))
        eps_decay_steps = int(getattr(config, "decay_step_greedy", 150_000))
        self._eps_schedule: Schedule = linear_schedule(
            start=eps_start,
            end=eps_end,
            duration=max(1, eps_decay_steps),
            t0=0,
        )

        self.n_step = int(max(1, getattr(config, "n_step", 1)))

        self.short_ep_min_len = int(getattr(config, "short_ep_min_len", 0))
        self.short_ep_penalty = float(getattr(config, "short_ep_penalty", 0.0))
        self.short_ep_from_steps = int(getattr(config, "short_ep_from_steps", 0))
        self.starv_extra_penalty = float(getattr(config, "starvation_extra_penalty", 0.0))
        self.starv_extra_from_steps = int(getattr(config, "starvation_extra_from_steps", 0))

        self.training_frequency = int(getattr(config, "training_frequency", 8))
        self.start_training = int(getattr(config, "start_training", 10_000))

        self.global_step = 0
        self.episode = 0
        self._updates = 0

    def act(self, obs: np.ndarray) -> int:
        eps = float(self._epsilon())
        if np.random.rand() < eps:
            return int(self.env.action_space.sample())
        with torch.no_grad():
            self._maybe_reset_noise()
            x = torch.as_tensor(obs, device=self.device).unsqueeze(0)
            q = self.online(x)
            if q.dim() == 3:
                q = q.mean(dim=-1)
            return int(q.argmax(dim=1).item())

    def _q_values_batch(self, obs_batch: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            self._maybe_reset_noise()
            x = torch.as_tensor(obs_batch, device=self.device)
            q = self.online(x)
            if q.dim() == 3:
                q = q.mean(dim=-1)
            return q

    def train(
        self,
        total_env_steps: int,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        progress_interval: int = 1000,
    ) -> None:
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

    def _epsilon(self) -> float:
        return float(self._eps_schedule(int(self.global_step)))

    def _maybe_reset_noise(self) -> None:
        if not bool(getattr(self, "use_noisy", False)):
            return
        if not bool(getattr(self.online, "training", False)):
            return
        try:
            self.online.reset_noise()
        except Exception:
            pass

    def _current_tau(self) -> float:
        if self.tau_warmup_value is not None and int(self.global_step) < int(self.tau_warmup_steps):
            return float(self.tau_warmup_value)
        return float(self.tau)

    def _apply_episode_end_shaping(
        self,
        base_reward: float,
        *,
        ep_len: int,
        foods_this_ep: int,
        ep_reward: float,
        reason: Optional[str],
    ) -> float:
        r = float(base_reward)
        gs = int(self.global_step)

        if (
            self.short_ep_min_len > 0
            and self.short_ep_penalty != 0.0
            and gs >= int(self.short_ep_from_steps)
        ):
            if int(ep_len) < int(self.short_ep_min_len) and int(foods_this_ep) <= 0:
                r += float(self.short_ep_penalty)

        if (
            self.starv_extra_penalty != 0.0
            and gs >= int(self.starv_extra_from_steps)
            and isinstance(reason, str)
            and reason == "starvation"
        ):
            r += float(self.starv_extra_penalty)

        return float(r)
