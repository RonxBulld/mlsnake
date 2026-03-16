"""Standalone PER + Dueling Double DQN agent (algorithm state only)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from mlsnake.config.schema import AgentConfig, RuntimeConfig, SnakeConfig
from mlsnake.config.schedules import Schedule, constant_schedule, linear_schedule
from mlsnake.models import DuelingDQN
from mlsnake.replay import PrioritizedReplayBuffer

from .learning import _DqnLearningMixin


def _resolve_agent_specs(
    *,
    env: Any | None,
    obs_shape: tuple[int, int, int] | None,
    n_actions: int | None,
) -> tuple[tuple[int, int, int], int]:
    """Resolve observation/action specs without keeping an env dependency."""

    if env is not None:
        if obs_shape is None:
            obs_shape = tuple(int(v) for v in env.observation_space.shape)
        if n_actions is None:
            n_actions = int(env.action_space.n)

    if obs_shape is None or n_actions is None:
        raise TypeError("Must provide env or both obs_shape and n_actions.")

    resolved_shape = tuple(int(v) for v in obs_shape)
    if len(resolved_shape) != 3:
        raise ValueError(f"obs_shape must be CHW, got {resolved_shape}")
    return resolved_shape, int(n_actions)


class SnakePerDuelingDDQNAgent(_DqnLearningMixin):
    """Python-only DQN agent with PER, double targets and dueling heads."""

    def __init__(
        self,
        config: SnakeConfig,
        env: Any | None = None,
        *,
        obs_shape: tuple[int, int, int] | None = None,
        n_actions: int | None = None,
        logger: Any = None,
    ) -> None:
        self.config: SnakeConfig = config
        self.runtime_config: RuntimeConfig = self.config.runtime
        self.agent_config: AgentConfig = self.config.agent
        self.logger = logger
        self.obs_shape, self.n_actions = _resolve_agent_specs(
            env=env,
            obs_shape=obs_shape,
            n_actions=n_actions,
        )

        dev = str(self.runtime_config.device)
        if dev.startswith("cuda") and not torch.cuda.is_available():
            dev = "cpu"
        self.device = torch.device(dev)
        if self.device.type == "cuda":
            try:
                torch.backends.cudnn.benchmark = True
            except Exception:
                pass

        self.use_amp = bool(self.agent_config.use_amp) and self.device.type == "cuda"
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

        c, h, w = self.obs_shape

        use_noisy = bool(self.agent_config.use_noisy)
        self.use_noisy = bool(use_noisy)
        noisy_std_init = float(self.agent_config.noisy_std_init)
        self.online = DuelingDQN(
            in_shape=(c, h, w),
            n_actions=self.n_actions,
            kernels=self.agent_config.kernels,
            strides=self.agent_config.strides,
            filters=self.agent_config.filters,
            fc_hidden=self.agent_config.fc_hidden_sizes,
            activation=self.agent_config.activation,
            use_noisy=use_noisy,
            noisy_std_init=noisy_std_init,
        ).to(self.device)
        self.target = DuelingDQN(
            in_shape=(c, h, w),
            n_actions=self.n_actions,
            kernels=self.agent_config.kernels,
            strides=self.agent_config.strides,
            filters=self.agent_config.filters,
            fc_hidden=self.agent_config.fc_hidden_sizes,
            activation=self.agent_config.activation,
            use_noisy=use_noisy,
            noisy_std_init=noisy_std_init,
        ).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        base_lr = float(self.agent_config.learning_rate)
        warmup_steps = int(self.agent_config.lr_warmup_steps)
        decay_from = int(self.agent_config.lr_decay_from_steps)
        decay_steps = int(self.agent_config.lr_decay_steps)
        lr_final_factor = float(self.agent_config.lr_final_factor)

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
        self.gamma = float(self.agent_config.gamma)
        self.criterion = nn.SmoothL1Loss(reduction="none")
        self.grad_clip = (
            float(self.agent_config.grad_clip_norm)
            if bool(self.agent_config.use_grad_clip)
            else None
        )

        self.sync_frequency = int(self.agent_config.sync_frequency)
        self.soft = str(self.agent_config.target_update_type).lower() == "soft"
        self.tau = float(self.agent_config.target_tau)
        self.tau_warmup_value = self.agent_config.target_tau_warmup_value
        self.tau_warmup_steps = int(self.agent_config.target_tau_warmup_steps)
        if self.tau_warmup_value is not None:
            try:
                self.tau_warmup_value = float(self.tau_warmup_value)
            except Exception:
                self.tau_warmup_value = None

        self.batch_size = int(self.agent_config.batch_size)
        self.buffer = PrioritizedReplayBuffer(
            capacity=int(self.agent_config.buffer_size),
            obs_shape=(c, h, w),
            alpha=float(self.agent_config.per_alpha),
            beta0=float(self.agent_config.per_beta0),
            beta_steps=int(self.agent_config.per_beta_steps),
            dtype=np.uint8,
            recency_bias=float(self.agent_config.recency_bias),
            recency_power=float(self.agent_config.recency_power),
            logger=logger,
        )

        eps_start = float(self.agent_config.start_greedy)
        eps_end = float(self.agent_config.end_greedy)
        eps_decay_steps = int(self.agent_config.decay_step_greedy)
        self._eps_schedule: Schedule = linear_schedule(
            start=eps_start,
            end=eps_end,
            duration=max(1, eps_decay_steps),
            t0=0,
        )

        self.n_step = int(max(1, self.agent_config.n_step))

        self.short_ep_min_len = int(self.agent_config.short_ep_min_len)
        self.short_ep_penalty = float(self.agent_config.short_ep_penalty)
        self.short_ep_from_steps = int(self.agent_config.short_ep_from_steps)
        self.starv_extra_penalty = float(self.agent_config.starvation_extra_penalty)
        self.starv_extra_from_steps = int(self.agent_config.starvation_extra_from_steps)

        self.training_frequency = int(self.agent_config.training_frequency)
        self.start_training = int(self.agent_config.start_training)

        self.global_step = 0
        self.episode = 0
        self._updates = 0

    def act(self, obs: np.ndarray) -> int:
        eps = float(self._epsilon())
        if np.random.rand() < eps:
            return int(np.random.randint(self.n_actions))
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
