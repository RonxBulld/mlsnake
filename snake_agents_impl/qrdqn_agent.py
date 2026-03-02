"""QR-DQN + CVaR variant for Snake (PER + Double targets + Dueling heads).

English: Distributional RL often improves long-horizon control without adding
hand-crafted features; CVaR aggregation provides a simple risk knob.
中文：分布式 RL（QR-DQN）不引入特征工程即可提升长视野信用分配；CVaR 聚合提供风险偏好超参。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from dqn_models import DuelingQRDQN
from .dqn_agent import SnakePerDuelingDDQNAgent


class SnakePerQRDQNAgent(SnakePerDuelingDDQNAgent):
    """PER + Double QR-DQN agent with optional CVaR-based action selection."""

    def __init__(self, config: Any, env: Any, logger: Any = None) -> None:
        super().__init__(config, env, logger)

        # Rebuild online/target networks as QR-DQN variants.
        c, h, w = env.observation_space.shape
        n_actions = int(env.action_space.n)
        self.num_quantiles = int(getattr(self.config, "num_quantiles", 51))
        if self.num_quantiles <= 0:
            self.num_quantiles = 51

        use_noisy = bool(getattr(self.config, "use_noisy", False))
        self.use_noisy = bool(use_noisy)
        noisy_std_init = float(getattr(self.config, "noisy_std_init", 0.5))

        self.online = DuelingQRDQN(
            in_shape=(c, h, w),
            n_actions=n_actions,
            num_quantiles=self.num_quantiles,
            kernels=getattr(self.config, "kernels", (3, 3, 3)),
            strides=getattr(self.config, "strides", (1, 1, 2)),
            filters=getattr(self.config, "filters", (8, 16, 32)),
            fc_hidden=getattr(self.config, "fc_hidden_sizes", (32, 16)),
            activation=getattr(self.config, "activation", "relu"),
            use_noisy=use_noisy,
            noisy_std_init=noisy_std_init,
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
            use_noisy=use_noisy,
            noisy_std_init=noisy_std_init,
        ).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        # Quantile locations τ_i in (0,1) for QR loss.
        self.taus = torch.linspace(
            0.0 + 0.5 / float(self.num_quantiles),
            1.0 - 0.5 / float(self.num_quantiles),
            self.num_quantiles,
            device=self.device,
        )

        # CVaR risk level for behavior policy (act()).
        self.cvar_alpha = float(getattr(self.config, "cvar_alpha", 1.0))
        self.cvar_alpha = float(np.clip(self.cvar_alpha, 1e-3, 1.0))

        # Double-target action selection aggregation (mean vs CVaR).
        self.target_agg = str(getattr(self.config, "qrdqn_target_agg", "mean")).lower()
        self.target_cvar_alpha = float(getattr(self.config, "qrdqn_target_cvar_alpha", self.cvar_alpha))
        self.target_cvar_alpha = float(np.clip(self.target_cvar_alpha, 1e-3, 1.0))

        # Optimizer must point to new QR-DQN parameters.
        base_lr = float(getattr(self.config, "learning_rate", 2e-4))
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=base_lr, eps=1e-5)

    # ---- CVaR aggregation helpers ----
    def _get_taus(self) -> torch.Tensor:
        # Ensure taus is always on the correct device.
        if not isinstance(self.taus, torch.Tensor) or self.taus.device != self.device:
            self.taus = self.taus.to(self.device)
        return self.taus

    def _cvar_from_dist(self, dist: torch.Tensor, alpha: float) -> torch.Tensor:
        """Aggregate (B,A,N) quantiles into scalar Q via CVaR or mean."""
        if float(alpha) >= 1.0:
            return dist.mean(dim=-1)
        taus = self._get_taus()
        mask = (taus <= float(alpha)).float()
        if float(mask.sum().item()) <= 0.0:
            return dist.mean(dim=-1)
        mask = mask / mask.sum()
        return (dist * mask.view(1, 1, -1)).sum(dim=-1)

    # ---- Overrides ----
    def act(self, obs: np.ndarray) -> int:
        eps = float(self._epsilon())
        if np.random.rand() < eps:
            return int(self.env.action_space.sample())
        with torch.no_grad():
            self._maybe_reset_noise()
            x = torch.as_tensor(obs, device=self.device).unsqueeze(0)
            dist = self.online(x)  # (1, A, N)
            q = self._cvar_from_dist(dist, float(self.cvar_alpha))
            return int(q.argmax(dim=1).item())

    def _q_values_batch(self, obs_batch: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            self._maybe_reset_noise()
            x = torch.as_tensor(obs_batch, device=self.device)
            dist = self.online(x)  # (B, A, N)
            q = self._cvar_from_dist(dist, float(self.cvar_alpha))
            return q

    def _learn_step(self) -> None:
        batch = self.buffer.sample(int(self.batch_size))

        # Keep NoisyNet noise fixed across all forwards before backward().
        self._maybe_reset_noise()

        obs = torch.from_numpy(batch["obs"]).to(self.device, non_blocking=True)
        actions = torch.from_numpy(batch["actions"]).to(self.device, non_blocking=True)
        next_obs = torch.from_numpy(batch["obs_next"]).to(self.device, non_blocking=True)
        rewards = torch.from_numpy(batch["rewards"]).to(self.device, non_blocking=True)
        dones = torch.from_numpy(batch["terminals"]).to(self.device, non_blocking=True).float()
        discounts = torch.from_numpy(batch["discounts"]).to(self.device, non_blocking=True)
        weights = torch.from_numpy(batch["weights"]).to(self.device, non_blocking=True)
        indices = batch["indices"]

        taus = self._get_taus()
        n_q = int(self.num_quantiles)

        def _compute_loss():
            # dist: (B, A, N)
            dist = self.online(obs)
            dist_sa = dist.gather(1, actions.view(-1, 1, 1).expand(-1, 1, n_q)).squeeze(1)  # (B, N)

            with torch.no_grad():
                # Double DQN: online net for argmax, target net for evaluation.
                next_dist_online = self.online(next_obs)  # (B, A, N)
                if str(self.target_agg) == "cvar":
                    next_q = self._cvar_from_dist(next_dist_online, float(self.target_cvar_alpha))
                else:
                    next_q = next_dist_online.mean(dim=-1)
                next_actions = next_q.argmax(dim=1, keepdim=True)  # (B, 1)

                next_dist_target = self.target(next_obs)  # (B, A, N)
                next_dist_sa = next_dist_target.gather(
                    1, next_actions.view(-1, 1, 1).expand(-1, 1, n_q)
                ).squeeze(1)  # (B, N)

                target_dist = rewards.unsqueeze(-1) + (1.0 - dones).unsqueeze(-1) * discounts.unsqueeze(-1) * next_dist_sa

            # Pairwise TD errors delta_{ij} = T Z_j - Z_i
            td_errors = target_dist.unsqueeze(1) - dist_sa.unsqueeze(2)  # (B, N, N)

            # Huber loss (SmoothL1 with beta=1.0), written explicitly for clarity.
            abs_delta = td_errors.abs()
            huber = torch.where(abs_delta < 1.0, 0.5 * td_errors * td_errors, abs_delta - 0.5)  # (B, N, N)

            # Quantile regression weights |τ_i - 1_{delta<0}|
            tau = taus.view(1, n_q, 1)
            indicator = (td_errors.detach() < 0.0).float()
            quantile_weight = torch.abs(tau - indicator)

            loss_per_element = quantile_weight * huber  # (B, N, N)
            loss_per_sample = loss_per_element.mean(dim=2).sum(dim=1)  # (B,)
            loss = (loss_per_sample * weights).mean()

            # PER priorities: expectation TD error (mean over quantiles).
            current_q = dist_sa.mean(dim=1)
            target_q = target_dist.mean(dim=1)
            td_expectation = target_q - current_q
            return loss, td_expectation, current_q, target_q

        if self.use_amp:
            with self._autocast_cm():
                loss, td, current_q, target_q = _compute_loss()
        else:
            loss, td, current_q, target_q = _compute_loss()

        lr = self._apply_optimizer_step(loss)

        td_np = td.detach().abs().float().cpu().numpy()
        self.buffer.update_priorities(indices, td_np)

        if bool(self.soft):
            self._soft_update()
        else:
            self._hard_update_if_due()

        self._log_learning_metrics(
            loss=loss,
            q_predict=current_q,
            q_target=target_q,
            td=td,
            lr=lr,
        )
