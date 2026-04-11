"""QR-DQN + CVaR variant for Snake (PER + Double targets + Dueling heads)."""

from __future__ import annotations

import numpy as np
import torch

from mlsnake.config.schema import SnakeConfig
from mlsnake.models import DuelingQRDQN

from .dqn_agent import SnakePerDuelingDDQNAgent


def build_lower_tail_weight_vector(
    taus: torch.Tensor,
    *,
    fraction: float,
    weight: float,
) -> torch.Tensor:
    """Return per-quantile loss weights that emphasize the lower tail."""

    if float(fraction) <= 0.0 or float(weight) <= 1.0:
        return torch.ones_like(taus)
    tail_mask = taus <= float(fraction)
    extra = torch.ones_like(taus)
    return torch.where(tail_mask, torch.full_like(taus, float(weight)), extra)


class SnakePerQRDQNAgent(SnakePerDuelingDDQNAgent):
    """PER + Double QR-DQN agent with optional CVaR-based action selection."""

    def __init__(
        self,
        config: SnakeConfig,
        env: Any | None = None,
        *,
        obs_shape: tuple[int, int, int] | None = None,
        n_actions: int | None = None,
        logger: Any = None,
    ) -> None:
        super().__init__(
            config,
            env,
            obs_shape=obs_shape,
            n_actions=n_actions,
            logger=logger,
        )

        c, h, w = self.obs_shape
        agent_cfg = self.agent_config
        self.num_quantiles = int(agent_cfg.num_quantiles)
        if self.num_quantiles <= 0:
            self.num_quantiles = 51

        use_noisy = bool(agent_cfg.use_noisy)
        self.use_noisy = bool(use_noisy)
        noisy_std_init = float(agent_cfg.noisy_std_init)

        self.online = DuelingQRDQN(
            in_shape=(c, h, w),
            n_actions=self.n_actions,
            num_quantiles=self.num_quantiles,
            kernels=agent_cfg.kernels,
            strides=agent_cfg.strides,
            filters=agent_cfg.filters,
            fc_hidden=agent_cfg.fc_hidden_sizes,
            activation=agent_cfg.activation,
            use_noisy=use_noisy,
            noisy_std_init=noisy_std_init,
        ).to(self.device)
        self.target = DuelingQRDQN(
            in_shape=(c, h, w),
            n_actions=self.n_actions,
            num_quantiles=self.num_quantiles,
            kernels=agent_cfg.kernels,
            strides=agent_cfg.strides,
            filters=agent_cfg.filters,
            fc_hidden=agent_cfg.fc_hidden_sizes,
            activation=agent_cfg.activation,
            use_noisy=use_noisy,
            noisy_std_init=noisy_std_init,
        ).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.taus = torch.linspace(
            0.0 + 0.5 / float(self.num_quantiles),
            1.0 - 0.5 / float(self.num_quantiles),
            self.num_quantiles,
            device=self.device,
        )

        self.cvar_alpha = float(agent_cfg.cvar_alpha)
        self.cvar_alpha = float(np.clip(self.cvar_alpha, 1e-3, 1.0))

        self.target_agg = str(agent_cfg.qrdqn_target_agg).lower()
        target_cvar_alpha = (
            self.cvar_alpha
            if agent_cfg.qrdqn_target_cvar_alpha is None
            else float(agent_cfg.qrdqn_target_cvar_alpha)
        )
        self.target_cvar_alpha = float(target_cvar_alpha)
        self.target_cvar_alpha = float(np.clip(self.target_cvar_alpha, 1e-3, 1.0))
        self.lower_tail_quantile_fraction = float(
            np.clip(agent_cfg.lower_tail_quantile_fraction, 0.0, 1.0)
        )
        self.lower_tail_quantile_weight = float(max(1.0, agent_cfg.lower_tail_quantile_weight))

        base_lr = float(agent_cfg.learning_rate)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=base_lr, eps=1e-5)

    def _get_taus(self) -> torch.Tensor:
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

    def act(self, obs: np.ndarray) -> int:
        eps = float(self._epsilon())
        if np.random.rand() < eps:
            return int(np.random.randint(self.n_actions))
        with torch.no_grad():
            self._maybe_reset_noise()
            x = torch.as_tensor(obs, device=self.device).unsqueeze(0)
            dist = self.online(x)
            q = self._cvar_from_dist(dist, float(self.cvar_alpha))
            return int(q.argmax(dim=1).item())

    def _q_values_batch(self, obs_batch: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            self._maybe_reset_noise()
            x = torch.as_tensor(obs_batch, device=self.device)
            dist = self.online(x)
            q = self._cvar_from_dist(dist, float(self.cvar_alpha))
            return q

    def _learn_step(self) -> None:
        batch = self._prepare_replay_batch(self.buffer.sample(int(self.batch_size)))

        self._maybe_reset_noise()

        obs = batch["obs"]
        actions = batch["actions"]
        next_obs = batch["obs_next"]
        rewards = batch["rewards"]
        dones = batch["terminals"].float()
        discounts = batch["discounts"]
        weights = batch["weights"]
        indices = batch["indices"]

        taus = self._get_taus()
        n_q = int(self.num_quantiles)
        lower_tail_weights = build_lower_tail_weight_vector(
            taus,
            fraction=float(self.lower_tail_quantile_fraction),
            weight=float(self.lower_tail_quantile_weight),
        )

        def _compute_loss():
            dist = self.online(obs)
            dist_sa = dist.gather(1, actions.view(-1, 1, 1).expand(-1, 1, n_q)).squeeze(1)

            with torch.no_grad():
                next_dist_online = self.online(next_obs)
                if str(self.target_agg) == "cvar":
                    next_q = self._cvar_from_dist(next_dist_online, float(self.target_cvar_alpha))
                else:
                    next_q = next_dist_online.mean(dim=-1)
                next_actions = next_q.argmax(dim=1, keepdim=True)

                next_dist_target = self.target(next_obs)
                next_dist_sa = next_dist_target.gather(
                    1, next_actions.view(-1, 1, 1).expand(-1, 1, n_q)
                ).squeeze(1)

                target_dist = rewards.unsqueeze(-1) + (1.0 - dones).unsqueeze(-1) * discounts.unsqueeze(-1) * next_dist_sa

            td_errors = target_dist.unsqueeze(1) - dist_sa.unsqueeze(2)

            abs_delta = td_errors.abs()
            huber = torch.where(abs_delta < 1.0, 0.5 * td_errors * td_errors, abs_delta - 0.5)

            tau = taus.view(1, n_q, 1)
            indicator = (td_errors.detach() < 0.0).float()
            quantile_weight = torch.abs(tau - indicator)
            quantile_weight = quantile_weight * lower_tail_weights.view(1, n_q, 1)

            loss_per_element = quantile_weight * huber
            loss_per_sample = loss_per_element.mean(dim=2).sum(dim=1)
            loss = (loss_per_sample * weights).mean()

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

        self._update_buffer_priorities(indices, td)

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
