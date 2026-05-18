"""QR-DQN + CVaR variant for Snake (PER + Double targets + Dueling heads)."""

from __future__ import annotations

import numpy as np
import torch

from mlsnake.config.schema import SnakeConfig
from mlsnake.models import DuelingQRDQN
from mlsnake.state_conditioning import (
    qrdqn_cvar_values,
    resolve_effective_cvar_alpha,
)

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
            use_coord_channels=bool(agent_cfg.use_coord_channels),
            use_spatial_attention=bool(
                getattr(agent_cfg, "use_spatial_attention", False)
            ),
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
            use_coord_channels=bool(agent_cfg.use_coord_channels),
            use_spatial_attention=bool(
                getattr(agent_cfg, "use_spatial_attention", False)
            ),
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
        self.use_state_conditional_cvar = bool(
            getattr(agent_cfg, "use_state_conditional_cvar", False)
        )
        self.state_cvar_alpha_open = float(
            getattr(agent_cfg, "state_cvar_alpha_open", self.cvar_alpha)
        )
        self.state_cvar_alpha_closed = float(
            getattr(agent_cfg, "state_cvar_alpha_closed", self.cvar_alpha)
        )
        self.state_cvar_safe_action_threshold = int(
            getattr(agent_cfg, "state_cvar_safe_action_threshold", 0)
        )
        self.state_cvar_hunger_trigger = float(
            getattr(agent_cfg, "state_cvar_hunger_trigger", 1.0)
        )
        self.state_cvar_use_for_targets = bool(
            getattr(agent_cfg, "state_cvar_use_for_targets", True)
        )
        self.lower_tail_quantile_fraction = float(
            np.clip(agent_cfg.lower_tail_quantile_fraction, 0.0, 1.0)
        )
        self.lower_tail_quantile_weight = float(max(1.0, agent_cfg.lower_tail_quantile_weight))
        self.use_failure_mode_aux_head = bool(agent_cfg.use_failure_mode_aux_head)
        self.failure_mode_head = None
        self.use_food_survival_aux_heads = bool(agent_cfg.use_food_survival_aux_heads)
        self.food_within_k_head = None
        self.survival_horizon_head = None
        self._optim_params = list(self.online.parameters())
        if self.use_failure_mode_aux_head:
            self.failure_mode_head = torch.nn.Linear(int(self.online.latent_dim), 3).to(self.device)
            self._optim_params = self._optim_params + list(self.failure_mode_head.parameters())
        if self.use_food_survival_aux_heads:
            latent_dim = int(self.online.latent_dim)
            self.food_within_k_head = torch.nn.Linear(latent_dim, 1).to(self.device)
            self.survival_horizon_head = torch.nn.Linear(latent_dim, 1).to(self.device)
            self._optim_params = self._optim_params + list(self.food_within_k_head.parameters())
            self._optim_params = self._optim_params + list(self.survival_horizon_head.parameters())

        base_lr = float(agent_cfg.learning_rate)
        self.optimizer = torch.optim.Adam(self._optim_params, lr=base_lr, eps=1e-5)

    def _get_taus(self) -> torch.Tensor:
        if not isinstance(self.taus, torch.Tensor) or self.taus.device != self.device:
            self.taus = self.taus.to(self.device)
        return self.taus

    def _cvar_from_dist(
        self,
        dist: torch.Tensor,
        alpha: float | torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate ``(B, A, N)`` quantiles into scalar action values."""

        return qrdqn_cvar_values(dist, alpha, taus=self._get_taus())

    def _effective_cvar_alpha(
        self,
        *,
        safe_mask: Any | None = None,
        hunger_ratio: Any | None = None,
        batch_size: int | None = None,
        default_alpha: float | None = None,
        state_meta_valid: Any | None = None,
    ) -> torch.Tensor:
        """Resolve one action-selection alpha per state."""

        return resolve_effective_cvar_alpha(
            default_alpha=float(
                self.cvar_alpha if default_alpha is None else default_alpha
            ),
            use_state_conditional_cvar=bool(self.use_state_conditional_cvar),
            safe_mask=safe_mask,
            hunger_ratio=hunger_ratio,
            alpha_open=float(self.state_cvar_alpha_open),
            alpha_closed=float(self.state_cvar_alpha_closed),
            safe_action_threshold=int(self.state_cvar_safe_action_threshold),
            hunger_trigger=float(self.state_cvar_hunger_trigger),
            batch_size=batch_size,
            state_meta_valid=state_meta_valid,
            device=self.device,
        )

    def act(
        self,
        obs: np.ndarray,
        *,
        safe_mask: Any | None = None,
        hunger_ratio: Any | None = None,
    ) -> int:
        eps = float(self._epsilon())
        if np.random.rand() < eps:
            return int(np.random.randint(self.n_actions))
        with torch.no_grad():
            self._maybe_reset_noise()
            x = torch.as_tensor(obs, device=self.device).unsqueeze(0)
            dist = self.online(x)
            alpha = self._effective_cvar_alpha(
                safe_mask=safe_mask,
                hunger_ratio=hunger_ratio,
                batch_size=1,
            )
            q = self._cvar_from_dist(dist, alpha)
            return int(q.argmax(dim=1).item())

    def _q_values_batch(
        self,
        obs_batch: np.ndarray,
        *,
        safe_mask: Any | None = None,
        hunger_ratio: Any | None = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            self._maybe_reset_noise()
            x = torch.as_tensor(obs_batch, device=self.device)
            dist = self.online(x)
            alpha = self._effective_cvar_alpha(
                safe_mask=safe_mask,
                hunger_ratio=hunger_ratio,
                batch_size=int(x.shape[0]),
            )
            q = self._cvar_from_dist(dist, alpha)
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
        teacher_actions = batch["teacher_actions"]
        teacher_valid = batch["teacher_valid"]
        episode_outcome_codes = batch["episode_outcome_codes"]
        episode_outcome_valid = batch["episode_outcome_valid"]
        next_safe_masks = batch["next_safe_masks"]
        next_hunger_ratios = batch["next_hunger_ratios"]
        next_state_meta_valid = batch["next_state_meta_valid"]
        food_within_k_labels = batch["food_within_k_labels"]
        survival_horizon_labels = batch["survival_horizon_labels"]
        aux_target_valid = batch["aux_target_valid"]
        weights = batch["weights"]
        indices = batch["indices"]
        replay_stats = getattr(self.buffer, "last_sample_stats", {})

        taus = self._get_taus()
        n_q = int(self.num_quantiles)
        lower_tail_weights = build_lower_tail_weight_vector(
            taus,
            fraction=float(self.lower_tail_quantile_fraction),
            weight=float(self.lower_tail_quantile_weight),
        )

        def _compute_loss():
            dist, latent = self.online.forward_with_latent(obs)
            dist_sa = dist.gather(1, actions.view(-1, 1, 1).expand(-1, 1, n_q)).squeeze(1)

            with torch.no_grad():
                next_dist_online = self.online(next_obs)
                if bool(self.use_state_conditional_cvar) and bool(self.state_cvar_use_for_targets):
                    next_alpha = self._effective_cvar_alpha(
                        safe_mask=next_safe_masks,
                        hunger_ratio=next_hunger_ratios,
                        batch_size=int(next_obs.shape[0]),
                        default_alpha=float(self.target_cvar_alpha),
                        state_meta_valid=next_state_meta_valid,
                    )
                    next_q = self._cvar_from_dist(next_dist_online, next_alpha)
                elif str(self.target_agg) == "cvar":
                    next_q = self._cvar_from_dist(
                        next_dist_online,
                        float(self.target_cvar_alpha),
                    )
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
            td_loss = (loss_per_sample * weights).mean()

            current_q = dist_sa.mean(dim=1)
            target_q = target_dist.mean(dim=1)
            td_expectation = target_q - current_q
            policy_q = self._cvar_from_dist(dist, float(self.cvar_alpha))
            distill_scaled, distill_raw, teacher_rate, active_samples = self._safe_greedy_distill_terms(
                action_values=policy_q,
                teacher_actions=teacher_actions,
                teacher_valid=teacher_valid,
            )
            gap_scaled, gap_raw, gap_active_samples = self._safe_gap_penalty_terms(
                action_values=policy_q,
                teacher_actions=teacher_actions,
                teacher_valid=teacher_valid,
            )
            if self.failure_mode_head is not None:
                failure_logits = self.failure_mode_head(latent)
            else:
                failure_logits = latent.new_zeros((int(latent.shape[0]), 3))
            failure_scaled, failure_raw, failure_valid_rate, _failure_active = self._failure_mode_aux_terms(
                logits=failure_logits,
                episode_outcome_codes=episode_outcome_codes,
                episode_outcome_valid=episode_outcome_valid,
            )
            if self.food_within_k_head is not None and self.survival_horizon_head is not None:
                food_logits = self.food_within_k_head(latent)
                survival_logits = self.survival_horizon_head(latent)
            else:
                food_logits = latent.new_zeros((int(latent.shape[0]), 1))
                survival_logits = latent.new_zeros((int(latent.shape[0]), 1))
            food_survival_scaled, food_survival_raw, food_survival_valid_rate, _food_survival_active = self._food_survival_aux_terms(
                food_logits=food_logits,
                survival_logits=survival_logits,
                food_within_k_labels=food_within_k_labels,
                survival_horizon_labels=survival_horizon_labels,
                aux_target_valid=aux_target_valid,
            )
            total_loss = td_loss + distill_scaled + gap_scaled + failure_scaled + food_survival_scaled
            return (
                total_loss,
                td_loss,
                distill_raw,
                teacher_rate,
                active_samples,
                gap_raw,
                gap_active_samples,
                failure_raw,
                failure_valid_rate,
                food_survival_raw,
                food_survival_valid_rate,
                td_expectation,
                current_q,
                target_q,
            )

        if self.use_amp:
            with self._autocast_cm():
                (
                    total_loss,
                    td_loss,
                    distill_raw,
                    teacher_rate,
                    active_samples,
                    gap_raw,
                    gap_active_samples,
                    failure_raw,
                    failure_valid_rate,
                    food_survival_raw,
                    food_survival_valid_rate,
                    td,
                    current_q,
                    target_q,
                ) = _compute_loss()
        else:
            (
                total_loss,
                td_loss,
                distill_raw,
                teacher_rate,
                active_samples,
                gap_raw,
                gap_active_samples,
                failure_raw,
                failure_valid_rate,
                food_survival_raw,
                food_survival_valid_rate,
                td,
                current_q,
                target_q,
            ) = _compute_loss()

        lr = self._apply_optimizer_step(total_loss)

        self._update_buffer_priorities(indices, td)

        if bool(self.soft):
            self._soft_update()
        else:
            self._hard_update_if_due()

        self._log_learning_metrics(
            loss=td_loss,
            q_predict=current_q,
            q_target=target_q,
            td=td,
            lr=lr,
            distill_loss=distill_raw,
            teacher_rate=teacher_rate,
            active_samples=active_samples,
            safe_gap_loss=gap_raw,
            safe_gap_active_samples=gap_active_samples,
            failure_mode_loss=failure_raw,
            failure_mode_valid_rate=failure_valid_rate,
            food_survival_aux_loss=food_survival_raw,
            food_survival_aux_valid_rate=food_survival_valid_rate,
            replay_stratified_sample_fraction=(
                float(replay_stats.get("stratified_sample_fraction"))
                if isinstance(replay_stats, dict) and "stratified_sample_fraction" in replay_stats
                else None
            ),
            replay_near_miss_sample_fraction=(
                float(replay_stats.get("near_miss_sample_fraction"))
                if isinstance(replay_stats, dict) and "near_miss_sample_fraction" in replay_stats
                else None
            ),
        )
