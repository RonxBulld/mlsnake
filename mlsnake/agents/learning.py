"""Learning-step mixin for DQN-family Snake agents."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def safe_greedy_gap_penalty(
    action_values: torch.Tensor,
    teacher_actions: torch.Tensor,
    teacher_valid: torch.Tensor,
    *,
    margin: float,
) -> tuple[torch.Tensor, float | None, int | None]:
    """Return a hinge penalty for unsafe greedy actions with safe alternatives."""

    valid = teacher_valid.to(dtype=torch.bool).reshape(-1)
    active_samples = int(valid.sum().item())
    if active_samples <= 0:
        return action_values.sum() * 0.0, 0.0, 0

    logits = action_values[valid]
    safe_targets = teacher_actions.to(dtype=torch.int64).reshape(-1)[valid]
    greedy_targets = logits.argmax(dim=1)
    safe_q = logits.gather(1, safe_targets.view(-1, 1)).squeeze(1)
    greedy_q = logits.gather(1, greedy_targets.view(-1, 1)).squeeze(1)
    raw_loss = torch.relu(greedy_q - safe_q + float(margin)).mean()
    return raw_loss, float(raw_loss.detach().item()), active_samples


class _DqnLearningMixin:
    """Reusable optimizer/update helpers + vanilla DQN learn step."""

    def _replay_tensor(self, value: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Convert replay outputs into tensors on ``self.device``.

        CPU PER batches arrive as NumPy arrays, while the GPU buffer already
        returns torch tensors. This helper keeps the learning code backend-agnostic.
        """

        if isinstance(value, torch.Tensor):
            tensor = value
            if tensor.device != self.device:
                tensor = tensor.to(self.device, non_blocking=True)
        else:
            tensor = torch.as_tensor(value, device=self.device)

        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype=dtype)
        return tensor

    def _prepare_replay_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Normalize CPU or GPU replay batches into one tensor-centric contract."""

        return {
            "obs": self._replay_tensor(batch["obs"]),
            "actions": self._replay_tensor(batch["actions"], dtype=torch.int64),
            "obs_next": self._replay_tensor(batch["obs_next"]),
            "rewards": self._replay_tensor(batch["rewards"], dtype=torch.float32),
            "terminals": self._replay_tensor(batch["terminals"], dtype=torch.bool),
            "discounts": self._replay_tensor(batch["discounts"], dtype=torch.float32),
            "teacher_actions": self._replay_tensor(
                batch.get("teacher_actions", 0),
                dtype=torch.int64,
            ),
            "teacher_valid": self._replay_tensor(
                batch.get("teacher_valid", 0),
                dtype=torch.bool,
            ),
            "episode_outcome_codes": self._replay_tensor(
                batch.get("episode_outcome_codes", 0),
                dtype=torch.int64,
            ),
            "episode_outcome_valid": self._replay_tensor(
                batch.get("episode_outcome_valid", 0),
                dtype=torch.bool,
            ),
            "next_safe_masks": self._replay_tensor(
                batch.get("next_safe_masks", torch.zeros((1, 3), dtype=torch.bool)),
                dtype=torch.bool,
            ),
            "next_hunger_ratios": self._replay_tensor(
                batch.get("next_hunger_ratios", 0.0),
                dtype=torch.float32,
            ),
            "next_state_meta_valid": self._replay_tensor(
                batch.get("next_state_meta_valid", 0),
                dtype=torch.bool,
            ),
            "food_within_k_labels": self._replay_tensor(
                batch.get("food_within_k_labels", 0),
                dtype=torch.bool,
            ),
            "survival_horizon_labels": self._replay_tensor(
                batch.get("survival_horizon_labels", 0),
                dtype=torch.bool,
            ),
            "aux_target_valid": self._replay_tensor(
                batch.get("aux_target_valid", 0),
                dtype=torch.bool,
            ),
            "weights": self._replay_tensor(batch["weights"], dtype=torch.float32),
            "indices": batch["indices"],
        }

    def _update_buffer_priorities(self, indices: Any, td: torch.Tensor) -> None:
        """Send TD errors back using the buffer's native index/data format."""

        td_abs = td.detach().abs().float()
        if isinstance(indices, torch.Tensor):
            self.buffer.update_priorities(indices, td_abs)
            return
        self.buffer.update_priorities(indices, td_abs.cpu().numpy())

    def _soft_update(self) -> None:
        tau = float(self._current_tau())
        with torch.no_grad():
            for param, target_param in zip(self.online.parameters(), self.target.parameters()):
                target_param.data.mul_(1.0 - tau).add_(tau * param.data)

    def _hard_update_if_due(self) -> None:
        if int(self.global_step) % max(1, int(self.sync_frequency)) == 0:
            self.target.load_state_dict(self.online.state_dict())

    def _apply_optimizer_step(self, loss: torch.Tensor) -> float:
        """Run one optimizer step (AMP-aware) and return current learning rate."""

        self.optimizer.zero_grad(set_to_none=True)
        lr = float(self.lr_schedule(int(self.global_step)))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        clip_params = tuple(getattr(self, "_optim_params", tuple(self.online.parameters())))

        if self.use_amp:
            self.scaler.scale(loss).backward()
            if self.grad_clip is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(clip_params, float(self.grad_clip))
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(clip_params, float(self.grad_clip))
            self.optimizer.step()

        return lr

    def _log_learning_metrics(
        self,
        *,
        loss: torch.Tensor,
        q_predict: torch.Tensor,
        q_target: torch.Tensor,
        td: torch.Tensor,
        lr: float,
        distill_loss: float | None = None,
        teacher_rate: float | None = None,
        active_samples: int | None = None,
        safe_gap_loss: float | None = None,
        safe_gap_active_samples: int | None = None,
        failure_mode_loss: float | None = None,
        failure_mode_valid_rate: float | None = None,
        food_survival_aux_loss: float | None = None,
        food_survival_aux_valid_rate: float | None = None,
        replay_stratified_sample_fraction: float | None = None,
        replay_near_miss_sample_fraction: float | None = None,
    ) -> None:
        """Log update-level scalar metrics with a consistent schema."""

        self._updates += 1
        try:
            self._last_td_loss = float(loss.item())
        except Exception:
            self._last_td_loss = float("nan")

        if self.logger is None:
            return

        try:
            self.logger.add_scalar("loss/td_loss", float(loss.item()), int(self._updates))
            self.logger.add_scalars(
                "q/means",
                {
                    "predict": float(q_predict.detach().mean().item()),
                    "target": float(q_target.detach().mean().item()),
                },
                int(self._updates),
            )
            self.logger.add_scalars(
                "td/abs_stats",
                {
                    "mean": float(td.abs().mean().item()),
                    "std": float(td.abs().std(unbiased=False).item()),
                },
                int(self._updates),
            )
            self.logger.add_scalar("optim/lr", float(lr), int(self._updates))
            self.logger.add_scalar("charts/epsilon", float(self._epsilon()), int(self.global_step))
            if distill_loss is not None:
                self.logger.add_scalar("distill/loss", float(distill_loss), int(self._updates))
            if teacher_rate is not None:
                self.logger.add_scalar("distill/teacher_rate", float(teacher_rate), int(self._updates))
            if active_samples is not None:
                self.logger.add_scalar("distill/active_samples", int(active_samples), int(self._updates))
            if safe_gap_loss is not None:
                self.logger.add_scalar("distill/gap_loss", float(safe_gap_loss), int(self._updates))
            if safe_gap_active_samples is not None:
                self.logger.add_scalar(
                    "distill/gap_active_samples",
                    int(safe_gap_active_samples),
                    int(self._updates),
                )
            if failure_mode_loss is not None:
                self.logger.add_scalar("aux/failure_mode_loss", float(failure_mode_loss), int(self._updates))
            if failure_mode_valid_rate is not None:
                self.logger.add_scalar(
                    "aux/failure_mode_valid_rate",
                    float(failure_mode_valid_rate),
                    int(self._updates),
                )
            if food_survival_aux_loss is not None:
                self.logger.add_scalar(
                    "aux/food_survival_loss",
                    float(food_survival_aux_loss),
                    int(self._updates),
                )
            if food_survival_aux_valid_rate is not None:
                self.logger.add_scalar(
                    "aux/food_survival_valid_rate",
                    float(food_survival_aux_valid_rate),
                    int(self._updates),
                )
            if replay_stratified_sample_fraction is not None:
                self.logger.add_scalar(
                    "replay/stratified_sample_fraction",
                    float(replay_stratified_sample_fraction),
                    int(self._updates),
                )
            if replay_near_miss_sample_fraction is not None:
                self.logger.add_scalar(
                    "replay/near_miss_sample_fraction",
                    float(replay_near_miss_sample_fraction),
                    int(self._updates),
                )
        except Exception:
            pass

    def _safe_greedy_distill_terms(
        self,
        *,
        action_values: torch.Tensor,
        teacher_actions: torch.Tensor,
        teacher_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, float | None, float | None, int | None]:
        """Return scaled distillation loss and logging stats."""

        if not bool(getattr(self.agent_config, "use_safe_greedy_distill", False)):
            return action_values.sum() * 0.0, None, None, None
        if int(self.global_step) < int(getattr(self.agent_config, "safe_greedy_distill_start_step", 5000)):
            return action_values.sum() * 0.0, None, None, None

        weight = float(getattr(self.agent_config, "safe_greedy_distill_loss_weight", 0.05))
        if weight <= 0.0:
            return action_values.sum() * 0.0, None, None, None

        valid = teacher_valid.to(dtype=torch.bool).reshape(-1)
        teacher_rate = float(valid.to(torch.float32).mean().item()) if int(valid.numel()) > 0 else 0.0
        active_samples = int(valid.sum().item())
        if active_samples <= 0:
            return action_values.sum() * 0.0, 0.0, teacher_rate, 0

        logits = action_values[valid]
        targets = teacher_actions.to(dtype=torch.int64).reshape(-1)[valid]
        raw_loss = F.cross_entropy(logits, targets, reduction="mean")
        return raw_loss * weight, float(raw_loss.detach().item()), teacher_rate, active_samples

    def _failure_mode_aux_terms(
        self,
        *,
        logits: torch.Tensor,
        episode_outcome_codes: torch.Tensor,
        episode_outcome_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, float | None, float | None, int | None]:
        """Return scaled episode-outcome auxiliary loss and logging stats."""

        if not bool(getattr(self.agent_config, "use_failure_mode_aux_head", False)):
            return logits.sum() * 0.0, None, None, None
        if int(self.global_step) < int(getattr(self.agent_config, "failure_mode_aux_start_step", 10000)):
            return logits.sum() * 0.0, None, None, None

        weight = float(getattr(self.agent_config, "failure_mode_aux_loss_weight", 0.05))
        if weight <= 0.0:
            return logits.sum() * 0.0, None, None, None

        valid = episode_outcome_valid.to(dtype=torch.bool).reshape(-1)
        valid_rate = float(valid.to(torch.float32).mean().item()) if int(valid.numel()) > 0 else 0.0
        active_samples = int(valid.sum().item())
        if active_samples <= 0:
            return logits.sum() * 0.0, 0.0, valid_rate, 0

        codes = episode_outcome_codes.to(dtype=torch.int64).reshape(-1)[valid]
        # Replay outcome codes are 1=hit_wall, 2=hit_self, 3=starvation; the
        # 3-class head has no slot for e.g. time_limit(4). Drop out-of-range
        # labels defensively so a future code path cannot crash cross_entropy.
        in_range = (codes >= 1) & (codes <= 3)
        if not bool(in_range.any()):
            return logits.sum() * 0.0, 0.0, valid_rate, int(active_samples)
        targets = codes[in_range] - 1
        raw_loss = F.cross_entropy(logits[valid][in_range], targets, reduction="mean")
        return raw_loss * weight, float(raw_loss.detach().item()), valid_rate, int(active_samples)

    def _food_survival_aux_terms(
        self,
        *,
        food_logits: torch.Tensor,
        survival_logits: torch.Tensor,
        food_within_k_labels: torch.Tensor,
        survival_horizon_labels: torch.Tensor,
        aux_target_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, float | None, float | None, int | None]:
        """Return the combined food-horizon and survival-horizon auxiliary loss."""

        zero_loss = food_logits.new_zeros(())
        if not bool(getattr(self.agent_config, "use_food_survival_aux_heads", False)):
            return zero_loss, None, None, None
        if int(self.global_step) < int(getattr(self.agent_config, "food_survival_aux_start_step", 10000)):
            return zero_loss, None, None, None

        weight = float(getattr(self.agent_config, "food_survival_aux_loss_weight", 0.02))
        if weight <= 0.0:
            return zero_loss, None, None, None

        valid = aux_target_valid.to(dtype=torch.bool).reshape(-1)
        n_valid = int(valid.sum().item())
        valid_rate = float(n_valid) / float(valid.numel()) if int(valid.numel()) > 0 else 0.0
        active_samples = n_valid
        if active_samples <= 0:
            return zero_loss, 0.0, valid_rate, 0

        food_targets = food_within_k_labels.to(dtype=torch.float32).reshape(-1)[valid]
        survival_targets = survival_horizon_labels.to(dtype=torch.float32).reshape(-1)[valid]
        food_raw = F.binary_cross_entropy_with_logits(
            food_logits.reshape(-1)[valid],
            food_targets,
            reduction="mean",
        )
        survival_raw = F.binary_cross_entropy_with_logits(
            survival_logits.reshape(-1)[valid],
            survival_targets,
            reduction="mean",
        )
        raw_loss = 0.5 * (food_raw + survival_raw)
        return raw_loss * weight, float(raw_loss.detach().item()), valid_rate, active_samples

    def _safe_gap_penalty_terms(
        self,
        *,
        action_values: torch.Tensor,
        teacher_actions: torch.Tensor,
        teacher_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, float | None, int | None]:
        """Return a hinge penalty when unsafe greedy values exceed safe actions."""

        if not bool(getattr(self.agent_config, "use_safe_gap_penalty", False)):
            return action_values.sum() * 0.0, None, None
        if int(self.global_step) < int(getattr(self.agent_config, "safe_gap_penalty_start_step", 5000)):
            return action_values.sum() * 0.0, None, None

        weight = float(getattr(self.agent_config, "safe_gap_penalty_weight", 0.05))
        if weight <= 0.0:
            return action_values.sum() * 0.0, None, None

        raw_loss, raw_value, active_samples = safe_greedy_gap_penalty(
            action_values,
            teacher_actions,
            teacher_valid,
            margin=float(getattr(self.agent_config, "safe_gap_penalty_margin", 0.25)),
        )
        return raw_loss * weight, raw_value, active_samples

    def _learn_step(self) -> None:
        """Standard PER + Double-DQN update for scalar-Q heads."""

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
        weights = batch["weights"]
        indices = batch["indices"]
        replay_stats = getattr(self.buffer, "last_sample_stats", {})

        def _compute_loss():
            q = self.online(obs)
            if q.dim() == 3:
                q = q.mean(dim=-1)
            q_sa = q.gather(1, actions.view(-1, 1)).squeeze(1)

            with torch.no_grad():
                next_q_online = self.online(next_obs)
                if next_q_online.dim() == 3:
                    next_q_online = next_q_online.mean(dim=-1)
                next_actions = next_q_online.argmax(dim=1, keepdim=True)

                next_q_target = self.target(next_obs)
                if next_q_target.dim() == 3:
                    next_q_target = next_q_target.mean(dim=-1)
                next_q = next_q_target.gather(1, next_actions).squeeze(1)
                target = rewards + (1.0 - dones) * discounts * next_q

            td = target - q_sa
            loss_per = self.criterion(q_sa, target)
            td_loss = (loss_per * weights).mean()
            distill_scaled, distill_raw, teacher_rate, active_samples = self._safe_greedy_distill_terms(
                action_values=q,
                teacher_actions=teacher_actions,
                teacher_valid=teacher_valid,
            )
            gap_scaled, gap_raw, gap_active_samples = self._safe_gap_penalty_terms(
                action_values=q,
                teacher_actions=teacher_actions,
                teacher_valid=teacher_valid,
            )
            total_loss = td_loss + distill_scaled + gap_scaled
            return (
                total_loss,
                td_loss,
                distill_raw,
                teacher_rate,
                active_samples,
                gap_raw,
                gap_active_samples,
                td,
                q_sa,
                target,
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
                    td,
                    q_sa,
                    target,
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
                td,
                q_sa,
                target,
            ) = _compute_loss()

        lr = self._apply_optimizer_step(total_loss)

        self._update_buffer_priorities(indices, td)

        if bool(self.soft):
            self._soft_update()
        else:
            self._hard_update_if_due()

        self._log_learning_metrics(
            loss=td_loss,
            q_predict=q_sa,
            q_target=target,
            td=td,
            lr=lr,
            distill_loss=distill_raw,
            teacher_rate=teacher_rate,
            active_samples=active_samples,
            safe_gap_loss=gap_raw,
            safe_gap_active_samples=gap_active_samples,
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
