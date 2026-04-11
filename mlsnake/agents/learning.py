"""Learning-step mixin for DQN-family Snake agents."""

from __future__ import annotations

from typing import Any

import torch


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

        if self.use_amp:
            self.scaler.scale(loss).backward()
            if self.grad_clip is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.online.parameters(), float(self.grad_clip))
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.online.parameters(), float(self.grad_clip))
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
        except Exception:
            pass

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
        weights = batch["weights"]
        indices = batch["indices"]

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
            loss = (loss_per * weights).mean()
            return loss, td, q_sa, target

        if self.use_amp:
            with self._autocast_cm():
                loss, td, q_sa, target = _compute_loss()
        else:
            loss, td, q_sa, target = _compute_loss()

        lr = self._apply_optimizer_step(loss)

        self._update_buffer_priorities(indices, td)

        if bool(self.soft):
            self._soft_update()
        else:
            self._hard_update_if_due()

        self._log_learning_metrics(
            loss=loss,
            q_predict=q_sa,
            q_target=target,
            td=td,
            lr=lr,
        )
