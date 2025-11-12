"""Custom agents and learners that combine PER, Double DQN targets, and dueling Q-heads.

This module keeps all project-specific glue code in-repo so we do not have to fork Xuance.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import nn

from argparse import Namespace

from xuance.common import BaseCallback
from xuance.environment import DummyVecEnv, SubprocVecEnv
from xuance.torch import Module
from xuance.torch.agents.qlearning_family.perdqn_agent import PerDQN_Agent
from xuance.torch.learners import Learner
from xuance.torch.policies import REGISTRY_Policy
from xuance.torch.utils import ActivationFunctions, NormalizeFunctions


class SnakePerDuelingDDQNAgent(PerDQN_Agent):
    """PER-enabled agent with double Q targets and dueling heads."""

    def __init__(
        self,
        config: Namespace,
        envs: DummyVecEnv | SubprocVecEnv,
        callback: Optional[BaseCallback] = None,
    ) -> None:
        # Store custom target-update settings before parent __init__ consumes config.
        self.target_update_type = getattr(config, "target_update_type", "hard")
        self.target_tau = float(getattr(config, "target_tau", 0.005))
        super().__init__(config, envs, callback)

    def _build_policy(self) -> Module:
        # Allow the standard Basic_Q_network fallback plus our dueling option.
        if getattr(self.config, "policy", "Basic_Q_network") == "Duel_Q_network":
            normalize_fn = (
                NormalizeFunctions[self.config.normalize]
                if hasattr(self.config, "normalize")
                else None
            )
            initializer = torch.nn.init.orthogonal_
            activation = ActivationFunctions[self.config.activation]
            representation = self._build_representation(
                self.config.representation, self.observation_space, self.config
            )
            return REGISTRY_Policy["Duel_Q_network"](
                action_space=self.action_space,
                representation=representation,
                hidden_size=self.config.q_hidden_size,
                normalize=normalize_fn,
                initialize=initializer,
                activation=activation,
                device=self.device,
                use_distributed_training=self.distributed_training,
            )
        # Fall back to the base implementation (Basic_Q_network) otherwise.
        return super()._build_policy()

    def _build_learner(self, *args):
        # Ignore config.learner in favor of the project-specific learner defined below.
        return SnakePerDDQLearner(self.config, self.policy, self.callback)


class SnakePerDDQLearner(Learner):
    """Learner that mixes PER sampling with Double-DQN style targets."""

    def __init__(
        self,
        config: Namespace,
        policy: nn.Module,
        callback: Optional[BaseCallback],
    ) -> None:
        super().__init__(config, policy, callback)
        # Runtime compatibility checks to guard against Xuance API drift
        missing = []
        for attr in ["representation", "target_representation", "eval_Qhead", "target_Qhead"]:
            if not hasattr(self.policy, attr):
                missing.append(attr)
        if not hasattr(self.policy, "target"):
            missing.append("target")
        if missing:
            raise AttributeError(
                "SnakePerDDQLearner requires policy with attributes: representation, "
                "target_representation, eval_Qhead, target_Qhead and a callable 'target'. "
                f"Missing: {missing}. Please pin a compatible Xuance version."
            )
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), self.config.learning_rate, eps=1e-5
        )
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=1.0,
            end_factor=self.end_factor_lr_decay,
            total_iters=self.total_iters,
        )
        self.gamma = config.gamma
        self.sync_frequency = config.sync_frequency
        self.mse_loss = nn.MSELoss(reduction="none")
        self.n_actions = self.policy.action_dim
        self.soft_updates = getattr(config, "target_update_type", "hard") == "soft"
        self.tau = float(getattr(config, "target_tau", 0.005))

    def _soft_update(self) -> None:
        tau = self.tau
        for params, target in [
            (self.policy.representation, self.policy.target_representation),
            (self.policy.eval_Qhead, self.policy.target_Qhead),
        ]:
            for src, tgt in zip(params.parameters(), target.parameters()):
                tgt.data.mul_(1 - tau)
                tgt.data.add_(tau * src.data)

    def update(self, **samples):
        self.iterations += 1

        obs_batch = torch.as_tensor(samples["obs"], device=self.device)
        act_batch = torch.as_tensor(samples["actions"], dtype=torch.int64, device=self.device)
        next_batch = torch.as_tensor(samples["obs_next"], device=self.device)
        rew_batch = torch.as_tensor(samples["rewards"], device=self.device)
        ter_batch = torch.as_tensor(samples["terminals"], dtype=torch.float, device=self.device)
        info = self.callback.on_update_start(
            self.iterations,
            policy=self.policy,
            obs=obs_batch,
            act=act_batch,
            next_obs=next_batch,
            rew=rew_batch,
            termination=ter_batch,
        )

        _, _, eval_q = self.policy(obs_batch)
        _, greedy_actions, _ = self.policy(next_batch)
        # Use target network for the action-value estimate.
        _, _, target_q_values = self.policy.target(next_batch)

        predict_q = eval_q.gather(-1, act_batch.unsqueeze(-1)).squeeze(-1)
        target_q = target_q_values.gather(-1, greedy_actions.unsqueeze(-1)).squeeze(-1)
        target_q = rew_batch + self.gamma * (1 - ter_batch) * target_q

        td_error = target_q.detach() - predict_q
        weights = samples.get("weights")
        if weights is not None:
            weight_tensor = torch.as_tensor(weights, dtype=torch.float32, device=self.device).reshape(-1)
        else:
            weight_tensor = torch.ones_like(predict_q)
        loss = (self.mse_loss(predict_q, target_q.detach()) * weight_tensor).mean()

        self.optimizer.zero_grad()
        loss.backward()
        if self.use_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip_norm)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        if self.soft_updates:
            self._soft_update()
        elif self.iterations % self.sync_frequency == 0:
            self.policy.copy_target()

        lr = self.optimizer.state_dict()["param_groups"][0]["lr"]
        scalars = {
            "Qloss": loss.item(),
            "learning_rate": lr,
            "predictQ": predict_q.mean().item(),
        }
        info.update(
            self.callback.on_update_end(
                self.iterations,
                policy=self.policy,
                info=scalars,
                evalQ=eval_q,
                targetA=greedy_actions,
                targetQ=target_q,
                predictQ=predict_q,
                loss=loss,
            )
        )
        info.update(scalars)

        return np.abs(td_error.detach().cpu().numpy()), info


__all__ = ["SnakePerDuelingDDQNAgent"]
