"""Focused tests for the GPU-style vector runner.

These tests run the runner on CPU because the control flow is the same there:
- tensor env stepping remains batched
- replay insertion happens via batched tensor writes
- episode-end reward finalization stays shared with the tensor env helpers
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from mlsnake.env.settings import RewardSettings
from mlsnake.env.tensor_reward_support import finalize_batched_rewards
from mlsnake.state_conditioning import resolve_effective_cvar_alpha
from mlsnake.training.runners.gpu_vector import train_gpu_vector_env


class _DummyBuffer:
    """Collect transitions so the test can assert replay insertion happened."""

    def __init__(self) -> None:
        self.batches = []
        self.outcome_labels = []
        self.food_survival_labels = []

    def add_batch(
        self,
        obs,
        actions,
        rewards,
        next_obs,
        dones,
        discounts,
        priority_scales=None,
        teacher_actions=None,
        teacher_valid=None,
        near_miss=None,
        episode_outcome_codes=None,
        episode_outcome_valid=None,
        next_safe_masks=None,
        next_hunger_ratios=None,
        next_state_meta_valid=None,
    ):
        batch_index = len(self.batches)
        self.batches.append(
            {
                "obs": obs.clone(),
                "actions": actions.clone(),
                "rewards": rewards.clone(),
                "obs_next": next_obs.clone(),
                "terminals": dones.clone(),
                "discounts": discounts.clone(),
                "priority_scales": None if priority_scales is None else priority_scales.clone(),
                "teacher_actions": None if teacher_actions is None else teacher_actions.clone(),
                "teacher_valid": None if teacher_valid is None else teacher_valid.clone(),
                "near_miss": None if near_miss is None else near_miss.clone(),
                "episode_outcome_codes": (
                    None if episode_outcome_codes is None else episode_outcome_codes.clone()
                ),
                "episode_outcome_valid": (
                    None if episode_outcome_valid is None else episode_outcome_valid.clone()
                ),
                "next_safe_masks": (
                    None if next_safe_masks is None else next_safe_masks.clone()
                ),
                "next_hunger_ratios": (
                    None if next_hunger_ratios is None else next_hunger_ratios.clone()
                ),
                "next_state_meta_valid": (
                    None if next_state_meta_valid is None else next_state_meta_valid.clone()
                ),
            }
        )
        batch_size = int(obs.shape[0])
        start = batch_index * batch_size
        return torch.arange(start, start + batch_size, dtype=torch.int64, device=obs.device)

    def set_episode_outcomes(self, indices, *, outcome_code: int, outcome_valid: bool = True) -> None:
        self.outcome_labels.append(
            {
                "indices": list(indices),
                "outcome_code": int(outcome_code),
                "outcome_valid": bool(outcome_valid),
            }
        )

    def set_food_survival_aux_targets(
        self,
        indices,
        *,
        food_within_k,
        survive_horizon,
        target_valid: bool = True,
    ) -> None:
        self.food_survival_labels.append(
            {
                "indices": list(indices),
                "food_within_k": list(food_within_k),
                "survive_horizon": list(survive_horizon),
                "target_valid": bool(target_valid),
            }
        )


class _DummyLogger:
    """Capture scalar writes from episode-end logging."""

    def __init__(self) -> None:
        self.calls = []

    def add_scalar(self, tag, value, step) -> None:
        self.calls.append((tag, float(value), int(step)))


class _DummyAgent:
    """Small stub with the attributes used by the GPU runner."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.n_actions = 3
        self.n_step = 1
        self.gamma = 0.99
        self.buffer = _DummyBuffer()
        self.logger = _DummyLogger()
        self.global_step = 0
        self.episode = 0
        self.start_training = 10_000
        self.training_frequency = 4
        self._updates = 0
        self.agent_config = SimpleNamespace(
            use_actions_mask=False,
            mask_apply_prob_start=1.0,
            mask_apply_prob_end=1.0,
            mask_schedule_start_step=0,
            mask_schedule_end_step=0,
            use_hunger_priority_bias=False,
            hunger_priority_start_ratio=0.55,
            hunger_priority_max_scale=1.25,
            starvation_priority_scale=1.10,
            use_episode_outcome_stratified_replay=False,
            episode_outcome_replay_fraction=0.30,
            episode_outcome_hit_wall_share=0.35,
            episode_outcome_hit_self_share=0.35,
            episode_outcome_starvation_share=0.30,
            episode_outcome_min_bucket_size=256,
            use_safe_greedy_distill=False,
            safe_greedy_distill_loss_weight=0.05,
            safe_greedy_distill_start_step=0,
            use_near_miss_replay=False,
            near_miss_replay_fraction=0.20,
            near_miss_gap_threshold=0.15,
            near_miss_hunger_threshold=0.65,
            use_failure_mode_aux_head=False,
            failure_mode_aux_loss_weight=0.05,
            failure_mode_aux_start_step=10000,
            use_food_survival_aux_heads=False,
            food_survival_aux_loss_weight=0.02,
            food_survival_aux_start_step=10000,
            food_within_k_steps=2,
            survival_horizon_steps=2,
            use_safety_aware_epsilon=False,
            use_state_conditional_cvar=False,
            state_cvar_alpha_open=0.85,
            state_cvar_alpha_closed=0.45,
            state_cvar_safe_action_threshold=1,
            state_cvar_hunger_trigger=0.75,
            state_cvar_use_for_targets=True,
            use_adaptive_n_step=False,
            adaptive_n_step_open=3,
            adaptive_n_step_risk=1,
            adaptive_n_step_safe_action_threshold=1,
            adaptive_n_step_hunger_trigger=0.70,
            mask_hunger_bias=False,
            mask_hunger_ratio=0.70,
            mask_food_distance_bonus=0.15,
            safety_epsilon_trigger_rate=0.08,
            safety_epsilon_boost=0.10,
            safety_epsilon_max=0.14,
            safety_epsilon_ema_alpha=0.15,
        )
        self.config = SimpleNamespace(
            env=SimpleNamespace(
                width=6,
                height=6,
                env_seed=1,
                max_episode_steps=5,
                max_starvation_steps=20,
                frame_stack=1,
                time_limit_is_terminal=True,
            ),
            reward=RewardSettings(
                short_ep_min_len=3,
                short_ep_penalty=-0.25,
                short_ep_from_steps=0,
                starvation_extra_penalty=-0.5,
                starvation_extra_from_steps=0,
            ),
        )

    def _epsilon(self) -> float:
        return 0.0

    def _q_values_batch(
        self,
        obs_batch: torch.Tensor,
        *,
        safe_mask=None,
        hunger_ratio=None,
    ) -> torch.Tensor:
        del safe_mask, hunger_ratio
        q = torch.zeros((int(obs_batch.shape[0]), self.n_actions), dtype=torch.float32, device=obs_batch.device)
        q[:, 1] = 1.0
        return q

    def _effective_cvar_alpha(
        self,
        *,
        safe_mask=None,
        hunger_ratio=None,
        batch_size=None,
        default_alpha=None,
        state_meta_valid=None,
    ) -> torch.Tensor:
        return resolve_effective_cvar_alpha(
            default_alpha=1.0 if default_alpha is None else float(default_alpha),
            use_state_conditional_cvar=bool(self.agent_config.use_state_conditional_cvar),
            safe_mask=safe_mask,
            hunger_ratio=hunger_ratio,
            alpha_open=float(self.agent_config.state_cvar_alpha_open),
            alpha_closed=float(self.agent_config.state_cvar_alpha_closed),
            safe_action_threshold=int(self.agent_config.state_cvar_safe_action_threshold),
            hunger_trigger=float(self.agent_config.state_cvar_hunger_trigger),
            batch_size=batch_size,
            state_meta_valid=state_meta_valid,
            device=self.device,
        )

    def _learn_step(self) -> None:
        self._updates += 1


def test_finalize_batched_rewards_matches_reward_rules() -> None:
    """Short-episode and starvation penalties should apply by mask."""

    rewards = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
    episode_ends = torch.tensor([True, True, False])
    starvation = torch.tensor([False, True, False])
    ep_lengths = torch.tensor([2, 4, 10], dtype=torch.int64)
    ep_foods = torch.tensor([0, 0, 1], dtype=torch.int32)

    finalized = finalize_batched_rewards(
        reward_settings=RewardSettings(
            short_ep_min_len=3,
            short_ep_penalty=-0.25,
            short_ep_from_steps=0,
            starvation_extra_penalty=-0.5,
            starvation_extra_from_steps=0,
        ),
        rewards=rewards,
        episode_ends=episode_ends,
        starvation=starvation,
        ep_lengths=ep_lengths,
        ep_foods=ep_foods,
        global_step=100,
    )

    assert finalized["final_total"].tolist() == [0.75, 0.5, 1.0]
    assert finalized["episode_short_penalty"].tolist() == [-0.25, 0.0, 0.0]
    assert finalized["episode_starvation_penalty"].tolist() == [0.0, -0.5, 0.0]


def test_train_gpu_vector_env_runs_small_cpu_smoke() -> None:
    """The GPU runner should execute end-to-end on CPU-backed tensors too."""

    agent = _DummyAgent()

    train_gpu_vector_env(
        agent,
        env=None,
        total_env_steps=12,
        num_envs=4,
        progress_callback=None,
        progress_interval=100,
    )

    assert agent.global_step == 12
    assert agent.episode > 0
    assert sum(int(batch["obs"].shape[0]) for batch in agent.buffer.batches) > 0

    logged_tags = {tag for tag, _value, _step in agent.logger.calls}
    assert {"episode/foods", "episode/length", "episode/return"} <= logged_tags


def test_train_gpu_vector_env_logs_effective_epsilon_when_enabled() -> None:
    agent = _DummyAgent()
    agent.agent_config.use_safety_aware_epsilon = True

    train_gpu_vector_env(
        agent,
        env=None,
        total_env_steps=12,
        num_envs=4,
        progress_callback=None,
        progress_interval=100,
    )

    logged_tags = {tag for tag, _value, _step in agent.logger.calls}
    assert "safety/greedy_unsafe_rate" in logged_tags
    assert "safety/no_safe_action_rate" in logged_tags
    assert "safety/effective_epsilon" in logged_tags
    assert "safety/epsilon_boost" in logged_tags


def test_train_gpu_vector_env_logs_mask_apply_rate_when_curriculum_enabled() -> None:
    agent = _DummyAgent()
    agent.agent_config.use_actions_mask = True
    agent.agent_config.mask_apply_prob_start = 1.0
    agent.agent_config.mask_apply_prob_end = 1.0

    train_gpu_vector_env(
        agent,
        env=None,
        total_env_steps=12,
        num_envs=4,
        progress_callback=None,
        progress_interval=100,
    )

    logged_tags = {tag for tag, _value, _step in agent.logger.calls}
    assert "safety/mask_apply_rate" in logged_tags


def test_train_gpu_vector_env_zero_mask_curriculum_logs_zero_apply_rate() -> None:
    agent = _DummyAgent()
    agent.agent_config.use_actions_mask = True
    agent.agent_config.mask_apply_prob_start = 0.0
    agent.agent_config.mask_apply_prob_end = 0.0

    train_gpu_vector_env(
        agent,
        env=None,
        total_env_steps=12,
        num_envs=4,
        progress_callback=None,
        progress_interval=100,
    )

    mask_apply_values = [value for tag, value, _step in agent.logger.calls if tag == "safety/mask_apply_rate"]
    assert mask_apply_values
    assert all(value == 0.0 for value in mask_apply_values)


def test_train_gpu_vector_env_logs_hunger_priority_metrics_when_enabled() -> None:
    agent = _DummyAgent()
    agent.agent_config.use_hunger_priority_bias = True

    train_gpu_vector_env(
        agent,
        env=None,
        total_env_steps=12,
        num_envs=4,
        progress_callback=None,
        progress_interval=100,
    )

    logged_tags = {tag for tag, _value, _step in agent.logger.calls}
    assert "replay/hunger_priority_scale_mean" in logged_tags
    assert "replay/hunger_priority_active_rate" in logged_tags
    assert "replay/starvation_priority_rate" in logged_tags


def test_train_gpu_vector_env_stamps_and_logs_episode_outcomes_when_enabled() -> None:
    agent = _DummyAgent()
    agent.agent_config.use_episode_outcome_stratified_replay = True
    agent.agent_config.episode_outcome_min_bucket_size = 1

    train_gpu_vector_env(
        agent,
        env=None,
        total_env_steps=12,
        num_envs=4,
        progress_callback=None,
        progress_interval=100,
    )

    assert agent.buffer.outcome_labels
    logged_tags = {tag for tag, _value, _step in agent.logger.calls}
    assert "replay/episode_outcome_labeled_rate" in logged_tags
    assert "replay/episode_outcome_hit_wall_rate" in logged_tags


def test_train_gpu_vector_env_stores_teacher_metadata_when_distill_enabled() -> None:
    agent = _DummyAgent()
    agent.agent_config.use_safe_greedy_distill = True

    train_gpu_vector_env(
        agent,
        env=None,
        total_env_steps=12,
        num_envs=4,
        progress_callback=None,
        progress_interval=100,
    )

    assert agent.buffer.batches
    stored = agent.buffer.batches[0]
    assert stored["teacher_actions"] is not None
    assert stored["teacher_valid"] is not None


def test_train_gpu_vector_env_stores_near_miss_metadata_when_enabled() -> None:
    agent = _DummyAgent()
    agent.agent_config.use_near_miss_replay = True

    train_gpu_vector_env(
        agent,
        env=None,
        total_env_steps=12,
        num_envs=4,
        progress_callback=None,
        progress_interval=100,
    )

    assert agent.buffer.batches
    stored = agent.buffer.batches[0]
    assert stored["near_miss"] is not None
    logged_tags = {tag for tag, _value, _step in agent.logger.calls}
    assert "replay/near_miss_insert_rate" in logged_tags


def test_train_gpu_vector_env_stamps_food_survival_aux_targets_when_enabled() -> None:
    agent = _DummyAgent()
    agent.agent_config.use_food_survival_aux_heads = True
    agent.agent_config.food_survival_aux_start_step = 0

    train_gpu_vector_env(
        agent,
        env=None,
        total_env_steps=12,
        num_envs=4,
        progress_callback=None,
        progress_interval=100,
    )

    assert agent.buffer.food_survival_labels


def test_train_gpu_vector_env_logs_state_cvar_metrics_when_enabled() -> None:
    agent = _DummyAgent()
    agent.agent_config.use_state_conditional_cvar = True

    train_gpu_vector_env(
        agent,
        env=None,
        total_env_steps=12,
        num_envs=4,
        progress_callback=None,
        progress_interval=100,
    )

    logged_tags = {tag for tag, _value, _step in agent.logger.calls}
    assert "policy/state_cvar_alpha_mean" in logged_tags
    assert "policy/state_cvar_closed_rate" in logged_tags
    assert "policy/state_cvar_low_safe_rate" in logged_tags
    assert "policy/state_cvar_hunger_trigger_rate" in logged_tags


def test_train_gpu_vector_env_logs_adaptive_n_step_metrics_when_enabled() -> None:
    agent = _DummyAgent()
    agent.agent_config.use_adaptive_n_step = True
    agent.agent_config.adaptive_n_step_open = 3
    agent.agent_config.adaptive_n_step_risk = 1

    train_gpu_vector_env(
        agent,
        env=None,
        total_env_steps=12,
        num_envs=4,
        progress_callback=None,
        progress_interval=100,
    )

    logged_tags = {tag for tag, _value, _step in agent.logger.calls}
    assert "replay/effective_n_mean" in logged_tags
    assert "replay/effective_n_risk_rate" in logged_tags
