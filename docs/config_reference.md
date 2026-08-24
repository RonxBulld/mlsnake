# Configuration Reference

Complete reference for `configs/snake_env_default.yaml` parameters.

## Project Settings

- `project_name`: Run name prefix for logs and models
- `logger`: Logging backend (`tensorboard` or `none`)
- `device`: Compute device (`cpu` or `cuda:0`)

## Environment

- `env_seed`: Random seed for environment initialization
- `max_episode_steps`: Maximum steps per episode
- `time_limit_is_terminal`: Treat time limit as true terminal (vs truncation)
- `frame_stack`: Number of frames to stack for temporal information
- `render`: Enable rendering (human mode opens pygame window)
- `render_mode`: `human` (pygame) or `rgb_array`
- `fps`: Rendering frame rate (human mode only)
- `max_starvation_steps`: Steps without food before starvation termination

## Reward Shaping

### Basic Rewards
- `step_penalty`: Per-step time cost (negative value)
- `base_food_reward`: Base reward for eating food
- `len_bonus_coef`: Coefficient for sublinear length bonus (sqrt(score))

### Potential-Based Shaping
- `use_potential_shaping`: Enable distance-based potential shaping
- `distance_coef`: Shaping coefficient k (reward per grid cell closer)
- `shape_gamma`: Discount factor for potential function
- `use_hunger_shaping`: Increase shaping pressure only when the snake is close to starvation
- `hunger_shape_start_ratio`: Hunger ratio threshold where shaping amplification begins
- `hunger_shape_max_multiplier`: Maximum multiplier applied to distance shaping near starvation
- `shape_anneal_from_steps`: When to start annealing shaping
- `shape_anneal_duration_steps`: Duration of linear annealing to zero

### Speed Bonus
- `food_speed_bonus_c`: Speed bonus weight
- `food_speed_bonus_T`: Time window for speed bonus calculation
- `speed_anneal_from_steps`: When to start annealing speed bonus
- `speed_anneal_duration_steps`: Duration of speed bonus annealing

## Model Architecture

- `algo`: Algorithm type (`dqn` or `qrdqn`)
- `kernels`: Convolutional kernel sizes
- `strides`: Convolutional strides
- `filters`: Number of filters per conv layer
- `fc_hidden_sizes`: Hidden layer sizes for MLP backbone
- `activation`: Activation function (`relu`, `silu`, etc.)
- `use_coord_channels`: Append normalized XY coordinate channels inside the model encoder

### QR-DQN Specific
- `num_quantiles`: Number of quantiles for distributional RL
- `cvar_alpha`: CVaR risk coefficient (1.0 = risk-neutral, <1.0 = risk-averse)
- `qrdqn_target_agg`: Target aggregation strategy (`mean` or `cvar`)
- `lower_tail_quantile_fraction`: Fraction of the lowest quantiles to reweight in the QR loss
- `lower_tail_quantile_weight`: Extra loss weight applied to the selected lower-tail quantiles

### NoisyNet
- `use_noisy`: Enable NoisyNet for exploration
- `noisy_std_init`: Initial noise standard deviation

## Training

- `seed`: Global random seed
- `buffer_size`: Replay buffer capacity
- `batch_size`: Training batch size
- `learning_rate`: Base learning rate
- `lr_warmup_steps`: Linear warmup steps
- `lr_decay_from_steps`: When to start LR decay
- `lr_decay_steps`: Duration of LR decay
- `lr_final_factor`: Final LR as fraction of base LR
- `gamma`: Discount factor
- `running_steps`: Total training steps
- `start_training`: Steps before first training update
- `training_frequency`: Steps between training updates

### Exploration
- `start_greedy`: Initial epsilon for epsilon-greedy
- `end_greedy`: Final epsilon
- `decay_step_greedy`: Steps for epsilon decay
- `use_actions_mask`: Training-time hard safety mask that blocks immediately fatal greedy/random actions
- `mask_apply_prob_start`: Starting probability of applying the action mask when masking is enabled
- `mask_apply_prob_end`: Ending probability of applying the action mask when masking is enabled
- `mask_schedule_start_step`: Global step where mask-probability annealing begins
- `mask_schedule_end_step`: Global step where mask-probability annealing ends
- `use_hunger_priority_bias`: Enable hunger-conditioned replay-priority scaling
- `hunger_priority_start_ratio`: Hunger ratio threshold before replay priority starts increasing
- `hunger_priority_max_scale`: Maximum non-starvation replay-priority multiplier
- `starvation_priority_scale`: Extra replay-priority multiplier for starvation terminal samples
- `use_safe_greedy_distill`: Enable auxiliary distillation from the safe-greedy teacher policy
- `safe_greedy_distill_loss_weight`: Auxiliary distillation loss weight
- `safe_greedy_distill_start_step`: Global step where distillation starts contributing to training
- `use_near_miss_replay`: Reserve part of each GPU replay batch for high-hunger teacher-valid near-miss states
- `near_miss_replay_fraction`: Fraction of each replay batch reserved for near-miss samples
- `near_miss_gap_threshold`: Maximum safe-vs-unsafe Q-gap for a state to count as near-miss
- `near_miss_hunger_threshold`: Minimum hunger ratio before near-miss replay becomes active
- `use_food_survival_aux_heads`: Train latent auxiliary heads for food-within-K and survive-H predictions
- `food_survival_aux_loss_weight`: Combined loss weight for the food/survival auxiliary heads
- `food_survival_aux_start_step`: Global step where the food/survival auxiliary loss starts contributing
- `food_within_k_steps`: Horizon K for the food-within-K auxiliary target
- `survival_horizon_steps`: Horizon H for the survive-H auxiliary target
- `use_safety_aware_epsilon`: Enable EMA-based safety-aware epsilon boosting without masking
- `safety_epsilon_trigger_rate`: EMA threshold for `greedy_unsafe_rate` before extra epsilon starts
- `safety_epsilon_boost`: Maximum extra epsilon span applied above the trigger threshold
- `safety_epsilon_max`: Upper cap for the safety-aware epsilon schedule
- `safety_epsilon_ema_alpha`: EMA smoothing factor for `greedy_unsafe_rate`

`use_actions_mask` and `use_safety_aware_epsilon` are intentionally mutually exclusive:
the first edits the action set directly, while the second keeps the original action set
and only adjusts exploration pressure.

When `use_actions_mask` is enabled, the default `mask_apply_prob_start=end=1.0`
keeps today's always-on hard-mask behavior. Lowering `mask_apply_prob_end`
creates a training-only mask curriculum.

When `use_hunger_priority_bias` is enabled, replay insertion and later TD-error
priority updates both preserve the hunger-derived multiplier instead of treating
it as a one-time insert-only bonus.

### Optimization
- `use_grad_clip`: Enable gradient clipping
- `grad_clip_norm`: Gradient norm threshold
- `use_amp`: Enable automatic mixed precision (CUDA only)

## Prioritized Experience Replay

- `PER_alpha`: Priority exponent (0=uniform, 1=full prioritization)
- `PER_beta0`: Initial importance sampling weight
- `PER_beta_steps`: Replay sample/learn calls to anneal beta to 1.0
- `recency_bias`: Bias toward recent samples [0, 1]
- `recency_power`: Power for recency weighting

## Target Network

- `target_update_type`: `soft` (exponential moving average) or `hard` (periodic copy)
- `target_tau`: Soft update coefficient (soft mode only)
- `target_tau_warmup_value`: Initial tau during warmup
- `target_tau_warmup_steps`: Warmup duration
- `sync_frequency`: Hard update frequency (hard mode only)

## Tail-Risk Shaping

Agent-side penalties for poor episodes (applied late in training):

- `short_ep_min_len`: Minimum length threshold
- `short_ep_penalty`: Penalty for short episodes with no food
- `short_ep_from_steps`: When to enable short episode penalty
- `starvation_extra_penalty`: Extra penalty for starvation deaths
- `starvation_extra_from_steps`: When to enable starvation penalty

## Vectorized Environments

- `num_envs`: Number of parallel environments
- `vector_backend`: `gpu` for the supported training path (`cpu` / `auto` remain evaluation-only concepts)
- `vector_shared_memory`: Use shared memory for observations

## Logging and Visualization

- `log_dir`: TensorBoard log directory
- `model_dir`: Model checkpoint directory
- `episode_log_interval`: Console logging window size
- `auto_plot_food_curve`: Auto-generate food curve plots
- `food_curve_path`: Path for food curve PNG
- `food_curve_update_every_episodes`: Plot update frequency

### Training Visualizer
- `enable_training_visualizer`: Generate periodic preview GIFs
- `visualizer_interval_episodes`: Episodes between previews
- `visualizer_max_steps`: Maximum steps per preview
- `visualizer_fps`: Preview frame rate
- `visualizer_output_dir`: GIF output directory
- `visualizer_keep_last`: Number of recent GIFs to keep
- `visualizer_save_gif`: Save GIF files
- `visualizer_log_to_tensorboard`: Log videos to TensorBoard

### Terminal UI
- `tui_enable`: Enable terminal-based live viewer
- `tui_update_interval_steps`: TUI refresh interval

## Evaluation Diagnostics

- `--safe-greedy`: Evaluation-only diagnostic that falls back to the best safe action when the greedy action would cause an immediate wall/self death.

## Memory Estimation

Approximate memory usage for replay buffer:

```
memory_mb ≈ (capacity * obs_size * 2 + capacity * 20) / (1024^2)
```

For default config (200k capacity, 16x10x10 obs):
- Observations: ~610 MB
- Metadata: ~4 MB
- SumTree: ~1.5 MB
- Total: ~615 MB

## Validation

`train` / `eval` / `analyze` entrypoints call `mlsnake.config.validator.ensure_valid_config()` automatically. You can still import `validate_config()` for manual checks in scripts or tests.

After validation, the application entrypoints convert the flat YAML mapping into `mlsnake.config.SnakeConfig`. New orchestration code should prefer typed sections such as `config.runtime`, `config.env`, and `config.agent`.
Lower layers stay decoupled from the config package itself: `env/` does not import `mlsnake.config`, and instead receives `SnakeEnvSettings` / `RewardSettings` derived at the application boundary.
