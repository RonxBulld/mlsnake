# Algorithms: Classic And Modern

Use this file for training-family selection and algorithm comparison. For raw-pixel or minimal-feature-engineering requests, pair it with `end-to-end-raw-observation.md`.

## Selection Shortcuts

| Situation | Start here | Why |
| --- | --- | --- |
| Discrete actions, online RL, image or stacked-frame input | DQN family | Strong value-based baseline for discrete control |
| Discrete or continuous actions, stable on-policy updates needed | PPO | Practical, robust default with many references |
| Continuous control, off-policy, deterministic actor | TD3 | Better behaved than plain DDPG on many control tasks |
| Continuous control, off-policy, strong exploration | SAC | Maximum-entropy objective and strong sample efficiency |
| Sparse goal-conditioned rewards | HER + off-policy base | Relabeling can rescue sparse-reward learning |
| Large-scale distributed actor-learner setup | IMPALA or Ape-X style systems | Better throughput and learner/actor decoupling |
| Offline trajectories or sequence-style policy learning | Decision Transformer | Sequence modeling view of control |
| Model-based latent imagination with pixels | Dreamer family | Learn latent dynamics and plan through imagined rollouts |

## Core Algorithms

| Algorithm | Core idea | Good fit | Risks | Source |
| --- | --- | --- | --- | --- |
| DQN | Learn action values with replay and target networks | Discrete control, Atari-like settings | Overestimation, replay bugs, poor exploration | https://arxiv.org/abs/1312.5602 |
| A3C | Async actor-critic with parallel workers | Lightweight online baselines, CPU-parallel training | Less sample efficient than strong off-policy methods | https://arxiv.org/abs/1602.01783 |
| TRPO | Trust-region constrained policy updates | When stable monotonic-ish updates matter more than simplicity | Complex optimization and harder implementation | https://arxiv.org/abs/1502.05477 |
| PPO | Clipped surrogate objective simplifies trust-region ideas | Strong default for many online tasks | Sample hungry, sensitive to rollout/eval details | https://arxiv.org/abs/1707.06347 |
| DDPG | Deterministic actor-critic with replay | Continuous control baseline | Brittle, overestimation, exploration fragility | https://arxiv.org/abs/1509.02971 |
| TD3 | Twin critics, delayed actor update, target smoothing | Continuous control when DDPG is unstable | Still sensitive to reward scale and exploration noise | https://arxiv.org/abs/1802.09477 |
| SAC | Off-policy maximum-entropy actor-critic | Continuous control with strong exploration and sample efficiency | Entropy temperature and reward scale still matter | https://arxiv.org/abs/1801.01290 |

## Important Extensions

| Method | What it adds | Use when | Source |
| --- | --- | --- | --- |
| Prioritized Experience Replay | Sample replay by TD error with importance weights | DQN-family learning is data-inefficient or replay is dominated by low-value transitions | https://arxiv.org/abs/1511.05952 |
| Dueling Network | Separate value and advantage streams | Many actions share similar value and action discrimination is subtle | https://arxiv.org/abs/1511.06581 |
| NoisyNet | Learn exploration noise inside the network | Epsilon-greedy is too crude or hard to tune | https://arxiv.org/abs/1706.10295 |
| Rainbow | Combines several DQN improvements | Need a stronger discrete-control baseline before changing families | https://arxiv.org/abs/1710.02298 |
| HER | Goal relabeling for sparse rewards | Goal-conditioned sparse-reward tasks | https://arxiv.org/abs/1707.01495 |
| IMPALA | Actor-learner decoupling with V-trace correction | Large distributed training and throughput matter | https://arxiv.org/abs/1802.01561 |
| Ape-X | Distributed prioritized replay for value learning | Need large-scale data collection with replay | https://arxiv.org/abs/1803.00933 |

## Modern Directions Worth Knowing

| Method | Why it matters | Use when | Source |
| --- | --- | --- | --- |
| Decision Transformer | Recasts control as conditional sequence modeling | Offline RL or trajectory-conditioning questions | https://arxiv.org/abs/2106.01345 |
| DreamerV3 | World-model agent across diverse domains | Pixel control and sample efficiency matter enough to justify model complexity | https://arxiv.org/abs/2301.04104 |
| DrQ-v2 | Strong pixel-control baseline with simple augmentation | Need end-to-end visual RL without full world-model complexity | https://arxiv.org/abs/2107.09645 |

## Practical Guidance

- Start with the simplest algorithm family that matches the action space and sample budget.
- Use extensions before switching families if the current family is almost right but underpowered.
- If the user explicitly wants little or no feature engineering, compare DQN-style pixel baselines, DrQ-v2, and Dreamer-style approaches before proposing handcrafted state extraction.
- If the environment is already low-dimensional and stable, do not force a heavier modern method just because it is newer.
