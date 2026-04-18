# Deep RL Architectures

Use this file for network and representation choices. Focus on matching the architecture to the observation type, horizon, and training regime.

Execution topology is a separate design axis. If the user is really asking where environments run, how batching works, or how to reduce CPU-GPU transfers, read `environment-execution-and-vectorization.md` before changing the network.

## Backbone Selection

| Architecture | Use when | Representative methods | Main risks | End-to-end note |
| --- | --- | --- | --- | --- |
| MLP | Low-dimensional state vectors | DQN, PPO, SAC, TD3 on classic control or compact state spaces | Underfits structured sensory input | Usually enough when manual state is already trustworthy |
| Nature-style CNN | Pixel inputs with modest complexity | Atari DQN and related value methods | Sample hungry, brittle to visual shift | Canonical baseline for raw-pixel end-to-end RL |
| Stronger visual CNN or IMPALA-style CNN | Harder visual domains or deeper data pipelines | IMPALA-style agents, stronger pixel baselines | More compute and tuning burden | Good when simple CNN bottlenecks representation quality |
| Recurrent encoder (LSTM/GRU) | Partial observability or missing temporal context | Recurrent actor-critic or recurrent value methods | Hidden-state bugs and unstable training | Prefer only when frame stacking is not enough |
| Transformer / sequence model | Long-range temporal credit assignment or offline trajectory modeling | Decision Transformer and transformer policies | Data hungry and harder to stabilize online | Strong for sequence-conditioned end-to-end settings |
| Latent world model | Need compact latent dynamics and imagined rollouts | PlaNet, Dreamer, DreamerV3 | Many moving parts and model bias | Strong option when avoiding hand-crafted features is a hard requirement |

## Head Patterns

| Pattern | Purpose | Typical algorithms |
| --- | --- | --- |
| Dueling head | Split state value and action advantage | Dueling DQN, Rainbow variants |
| Twin critics | Reduce overestimation bias | TD3, SAC |
| Gaussian policy head | Parameterize stochastic continuous actions | PPO, SAC |
| Deterministic actor head | Direct action output for control | DDPG, TD3 |
| Noisy linear layers | Learned exploration noise | NoisyNet variants |

## Architecture Heuristics

- If the observation is already compact and sufficient, start with an MLP before inventing a visual stack.
- If the user wants no task-specific feature engineering, default to a CNN or latent-model pipeline rather than hand-designed state features.
- If training fails on partial observability, try more temporal context before adding a larger visual backbone.
- If the user asks for a transformer, verify that the data regime and horizon justify it. Do not recommend it only because it is fashionable.
- If sample efficiency is the dominant constraint in pixel control, compare a stronger encoder against a world-model approach instead of only widening the policy network.
- If training is slow, do not assume the backbone is the bottleneck until environment execution placement and data-movement costs are checked.

## Verification Questions

Before locking an architecture, check:

1. Does the input modality justify the backbone?
2. Does the task need memory beyond frame stacking?
3. Is the output head matched to the action space and learning objective?
4. Is the proposed complexity justified by observed failure, not just intuition?
