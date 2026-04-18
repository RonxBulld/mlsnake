# End-To-End Training From Raw Observations

Use this file when the user wants visual RL, raw observations, or minimal manual feature engineering.

## What "No Feature Engineering" Usually Means

- Learn directly from raw observations such as pixels, stacked frames, proprioception streams, or other minimally processed sensor inputs.
- Standard preprocessing is still usually allowed:
  - dtype normalization
  - resize or crop
  - frame stacking
  - action repeat
  - data augmentation
- It does **not** mean "never transform the input at all." It usually means "avoid hand-designed task-specific state features."

## When End-To-End Is A Good Fit

- Raw observations clearly contain the information needed for control.
- Handcrafted features would likely discard useful spatial or temporal structure.
- The user values portability across tasks more than maximum simplicity.
- The team can afford higher sample cost or more complex training infrastructure.

## When To Push Back

- The environment is already low-dimensional and interpretable.
- The real problem is reward design, action semantics, or evaluation leakage rather than representation learning.
- The sample budget is too small for a heavy visual method and a simple state baseline has not been tested.

## Main End-To-End Paths

| Path | Core idea | Good fit | Risks | Source |
| --- | --- | --- | --- | --- |
| Atari-style DQN from pixels | CNN encoder + value learning from raw frames | Discrete visual control | Sample hungry and exploration sensitive | https://arxiv.org/abs/1312.5602 |
| CURL | Learn useful visual representations with contrastive objectives | Pixel control when encoder quality is the bottleneck | Extra representation loss and tuning complexity | https://arxiv.org/abs/2004.04136 |
| DrQ | Q-learning with augmentation for pixel robustness | End-to-end visual RL with limited handcrafting | Augmentation choice matters | https://arxiv.org/abs/2004.13649 |
| DrQ-v2 | Simpler and stronger augmentation-based pixel RL | Strong modern baseline before world models | Still online and data-hungry relative to model-based methods | https://arxiv.org/abs/2107.09645 |
| PlaNet | Learn latent dynamics and plan in imagination | Pixel control with latent planning needs | Training and latent model stability are nontrivial | https://arxiv.org/abs/1811.04551 |
| Dreamer | Learn behaviors from latent imagination | Sample-efficient pixel control | More moving parts than model-free baselines | https://arxiv.org/abs/1912.01603 |
| DreamerV3 | Scaled-up world-model agent across domains | Broad, robust end-to-end training if complexity is acceptable | Heavier system and harder to trim down | https://arxiv.org/abs/2301.04104 |
| Decision Transformer | Sequence model over trajectories and returns | Offline RL or return-conditioned planning | Depends heavily on dataset quality and coverage | https://arxiv.org/abs/2106.01345 |

## Practical Selection Rules

- Discrete pixels, online training, minimal complexity:
  - Start with a DQN-family pixel baseline.
- Continuous pixels, online training, stronger visual robustness:
  - Compare DrQ-v2 against a simpler actor-critic baseline.
- Strong sample-efficiency pressure or planning over latent state:
  - Consider PlaNet or Dreamer-family methods.
- Offline dataset, sequence modeling, or conditional planning:
  - Consider Decision Transformer.
- If the user says "no feature engineering" but the environment is tiny and state-based:
  - Clarify whether they really mean "no handcrafted vision features" or "no task-specific state shaping at all."

## Common Failure Modes

- The issue is not the lack of visual power but a broken environment contract or reward signal.
- The encoder learns weak features because augmentation, temporal context, or replay diversity is wrong.
- The model is too large for the data budget, so the user mistakes under-training for representational inadequacy.
- Evaluation is misleading because train-time augmentations or stochasticity are not mirrored sensibly at eval time.

## Minimal-Feature-Engineering Response Pattern

When the user asks for end-to-end training, answer in this order:

1. State what raw input will be used.
2. Say which standard preprocessing remains acceptable.
3. Propose the lightest end-to-end baseline that matches the action space.
4. Name one stronger alternative if sample efficiency or visual robustness matters.
5. Explain what evidence would justify escalating to world models or sequence models.
