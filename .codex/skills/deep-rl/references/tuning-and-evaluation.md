# Tuning And Evaluation

Use this file for hyperparameter priorities, experiment design, and statistically defensible evaluation.

## High-Leverage Sources

- SB3 RL tips: https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html
- DQN module docs: https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html
- PPO module docs: https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html
- SAC module docs: https://stable-baselines3.readthedocs.io/en/master/modules/sac.html
- TD3 module docs: https://stable-baselines3.readthedocs.io/en/master/modules/td3.html
- Deep Reinforcement Learning that Matters: https://arxiv.org/abs/1709.06560
- What Matters In On-Policy Reinforcement Learning?: https://arxiv.org/abs/2006.05990
- Revisiting Design Choices in Proximal Policy Optimization: https://arxiv.org/abs/2009.10897
- RLiable: https://arxiv.org/abs/2108.13264

## Tuning Order

1. Validate environment semantics and reward shaping.
2. Validate execution topology and data movement.
3. Validate evaluation protocol and logging.
4. Tune the highest-leverage algorithm knobs.
5. Change architecture or representation only after the basics are sound.
6. Run multi-seed comparisons before declaring a win.

## Algorithm-Specific Priorities

| Family | Highest-leverage knobs | Typical failure symptoms |
| --- | --- | --- |
| DQN family | replay warmup, target update schedule, exploration decay, batch size, reward clipping, replay sampling policy | Q spikes, unstable value targets, plateau after early gains |
| PPO | rollout length, minibatch size, number of epochs, clip range, learning rate, GAE settings, target KL | Premature collapse, noisy returns, over-updating, brittle variance across seeds |
| TD3 | policy delay, target smoothing noise, critic/actor learning rate, batch size, replay warmup | Overestimation, actor drift, unstable critics |
| SAC | entropy temperature strategy, learning rate, batch size, replay warmup, target update rate | Entropy collapse, unstable critic scale, poor exploration |
| Pixel end-to-end methods | augmentation, frame stacking, encoder capacity, replay diversity, observation normalization | Representation collapse, severe sample hunger, strong train/eval gap |

## System Throughput Triage

- Check where environment stepping runs before tuning algorithm knobs.
- Check whether observations, actions, rewards, or done flags move between CPU and GPU every step.
- Check whether multiple environments are stepped in a batch or through a single Python loop.
- Check whether forced synchronization points hide the true throughput bottleneck.
- If the simulator is already GPU-native, optimize same-device data flow before changing the policy network.

## Evaluation Rules

- Use a separate evaluation environment whenever practical.
- Distinguish `truncated` from true terminal transitions.
- Report more than one seed. Prefer multiple independent seeds before comparing curves.
- Do not trust a single lucky run or the maximum score alone.
- When possible, summarize with robust statistics such as median or interquartile-style metrics instead of only the mean.
- If the task is visual RL, verify that train-time augmentation does not make evaluation interpretation meaningless.

## Practical Tuning Heuristics

- Start from an implementation's documented defaults or tuned zoo configs, not from memory.
- Change one subsystem at a time so the causal story stays interpretable.
- If returns are flat, first ask whether the agent is collecting useful experience at all.
- If learning is unstable, inspect the target construction, scaling, and bootstrapping path before adding a larger model.
- If training is slow, ask whether the collector is blocked on environment stepping or host-device copies before changing hyperparameters.
- If the user wants no feature engineering, prefer trying stronger end-to-end baselines and augmentation before giving up and hand-crafting state features.

## Evidence-Aware Reporting

When recommending a hyperparameter change, explain:

1. What symptom it addresses
2. Why this knob is high leverage for this algorithm
3. Which source motivates the change
4. What metric should improve if the change was correct
