# Repo Integration Notes For `mlsnake`

Use this file when the task needs repo-aware DRL guidance instead of a generic RL answer.

## Verified Repo Facts

- The project goal is a minimal, reproducible, easy-to-modify Snake RL baseline built with Gymnasium and pure PyTorch, without introducing an external RL framework dependency. See `AGENTS.md:4`, `AGENTS.md:5`, `README.md:5`, and `README.md:7`.
- `mlsnake/core/` must stay side-effect free so unit tests and rollouts remain reproducible. See `AGENTS.md:7` and `README.md:11`.
- The environment contract is stable unless intentionally changed:
  - CHW `uint8` observations in `[0,255]`
  - shape `(4 * frame_stack, H, W)`
  - `Discrete(3)` actions with left/straight/right semantics
  See `AGENTS.md:8`, `README.md:115`, and `README.md:116`.
- The training entry point stays `train_snake_dqn.py` or `python -m mlsnake train`, and new options should be config-driven first. See `AGENTS.md:9`, `README.md:18`, and `README.md:82`.
- Training artifacts belong under `models/snake_dqn/` and `logs/snake_dqn/` unless config overrides are explicitly used. See `AGENTS.md:10`, `README.md:84`, and `README.md:86`.
- The current project already uses a standalone Dueling Double DQN agent with prioritized replay in pure PyTorch. See `AGENTS.md:20`, `README.md:14`, `README.md:122`, `README.md:124`, and `README.md:125`.
- The repo already exposes offline analysis and structured evaluation flows. See `README.md:132`, `README.md:134`, `README.md:135`, and `README.md:138`.
- If behavior changes, tests should be updated and `pytest -q` should run before the work is considered complete. See `AGENTS.md:12`, `AGENTS.md:14`, and `README.md:143`.

## Recommended Default Reasoning

- Start from the current DQN-family baseline before proposing a wholesale algorithm switch.
- Because the current environment is discrete-action and image-like, DQN-family improvements are usually a more natural first move than PPO, TD3, or SAC.
- Do not recommend an external RL framework by default. The repo explicitly values simplicity and reproducibility over framework breadth.
- When suggesting a larger algorithmic change, explain why the current DQN baseline is insufficient for the observed failure mode.

## Preferred Intervention Order

1. Validate environment semantics, reward signal, and evaluation protocol.
2. Check whether the current DQN setup is implemented correctly.
3. Tune replay, target updates, exploration, optimization, and reward shaping.
4. Consider architecture changes that still fit the current baseline.
5. Only then consider a bigger algorithm family change.

## Repo-Specific Output Expectations

- When giving advice, tie it back to concrete repo constraints instead of speaking only in generic RL terms.
- When suggesting code changes, keep them config-driven where possible.
- When suggesting verification, prefer commands and metrics that already exist in the repo:
  - `pytest -q`
  - `python3 train_snake_dqn.py`
  - `python3 -m mlsnake train`
  - `python3 analyze_training_results.py logs/snake_dqn`
  - `python3 -m mlsnake eval --config <cfg> --model <pth> --summary-json /tmp/mlsnake/eval_summary.json`

## Typical Repo-Aware Recommendations

- Good default: improve replay behavior, target updates, epsilon decay, reward shaping, or evaluation discipline within the current DQN stack.
- Higher bar: introduce PPO, TD3, or SAC only if the task or environment assumptions have changed enough to justify it.
- High skepticism: do not attribute poor performance to hyperparameters alone until environment and evaluation invariants are checked.
