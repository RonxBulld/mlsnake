# Repository Guidelines

## Project Structure & Module Organization
- `snake_core.py` hosts pure game logic (Point, GameStateTuple, movement helpers); keep it side-effect free for reproducibility.
- `xuancesnakeenv.py` adapts the core logic to Xuance/Gym-style environments; observation stacking lives in `frame_stacking.py`.
- `train_snake_dqn.py` is the only training entry point and reads `snake_env_config.yaml`; artifacts land in `models/snake_dqn/` and `logs/snake_dqn/`.
- `snake_agents.py` hosts the custom `SnakePerDuelingDDQNAgent` + learner that bolt PER、Double-DQN targets、soft updates, and dueling heads onto Xuance without forking it.
- Analysis notebooks/scripts (`analyze_training_results.py`, `training_analysis_report.md`, plots) sit at repo root for quick post-run reviews.

## Build, Test, and Development Commands
- Install runtime deps: `pip install -r requirements.txt` from the repo root.
- Optional profiling stack: `pip install -r requirements-dev.txt` to enable psutil/memory profilers.
- Local training: `python train_snake_dqn.py` (auto-registers `XuanceSnakeEnv`, seeds from config, writes `snake_dqn.pth`). The run now instantiates `SnakePerDuelingDDQNAgent`, so keep `snake_agents.py` in sync with Xuance if you upgrade dependencies.
- Reward/food curve refresh: rerun `python analyze_training_results.py logs/snake_dqn` after training to regenerate PNG summaries.
- Docker workflow (headless clusters): `docker build -t mlsnake .` then `docker run --rm -it mlsnake`.

## Coding Style & Naming Conventions
- Follow PEP 8 with 4-space indents and type hints (mirroring existing modules); prefer explicit `Point`, `GameStateTuple` types over raw tuples.
- Keep bilingual docstrings concise; start with a short English summary when possible, then optional Chinese clarification.
- Module-level constants are `UPPER_SNAKE_CASE`; helper functions use `snake_case`; RL classes follow `PascalCase` (`XuanceSnakeEnv`).
- No formatter is enforced—run `ruff format` or `black` locally only if you keep diffs minimal and mention it in the PR.
- When editing `snake_agents.py`, keep comments brief but clarify any deviations from upstream Xuance (e.g., why weights are flattened or how soft updates are applied) so future upgrades are painless.

## Testing Guidelines
- Pytest is the expected harness; add cases under `tests/` (create the folder if absent) and run `pytest -q` before pushing.
- Focus on deterministic units: e.g., parametrize `tests/test_snake_core.py` to cover direction changes, collision detection, and wall spawning.
- For environment wrappers, mock Xuance dependencies and assert CHW tensor shapes `(4 * frame_stack, H, W)` with `uint8` ranges.
- Add regression tests for prioritized replay utilities by faking buffer outputs and ensuring `SnakePerDDQLearner` consumes weights without crashing (use dependency injection/mocking to avoid GPU usage).

## Commit & Pull Request Guidelines
- Follow the existing history: one-line, imperative subject (Chinese is fine) describing the main change; keep body paragraphs for rationale/config bumps.
- Reference config or asset paths touched (`snake_env_config.yaml`, `models/` contents) and call out required retraining when behavior changes.
- PRs should include: summary, test command output, before/after reward curves (attach `food_curve.png` or `snake_rewards_final.png`), PER/epsilon schedule tweaks, and any reproducibility notes (seeds, hardware).

## Security & Configuration Tips
- Never hard-code credentials or cluster paths inside `snake_env_config.yaml`; load sensitive values via environment variables and mention them in the PR template.
- Regenerate artifacts inside `models/` and `logs/` locally but avoid committing large binaries unless explicitly requested—share via release assets instead.
