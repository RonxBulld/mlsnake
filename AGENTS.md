# Repository Guidelines

## Overall Goal & Constraints
- **Overall goal:** keep this repo a *minimal, reproducible, easy-to-modify* Snake RL baseline with a GPU-native training path (`TensorSnakeEnv` + pure PyTorch agent/training), without introducing an external RL framework dependency.
- **Decision preference:** before asking the user to choose between options, first evaluate which option is most likely to achieve the core goal faster and better, and present that option as the default recommendation.
- **Non-goals:** turning this into a general RL library; chasing SOTA performance at the expense of clarity/reproducibility; adding heavyweight dependencies or complex distributed training stacks; committing large run artifacts into git.
- **Hard constraints (do not break silently):**
  - `mlsnake/core/` stays side-effect free (pure game logic) so unit tests and rollouts remain reproducible.
  - Environment interface stays stable unless explicitly intended: CHW `uint8` observations in `[0,255]` with shape `(4 * frame_stack, H, W)`, and `Discrete(3)` actions (0=left, 1=straight, 2=right).
  - Research, tuning, benchmarking, and new training recommendations must treat the GPU-native environment path (`TensorSnakeEnv` with `vector_backend: gpu`) as the primary and only supported target; CPU single-env and Gymnasium vector training paths are deprecated compatibility modes.
  - Hardware and cost recommendations should assume the local machine uses a privately owned RTX 4070 Ti with 12 GB VRAM and zero rental cost, unless the user explicitly asks for a different deployment target.
  - `train_snake_dqn.py` (or `python -m mlsnake train`) remains the training entry point and reads `configs/snake_env_default.yaml` (or `SNAKE_CONFIG`); new training options should be config-driven first.
  - Training artifacts land under `models/snake_dqn/` and `logs/snake_dqn/` (or config overrides); avoid committing large binaries unless explicitly requested.
  - Never hard-code credentials/cluster paths; use environment variables when needed.
- **Definition of done (verification):**
  - Changes are consistent with existing docs (`PROJECT_GUIDE.md`) and keep this file under 500 lines.
  - If behavior changes: add/update tests under `tests/` and run `pytest -q` before considering the work complete.

## Project Structure & Module Organization
- `mlsnake/core/` hosts pure game logic (Point, GameStateTuple, movement helpers); keep it side-effect free for reproducibility.
- `mlsnake/env/` hosts both the GPU-native `TensorSnakeEnv` training path and the legacy Gymnasium-compatible `SnakeEnv`; keep new environment work aligned with the GPU-native path, while treating CPU/Gymnasium training as deprecated compatibility support.
- `train_snake_dqn.py` (or `python -m mlsnake train`) is the training entry point; reads `configs/snake_env_default.yaml`; artifacts land in `models/snake_dqn/` and `logs/snake_dqn/`.
- `mlsnake/agents/` hosts the standalone `SnakePerDuelingDDQNAgent` (PER + Double-DQN targets + soft updates + dueling heads) implemented in pure PyTorch.
- Analysis notebooks/scripts (`analyze_training_results.py`, `training_analysis_report.md`, plots) sit at repo root for quick post-run reviews.

## Build, Test, and Development Commands
- Install runtime deps: `pip install -r requirements.txt` from the repo root.
- Optional profiling stack: `pip install -r requirements-dev.txt` to enable psutil/memory profilers.
- Local training: `python train_snake_dqn.py` or `python -m mlsnake train` (seeds from config, writes `snake_dqn.pth`). The run instantiates `SnakePerDuelingDDQNAgent` and no longer depends on Xuance.
- Reward/food curve refresh: rerun `python analyze_training_results.py logs/snake_dqn` after training to regenerate PNG summaries.
- Docker workflow (headless clusters): `docker build -t mlsnake .` then `docker run --rm -it mlsnake`.

## Coding Style & Naming Conventions
- Follow PEP 8 with 4-space indents and type hints (mirroring existing modules); prefer explicit `Point`, `GameStateTuple` types over raw tuples.
- Keep bilingual docstrings concise; start with a short English summary when possible, then optional Chinese clarification.
- Module-level constants are `UPPER_SNAKE_CASE`; helper functions use `snake_case`; RL classes follow `PascalCase` (`XuanceSnakeEnv`).
- No formatter is enforced—run `ruff format` or `black` locally only if you keep diffs minimal and mention it in the PR.
- When editing `mlsnake/agents/`, keep comments brief and clarify algorithmic choices (e.g., soft vs. hard target updates, PER hyperparameters) so future maintenance is painless.

## Testing Guidelines
- Pytest is the expected harness; add cases under `tests/` (create the folder if absent) and run `pytest -q` before pushing.
- Focus on deterministic units: e.g., parametrize `tests/core/test_snake_core.py` to cover direction changes, collision detection, and wall spawning.
- For the environment, assert CHW tensor shapes `(4 * frame_stack, H, W)` with `uint8` ranges.
- Add regression tests for prioritized replay utilities by faking buffer outputs and verifying priorities/weights update without GPU usage.

## Commit & Pull Request Guidelines
- Follow the existing history: one-line, imperative subject (Chinese is fine) describing the main change; keep body paragraphs for rationale/config bumps.
- Reference config or asset paths touched (`configs/snake_env_default.yaml`, `models/` contents) and call out required retraining when behavior changes.
- PRs should include: summary, test command output, before/after reward curves (attach `food_curve.png` or `snake_rewards_final.png`), PER/epsilon schedule tweaks, and any reproducibility notes (seeds, hardware).

## Security & Configuration Tips
- Never hard-code credentials or cluster paths inside `configs/snake_env_default.yaml`; load sensitive values via environment variables and mention them in the PR template.
- Regenerate artifacts inside `models/` and `logs/` locally but avoid committing large binaries unless explicitly requested—share via release assets instead.
