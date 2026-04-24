# MLSnake

> Minimal, reproducible Snake RL baseline — GPU-native `TensorSnakeEnv` +
> pure PyTorch DQN / QR-DQN agent; no external RL framework dependency.

## Quick start

```bash
pip install -r requirements.txt            # runtime deps
python -m mlsnake train                    # train mainline on GPU
python -m mlsnake eval --config <cfg>      # evaluate a trained checkpoint
python -m mlsnake analyze logs/snake_dqn   # post-hoc analysis
python -m mlsnake sweep configs/experiments/stage16_c0_*.yaml  # batch runs
tensorboard --logdir logs/snake_dqn        # live metrics
```

All four sub-commands read `configs/snake_env_default.yaml` by default. Point
`SNAKE_CONFIG=...` or pass a positional arg to override.

## Choosing a config

| Use case | Config | Notes |
|---|---|---|
| Default minimum baseline | `configs/snake_env_default.yaml` | Narrow recipe; mainline `use_*` flags pull defaults from `mlsnake/config/schema.py`. |
| Current mainline (GPU, 20M steps) | `configs/snake_env_gpu.yaml` | QR-DQN + state-CVaR + safe-greedy distill; see `docs/feature_flags.md`. |
| Regression smoke (CI / pytest) | `configs/regression_smoke.yaml` | 200k steps; used by `pytest -m baseline`. |
| Active experiments | `configs/experiments/*.yaml` | Archived variants under `_archive/`; catalog in `docs/experiment_registry.md`. |

## Docs

- **`AGENTS.md`** — hard constraints (goals, non-goals, interface, hardware).
- **`docs/architecture.md`** — layered architecture, module boundaries, training
  details, configuration reference, migration history (v2.0 refactor).
- **`docs/config_reference.md`** — generated reference of every config key.
- **`docs/experiment_registry.md`** — registry of all 78 stage configs with
  status (`pass` / `fail_stability` / `tb-only` / `no_run`), mainline chain
  (`v3 → a1 → m0 → m5 → c0`), and archive provenance.
- **`docs/feature_flags.md`** — taxonomy of every `use_*` flag: adopted /
  candidate / archived / absent.

## Environment interface

- Observation: CHW `uint8`, shape `(4 * frame_stack, H, W)`, range `[0, 255]`.
- Action: `Discrete(3)` — `0=左转`, `1=直行`, `2=右转`.
- Reward / termination: see `mlsnake/reward/engine.py`.

## Testing

```bash
pytest -q                 # full suite (excludes opt-in baseline marker)
pytest -m baseline        # opt-in regression smoke (~1-2 min on CUDA GPU)
```

The `baseline` marker runs a short mainline training under
`configs/regression_smoke.yaml` and asserts late-window foods survive a
catastrophic-regression threshold. See `tests/integration/test_baseline_lock.py`.

## Container

```bash
docker build -t mlsnake .
docker run --rm -it mlsnake
```

## Troubleshooting

- **No CUDA**: training falls back to CPU; set `device: cpu` explicitly.
- **Headless server**: keep `render: False` and watch via TensorBoard / PNG.
- **TensorBoard not installed**: logger silently downgrades to NoOp; run
  `pip install tensorboard` to enable.
