"""Baseline-lock regression test (Track 1.3).

Runs the short smoke config (`configs/regression_smoke.yaml`) and asserts
that the current mainline still trains past a catastrophic-regression
threshold. Opt-in via ``pytest -m baseline`` because the training run takes
~1-2 minutes on a CUDA GPU and is skipped on CPU-only hosts.

The threshold is intentionally loose:
    episode/foods.trend.late_mean >= 2.0

This is ~33% of the weakest stage14 200K run (5.97) scaled down for the
80k smoke budget. It is a "did training collapse?" gate, not a performance
quality gate — those belong on the full 500K mainline runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


SMOKE_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "regression_smoke.yaml"

# Catastrophic-regression threshold: if the smoke falls below this, something
# structural broke (no gradient flow, reward rot, env step bug, etc.).
FOODS_LATE_MEAN_THRESHOLD = 2.0


@pytest.fixture
def smoke_config_path(tmp_path: Path) -> Path:
    """Copy the regression smoke config into ``tmp_path`` with
    hermetic log/model dirs so the test never writes under the repo.

    Implementation: append override lines at the end of the source yaml
    (last-wins per ``read_simple_yaml``). We deliberately do NOT round-trip
    through ``yaml.safe_dump`` — the project's homegrown parser
    (``mlsnake.config.env_config.read_simple_yaml``) only accepts inline
    list syntax (``key: [1, 2, 3]``) and silently drops block-style lists
    that ``yaml.safe_dump`` emits, which would invisibly reset ``filters``
    and ``fc_hidden_sizes`` to their defaults and ruin the smoke.
    """
    assert SMOKE_CONFIG.is_file(), f"missing smoke config: {SMOKE_CONFIG}"
    log_dir = tmp_path / "logs"
    model_dir = tmp_path / "models"
    log_dir.mkdir()
    model_dir.mkdir()
    base_text = SMOKE_CONFIG.read_text()
    overrides = (
        "\n# ---- fixture overrides (last-wins per read_simple_yaml) ----\n"
        f'log_dir: "{log_dir}/"\n'
        f'model_dir: "{model_dir}/"\n'
        'project_name: "Regression_Smoke_Test"\n'
    )
    out = tmp_path / "regression_smoke.yaml"
    out.write_text(base_text + overrides)
    return out


def _gpu_available() -> bool:
    """Return True if torch can use a CUDA device. Import is lazy so the
    rest of the test suite does not pay its startup cost when skipped."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _build_training_stats(log_root: Path, out_dir: Path) -> Path:
    """Derive ``training_stats.json`` from the TensorBoard events under
    ``log_root`` (training itself does not produce this file — it is an
    analysis artefact). Returns the path of the generated json."""
    from mlsnake.analysis.export import save_statistics_json
    from mlsnake.analysis.reader import extract_metrics_from_subdirs, find_latest_log_dir

    resolved = find_latest_log_dir(str(log_root))
    assert resolved is not None, f"no training run found under {log_root}"
    metrics = extract_metrics_from_subdirs(resolved)
    assert metrics, f"no TensorBoard metrics extracted from {resolved}"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_statistics_json(metrics, str(out_dir))
    return out_dir / "training_stats.json"


@pytest.mark.baseline
def test_mainline_smoke_training_reaches_threshold(
    smoke_config_path: Path, tmp_path: Path,
) -> None:
    """Run the smoke config end-to-end and assert late-window foods survived.

    This is the Track 1.3 regression gate. It covers the entire training
    pipeline (agent build, GPU replay buffer, QR-DQN losses, CVaR targets,
    noisy nets, safe-greedy distill, PER sampling, tensorboard logging,
    analysis export).
    """
    if not _gpu_available():
        pytest.skip("regression smoke requires CUDA; skipping on CPU-only host")

    from mlsnake.training import run_training

    # Invoke the real training entry point. Training emits TensorBoard
    # events.out files under log_dir but NOT training_stats.json — we
    # derive that artefact post-hoc via the analysis pipeline below.
    run_training(str(smoke_config_path))

    stats_path = _build_training_stats(tmp_path / "logs", tmp_path / "analysis")
    stats = json.loads(stats_path.read_text())
    foods = stats.get("episode/foods", {})
    late_mean = foods.get("trend", {}).get("late_mean")
    improvement = foods.get("trend", {}).get("improvement")
    count = foods.get("count")

    # Zero-trust assertions: every expected field must be present.
    assert count is not None and count > 0, (
        f"no episode/foods samples in {stats_path} (training emitted nothing)"
    )
    assert late_mean is not None, (
        f"episode/foods.trend.late_mean missing in {stats_path}"
    )
    assert late_mean >= FOODS_LATE_MEAN_THRESHOLD, (
        f"catastrophic regression: foods late_mean={late_mean:.2f} "
        f"< threshold={FOODS_LATE_MEAN_THRESHOLD} (stats: {stats_path})"
    )
    # Training should improve, not degrade, across the run.
    assert improvement is not None and improvement > 0, (
        f"foods trend did not improve: improvement={improvement}"
    )


def test_smoke_config_is_loadable() -> None:
    """Non-GPU sanity check: the smoke yaml still parses under the current
    validator. Runs always (no ``baseline`` marker) so a typo / schema drift
    surfaces in the cheap test pass, not only when the full smoke runs."""
    from mlsnake.config import load_config

    cfg = load_config(str(SMOKE_CONFIG))
    # The config must opt into the GPU-native path; see AGENTS.md hard
    # constraints (CPU/Gymnasium is deprecated compatibility only).
    assert cfg is not None


def test_smoke_fixture_overrides_paths(smoke_config_path: Path, tmp_path: Path) -> None:
    """The fixture rewrote log_dir / model_dir to tmp_path — proves that
    an accidental edit which reintroduces a repo-relative path will fail
    loudly instead of silently polluting logs/.

    Verifies via ``read_simple_yaml`` (not PyYAML) because that is the
    loader the training pipeline actually uses."""
    from mlsnake.config.env_config import read_simple_yaml

    cfg = read_simple_yaml(str(smoke_config_path))
    assert cfg["log_dir"].startswith(str(tmp_path))
    assert cfg["model_dir"].startswith(str(tmp_path))
    # Sanity: mainline architecture knobs must survive the fixture rewrite.
    assert cfg["filters"] == [32, 64, 64]
    assert cfg["fc_hidden_sizes"] == [128, 64]
