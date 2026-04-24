"""Unit tests for mlsnake.cli.sweep_cmd.

Tests focus on the pure helpers (no subprocess) and on the CLI-level
dry-run path so that we exercise plan formation without actually
spawning training processes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mlsnake.cli.sweep_cmd import (
    RunResult,
    _expand_config_args,
    _has_eval_summary,
    _newest_run_dir,
    _plan_runs,
    _read_log_dir,
    run,
)


# ------------------------------------------------------------------- helpers


def _write_cfg(path: Path, log_dir: str) -> None:
    """Drop a minimal yaml config pointing at an absolute log_dir."""
    path.write_text(f"project_name: \"t\"\nlog_dir: \"{log_dir}\"\n")


# -------------------------------------------------------------- tests helpers


def test_expand_literal_and_glob(tmp_path: Path) -> None:
    a = tmp_path / "a.yaml"; a.write_text("x: 1\n")
    b = tmp_path / "b.yaml"; b.write_text("x: 2\n")
    # Literal path, glob, duplicate: all three resolve to {a, b}.
    paths = _expand_config_args([str(a), str(tmp_path / "*.yaml"), str(a)])
    assert paths == [a.resolve(), b.resolve()]


def test_expand_drops_missing(tmp_path: Path) -> None:
    # Non-existent literal path is silently dropped (parser.error handles UX).
    paths = _expand_config_args([str(tmp_path / "missing.yaml")])
    assert paths == []


def test_read_log_dir(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    _write_cfg(cfg, str(tmp_path / "runs"))
    got = _read_log_dir(cfg)
    assert got == (tmp_path / "runs").resolve()


def test_read_log_dir_returns_none_on_invalid_yaml(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("not: [valid")  # malformed
    assert _read_log_dir(cfg) is None


def test_has_eval_summary(tmp_path: Path) -> None:
    log_dir = tmp_path / "run"
    run_dir = log_dir / "2026-1"
    run_dir.mkdir(parents=True)
    assert _has_eval_summary(log_dir) is False
    (run_dir / "eval_summary.json").write_text("{}")
    assert _has_eval_summary(log_dir) is True


def test_newest_run_dir_picks_max_mtime(tmp_path: Path) -> None:
    old = tmp_path / "old"; old.mkdir()
    new = tmp_path / "new"; new.mkdir()
    import os, time
    now = time.time()
    os.utime(old, (now - 3600, now - 3600))
    os.utime(new, (now, now))
    assert _newest_run_dir(tmp_path) == new


def test_plan_runs_skip_existing(tmp_path: Path) -> None:
    cfg1 = tmp_path / "cfg1.yaml"; cfg2 = tmp_path / "cfg2.yaml"
    log1 = tmp_path / "run1"; log2 = tmp_path / "run2"
    _write_cfg(cfg1, str(log1))
    _write_cfg(cfg2, str(log2))
    # Only log1 has an eval summary present.
    (log1 / "inner").mkdir(parents=True)
    (log1 / "inner" / "eval_summary.json").write_text("{}")
    to_run, to_skip = _plan_runs([cfg1, cfg2], skip_existing=True)
    assert [r.config_path for r in to_run] == [cfg2]
    assert [r.config_path for r in to_skip] == [cfg1]
    assert to_skip[0].skipped_reason == "eval_summary.json already present"


# ----------------------------------------------------------------- end-to-end


def test_dry_run_does_not_spawn_subprocess(tmp_path: Path, capsys, monkeypatch) -> None:
    """Dry-run must never call _run_train / _run_eval.

    We poison both to make the test fail loudly if we regress.
    """

    def _explode(*_a, **_kw):  # noqa: ANN001, ANN002
        raise AssertionError("subprocess was invoked during --dry-run")

    monkeypatch.setattr("mlsnake.cli.sweep_cmd._run_train", _explode)
    monkeypatch.setattr("mlsnake.cli.sweep_cmd._run_eval", _explode)
    cfg = tmp_path / "cfg.yaml"
    _write_cfg(cfg, str(tmp_path / "run"))
    run([str(cfg), "--dry-run", "-o", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert "would train" in out


def test_cli_errors_on_no_matches(tmp_path: Path) -> None:
    # An empty glob triggers parser.error -> SystemExit(2).
    with pytest.raises(SystemExit):
        run([str(tmp_path / "missing_*.yaml")])


def test_run_result_success_flags() -> None:
    rr = RunResult(config_path=Path("x"), log_dir=None,
                   train_rc=0, eval_rc=0)
    assert rr.succeeded is True
    rr.eval_rc = 1
    assert rr.succeeded is False
    rr2 = RunResult(config_path=Path("x"), log_dir=None,
                    skipped_reason="already done")
    assert rr2.succeeded is True
    rr3 = RunResult(config_path=Path("x"), log_dir=None,
                    train_rc=0, eval_rc=None)
    assert rr3.succeeded is True  # eval disabled is considered success
