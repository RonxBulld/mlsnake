"""Sweep subcommand: run multiple training configs sequentially/concurrently
and aggregate their results via the existing analysis.compare pipeline.

Design notes
------------
* subprocess-based: each training run is a fresh ``python -m mlsnake train``
  process so that CUDA state, seeds, and telemetry are isolated per config.
* concurrency defaults to 1 to respect the 12 GB VRAM envelope of a single
  RTX 4070 Ti. Raising it is an explicit opt-in.
* Eval step reuses ``python -m mlsnake eval --summary-json ...`` so the
  registry/compare tooling can consume the resulting ``eval_summary.json``.
* Final aggregation calls ``generate_experiment_comparison`` in-process; no
  external report generator is introduced (奥卡姆).

Not in scope
------------
* Hyperparameter search (grid/random). Sweep is a batch runner, not a tuner.
* Automatic resume of failed runs. Use ``--skip-existing`` to avoid redoing
  successful runs after a partial failure.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob as globlib
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Reuse the established stability-gate and report renderer.
from mlsnake.analysis.compare import generate_experiment_comparison
from mlsnake.utils.paths import get_project_root


# --------------------------------------------------------------------- types


@dataclass
class RunResult:
    """Outcome of a single config within a sweep."""

    config_path: Path
    log_dir: Path | None
    train_rc: int | None = None
    eval_rc: int | None = None
    run_dir: Path | None = None
    skipped_reason: str | None = None
    stdout_log: Path | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        """True only if train+eval both exited 0 (or eval was skipped by flag)."""
        if self.skipped_reason is not None:
            return True
        if self.train_rc != 0:
            return False
        if self.eval_rc is None:
            # eval disabled
            return True
        return self.eval_rc == 0


# ----------------------------------------------------------------- utilities


def _expand_config_args(raw: list[str]) -> list[Path]:
    """Expand positional args: each may be a literal path or a glob pattern.

    Duplicates are suppressed so the same config supplied via both glob and
    explicit path is executed only once.
    """
    out: list[Path] = []
    seen: set[Path] = set()
    for token in raw:
        # If the token contains no glob metacharacters, glob() returns [];
        # fall back to treating it as a literal path so that typos surface
        # as "file not found" via the parser.error in run().
        matches = sorted(globlib.glob(token)) or [token]
        for m in matches:
            path = Path(m).resolve()
            if not path.is_file():
                continue
            if path in seen:
                continue
            seen.add(path)
            out.append(path)
    return out


def _read_log_dir(cfg_path: Path) -> Path | None:
    """Extract ``log_dir`` from a YAML config."""
    try:
        data = yaml.safe_load(cfg_path.read_text())
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    raw = data.get("log_dir")
    if not raw:
        return None
    root = get_project_root()
    path = Path(raw)
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def _has_eval_summary(log_dir: Path) -> bool:
    """Check whether any child dir of ``log_dir`` contains eval_summary.json."""
    if not log_dir.is_dir():
        return False
    for child in log_dir.iterdir():
        if child.is_dir() and (child / "eval_summary.json").is_file():
            return True
    return False


def _newest_run_dir(log_dir: Path) -> Path | None:
    """Return the most recently modified subdirectory of ``log_dir``.

    Training writes a timestamped directory (e.g. ``Stage16_..._20260419-183047``)
    inside ``log_dir``; selecting the newest one is the simplest reliable way
    to locate the freshly produced run artefacts for the eval step.
    """
    if not log_dir.is_dir():
        return None
    subs = [c for c in log_dir.iterdir() if c.is_dir()]
    if not subs:
        return None
    return max(subs, key=lambda p: p.stat().st_mtime)


# --------------------------------------------------------------- subprocess


def _run_train(cfg_path: Path, stdout_log: Path, timeout_s: int | None) -> int:
    """Invoke ``python -m mlsnake train <cfg>`` and return exit code."""
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    with stdout_log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n\n===== TRAIN {cfg_path} @ {dt.datetime.now().isoformat()} =====\n")
        fh.flush()
        proc = subprocess.Popen(
            [sys.executable, "-m", "mlsnake", "train", str(cfg_path)],
            stdout=fh,
            stderr=subprocess.STDOUT,
        )
        try:
            return proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            fh.write(f"\n===== TIMEOUT after {timeout_s}s =====\n")
            return 124


def _run_eval(
    cfg_path: Path,
    run_dir: Path,
    stdout_log: Path,
    *,
    episodes: int,
    timeout_s: int | None,
) -> int:
    """Invoke ``python -m mlsnake eval`` producing eval_summary.json in run_dir."""
    summary_path = run_dir / "eval_summary.json"
    with stdout_log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n\n===== EVAL {cfg_path} -> {summary_path} =====\n")
        fh.flush()
        proc = subprocess.Popen(
            [
                sys.executable, "-m", "mlsnake", "eval",
                "--config", str(cfg_path),
                "--episodes", str(episodes),
                "--summary-json", str(summary_path),
            ],
            stdout=fh,
            stderr=subprocess.STDOUT,
        )
        try:
            return proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            fh.write(f"\n===== EVAL TIMEOUT after {timeout_s}s =====\n")
            return 124


# ---------------------------------------------------------------- sweep core


def _plan_runs(
    cfg_paths: list[Path],
    *,
    skip_existing: bool,
) -> tuple[list[RunResult], list[RunResult]]:
    """Split configs into (to_run, to_skip) based on existing eval summaries."""
    to_run: list[RunResult] = []
    to_skip: list[RunResult] = []
    for cfg in cfg_paths:
        log_dir = _read_log_dir(cfg)
        rr = RunResult(config_path=cfg, log_dir=log_dir)
        if skip_existing and log_dir is not None and _has_eval_summary(log_dir):
            rr.skipped_reason = "eval_summary.json already present"
            to_skip.append(rr)
            continue
        to_run.append(rr)
    return to_run, to_skip


def _execute_single(
    rr: RunResult,
    *,
    output_dir: Path,
    episodes: int,
    no_eval: bool,
    train_timeout: int | None,
    eval_timeout: int | None,
) -> RunResult:
    """Run train (+ optional eval) for one config; populate RunResult."""
    rr.stdout_log = output_dir / "logs" / f"{rr.config_path.stem}.log"
    rc = _run_train(rr.config_path, rr.stdout_log, train_timeout)
    rr.train_rc = rc
    if rc != 0:
        rr.errors.append(f"train rc={rc}")
        return rr
    # Discover the run dir produced by training.
    if rr.log_dir is not None:
        rr.run_dir = _newest_run_dir(rr.log_dir)
    if no_eval:
        return rr
    if rr.run_dir is None:
        rr.errors.append("no run_dir found after training")
        return rr
    erc = _run_eval(
        rr.config_path, rr.run_dir, rr.stdout_log,
        episodes=episodes, timeout_s=eval_timeout,
    )
    rr.eval_rc = erc
    if erc != 0:
        rr.errors.append(f"eval rc={erc}")
    return rr


def _render_sweep_report(
    output_path: Path,
    sweep_started: str,
    sweep_ended: str,
    ran: list[RunResult],
    skipped: list[RunResult],
    compare_rel: str | None,
) -> None:
    """Write a compact Markdown summary of the sweep."""
    lines: list[str] = [
        "# Sweep Report",
        "",
        f"Start: {sweep_started}",
        f"End:   {sweep_ended}",
        f"Total: {len(ran) + len(skipped)} configs  "
        f"(ran {len(ran)}, skipped {len(skipped)})",
        "",
        "## Executed",
        "",
        "| Config | Train RC | Eval RC | Run dir | Notes |",
        "|---|---|---|---|---|",
    ]
    for rr in ran:
        trc = "-" if rr.train_rc is None else str(rr.train_rc)
        erc = "-" if rr.eval_rc is None else str(rr.eval_rc)
        rd = str(rr.run_dir) if rr.run_dir else "-"
        notes = ", ".join(rr.errors) if rr.errors else ("ok" if rr.succeeded else "fail")
        if not rr.succeeded:
            notes = f"**{notes}**"
        lines.append(f"| `{rr.config_path.name}` | {trc} | {erc} | `{rd}` | {notes} |")
    if skipped:
        lines.extend(["", "## Skipped", ""])
        for rr in skipped:
            lines.append(f"- `{rr.config_path.name}` — {rr.skipped_reason}")
    if compare_rel is not None:
        lines.extend(["", "## Comparison", "", f"See [`{compare_rel}`]({compare_rel})."])
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------- CLI entry


def run(argv: list[str], *, script_file: str | None = None) -> None:
    """Entry point invoked by ``python -m mlsnake sweep``."""
    _ = script_file
    parser = argparse.ArgumentParser(
        prog="mlsnake sweep",
        description="批量执行多个训练配置，并用 analysis.compare 聚合结果。",
    )
    parser.add_argument("configs", nargs="+",
                        help="YAML 配置文件路径或 glob（可多个）。")
    # Default concurrency is 1 because a single 256-env GPU training run already
    # uses roughly 2-3 GB of VRAM for the replay buffer alone; running two
    # concurrently is feasible on RTX 4070 Ti 12 GB but leaves little margin,
    # and anything above 2 will OOM.
    parser.add_argument("-j", "--concurrency", type=int, default=1,
                        help="并行训练进程数（默认 1；GPU 显存受限时勿超过 2）。")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="报告输出目录。默认 /tmp/mlsnake/sweep_<timestamp>/。")
    parser.add_argument("--skip-existing", action="store_true",
                        help="若目标 log_dir 下已有 eval_summary.json，则跳过该 config。")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印执行计划，不实际调用 training。")
    parser.add_argument("--no-eval", action="store_true",
                        help="仅训练，不触发 eval 子步骤。")
    parser.add_argument("--no-compare", action="store_true",
                        help="训练完成后不运行 analysis.compare 聚合。")
    parser.add_argument("--episodes", type=int, default=80,
                        help="eval 步骤的 episodes 数（默认 80，对齐 stage16 习惯）。")
    parser.add_argument("--train-timeout", type=int, default=14400,
                        help="单个配置训练超时（秒，默认 14400 = 4 小时）。")
    parser.add_argument("--eval-timeout", type=int, default=1800,
                        help="单个配置 eval 超时（秒，默认 1800 = 30 分钟）。")
    args = parser.parse_args(argv)

    cfg_paths = _expand_config_args(args.configs)
    if not cfg_paths:
        parser.error(f"no config files matched: {args.configs}")

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = args.output or Path("/tmp/mlsnake") / f"sweep_{ts}"
    output_dir.mkdir(parents=True, exist_ok=True)

    to_run, to_skip = _plan_runs(cfg_paths, skip_existing=args.skip_existing)

    print(f"[sweep] {len(cfg_paths)} configs matched")
    print(f"[sweep] to_run={len(to_run)}  skipped={len(to_skip)}")
    print(f"[sweep] output={output_dir}")
    if args.dry_run:
        for rr in to_run:
            print(f"  would train: {rr.config_path}")
        for rr in to_skip:
            print(f"  would skip: {rr.config_path}  ({rr.skipped_reason})")
        return

    sweep_started = dt.datetime.now().isoformat(timespec="seconds")
    results: list[RunResult] = list(to_skip)
    exec_list: list[RunResult] = []
    t0 = time.time()
    # ThreadPool is sufficient here because each worker spends ~100% of its
    # wall-clock in subprocess.Popen.wait, so the GIL is released; switching
    # to ProcessPool would only add fork overhead.
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futures = {
            pool.submit(
                _execute_single, rr,
                output_dir=output_dir,
                episodes=args.episodes,
                no_eval=args.no_eval,
                train_timeout=args.train_timeout,
                eval_timeout=args.eval_timeout,
            ): rr
            for rr in to_run
        }
        for fut in as_completed(futures):
            rr = fut.result()
            exec_list.append(rr)
            status = "OK" if rr.succeeded else "FAIL"
            elapsed = time.time() - t0
            print(f"[sweep] {status}  {rr.config_path.name}  (t+{elapsed:.0f}s)")
    sweep_ended = dt.datetime.now().isoformat(timespec="seconds")
    results.extend(exec_list)

    # Cross-experiment comparison via existing analysis pipeline.
    compare_rel: str | None = None
    if not args.no_compare:
        run_dirs = [str(rr.run_dir) for rr in exec_list if rr.run_dir is not None]
        if run_dirs:
            compare_path = output_dir / "comparison.md"
            try:
                generate_experiment_comparison(run_dirs, str(compare_path))
                compare_rel = compare_path.name
            except Exception as exc:  # noqa: BLE001
                print(f"[sweep] comparison failed: {exc}")
        else:
            print("[sweep] no run_dirs to compare")

    report_path = output_dir / f"sweep_{ts}.md"
    _render_sweep_report(report_path, sweep_started, sweep_ended,
                         exec_list, to_skip, compare_rel)
    print(f"[sweep] report: {report_path}")
    fail_count = sum(1 for rr in exec_list if not rr.succeeded)
    if fail_count:
        print(f"[sweep] {fail_count} config(s) failed; see report above.")
        sys.exit(1)
