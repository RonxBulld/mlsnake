"""Shared progress emitters, observers, and episode-window aggregators."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from mlsnake.utils.timing import format_duration


ProgressCallback = Optional[Callable[[Dict[str, Any]], None]]


class SPSEstimator:
    """EMA-based SPS tracker for stable ETA estimates.

    Cumulative average (global_step / elapsed) is polluted by:
      - pre-training fast phase (no learn steps → inflated SPS)
      - blocking operations (visualizer, matplotlib → deflated SPS)
    This class uses exponential moving average over interval SPS
    samples, converging to the true learning-phase SPS within a
    few updates after phase transitions.

    Usage: create one per training run, call update() wherever
    emit_step_progress / emit_episode_end_progress compute SPS.
    """

    def __init__(self, alpha: float = 0.15, warmup: int = 3) -> None:
        # alpha: EMA smoothing factor (higher = faster adaptation)
        self._alpha = alpha
        # warmup: number of samples before switching from cumulative to EMA
        self._warmup = warmup
        self._prev_step: int = 0
        self._prev_time: float = 0.0
        self._ema_sps: float = 0.0
        self._n: int = 0

    def update(self, global_step: int, elapsed: float) -> float:
        """Record a sample and return the smoothed SPS estimate."""
        step = int(global_step)
        if self._n == 0:
            # First call: seed with cumulative average
            self._prev_step = step
            self._prev_time = elapsed
            self._n = 1
            self._ema_sps = float(step) / max(1e-6, elapsed)
            return self._ema_sps

        dt = elapsed - self._prev_time
        ds = step - self._prev_step
        self._prev_step = step
        self._prev_time = elapsed
        self._n += 1

        if dt < 0.05:
            # Interval too short for a meaningful sample, return last
            return max(1.0, self._ema_sps)

        instant = float(ds) / dt

        if self._n <= self._warmup:
            # During warmup, use cumulative mean (more stable)
            self._ema_sps = float(step) / max(1e-6, elapsed)
        else:
            self._ema_sps += self._alpha * (instant - self._ema_sps)

        return max(1.0, self._ema_sps)


def _build_progress_payload(
    agent: Any,
    *,
    event: str,
    elapsed: float,
    eta_sec: float,
    sps: float,
    total_env_steps: int,
    foods_this_ep: int,
    ep_len: int,
    ep_return: float,
    end_reason: Any = None,
    max_foods_ever: int | None = None,
) -> dict[str, Any]:
    """Create a progress payload from the current training state."""

    payload = {
        "event": event,
        "global_step": int(agent.global_step),
        "total_steps": int(total_env_steps),
        "episode": int(agent.episode),
        "epsilon": float(agent._epsilon()),
        "updates": int(getattr(agent, "_updates", 0)),
        "last_td_loss": float(getattr(agent, "_last_td_loss", float("nan"))),
        "elapsed_sec": float(elapsed),
        "eta_sec": float(eta_sec),
        "sps": float(sps),
        "foods_this_ep": int(foods_this_ep),
        "ep_len": int(ep_len),
        "ep_return": float(ep_return),
    }
    if max_foods_ever is not None:
        payload["max_foods_ever"] = int(max_foods_ever)
    if end_reason is not None:
        payload["end_reason"] = end_reason
    return payload


def emit_step_progress(
    agent: Any,
    progress_callback: ProgressCallback,
    *,
    start_t: float,
    total_env_steps: int,
    foods_this_ep: int,
    ep_len: int,
    ep_return: float,
    sps_estimator: SPSEstimator | None = None,
) -> None:
    """Emit a step-level training progress event."""

    if progress_callback is None:
        return
    elapsed = max(1e-6, time.perf_counter() - start_t)
    if sps_estimator is not None:
        sps = sps_estimator.update(int(agent.global_step), elapsed)
    else:
        sps = float(agent.global_step) / elapsed
    remaining = max(0, int(total_env_steps) - int(agent.global_step))
    eta_sec = float(remaining) / max(1e-6, sps)
    try:
        progress_callback(
            _build_progress_payload(
                agent,
                event="step",
                elapsed=elapsed,
                eta_sec=eta_sec,
                sps=sps,
                total_env_steps=total_env_steps,
                foods_this_ep=foods_this_ep,
                ep_len=ep_len,
                ep_return=ep_return,
            )
        )
    except Exception:
        pass


def emit_episode_end_progress(
    agent: Any,
    progress_callback: ProgressCallback,
    *,
    start_t: float,
    total_env_steps: int,
    foods_this_ep: int,
    ep_len: int,
    ep_return: float,
    end_reason: Any,
    max_foods_ever: int,
    sps_estimator: SPSEstimator | None = None,
) -> None:
    """Emit an episode-end training progress event."""

    if progress_callback is None:
        return
    elapsed = max(1e-6, time.perf_counter() - start_t)
    if sps_estimator is not None:
        sps = sps_estimator.update(int(agent.global_step), elapsed)
    else:
        sps = float(agent.global_step) / elapsed
    remaining = max(0, int(total_env_steps) - int(agent.global_step))
    eta_sec = float(remaining) / max(1e-6, sps)
    try:
        progress_callback(
            _build_progress_payload(
                agent,
                event="episode_end",
                elapsed=elapsed,
                eta_sec=eta_sec,
                sps=sps,
                total_env_steps=total_env_steps,
                foods_this_ep=foods_this_ep,
                ep_len=ep_len,
                ep_return=ep_return,
                end_reason=end_reason,
                max_foods_ever=max_foods_ever,
            )
        )
    except Exception:
        pass


@dataclass
class EpisodeWindowAggregator:
    """Aggregate per-episode statistics and print interval summaries."""

    interval: int
    logger: Any
    count: int = 0
    window_start_ep: int = 1
    window_end_ep: int = 0
    sum_foods: int = 0
    sum_steps: int = 0
    max_foods: int = 0
    max_steps: int = 0
    max_foods_ever: int = 0
    reason_counts: dict[str, int] = field(
        default_factory=lambda: {
            "hit_wall": 0,
            "hit_self": 0,
            "starvation": 0,
            "time_limit": 0,
            "unknown": 0,
        }
    )

    def on_episode_end(self, stats: dict[str, Any]) -> None:
        ep = int(stats.get("episode", 0))
        foods = int(stats.get("foods_this_ep", 0))
        ep_len = int(stats.get("ep_len", 0))
        all_time = int(stats.get("max_foods_ever", foods))

        if self.count == 0:
            self.window_start_ep = max(1, ep)

        self.window_end_ep = ep
        self.count += 1
        self.sum_foods += foods
        self.sum_steps += ep_len
        self.max_foods = max(self.max_foods, foods)
        self.max_steps = max(self.max_steps, ep_len)
        self.max_foods_ever = max(self.max_foods_ever, all_time)

        reason = stats.get("end_reason")
        key = str(reason) if reason else "unknown"
        self.reason_counts[key] = self.reason_counts.get(key, 0) + 1

        if self.count >= max(1, int(self.interval)):
            self.flush(
                elapsed_sec=stats.get("elapsed_sec"),
                eta_sec=stats.get("eta_sec"),
            )

    def flush(self, elapsed_sec: float | None = None, eta_sec: float | None = None) -> None:
        if self.count == 0:
            return

        avg_foods = self.sum_foods / float(max(1, self.count))
        avg_steps = self.sum_steps / float(max(1, self.count))

        time_suffix = ""
        if elapsed_sec is not None or eta_sec is not None:
            time_suffix = (
                f" | 已用时间: {format_duration(elapsed_sec)}"
                f" | 预计剩余: {format_duration(eta_sec)}"
            )

        reason_labels = {
            "hit_wall": "撞墙",
            "hit_self": "撞身体",
            "starvation": "长时间未进食",
            "time_limit": "时间上限",
            "unknown": "其他",
        }
        reason_parts: list[str] = []
        for key, value in self.reason_counts.items():
            if value > 0:
                reason_parts.append(f"{reason_labels.get(key, key)} {value}")
        reasons_text = " | ".join(reason_parts) if reason_parts else "无"

        print(
            f"[第 {self.window_start_ep}~{self.window_end_ep} 局] "
            f"区间内平均每局吃到食物: {avg_foods:.2f} | "
            f"区间内单局最高吃到食物: {self.max_foods} | "
            f"区间内平均每局步数: {avg_steps:.2f} | "
            f"区间内单局最高步数: {self.max_steps} | "
            f"历史最高单局吃到食物: {self.max_foods_ever} | "
            f"停止原因统计: {reasons_text}{time_suffix}"
        )

        try:
            self.logger.add_scalars(
                "window/end_reasons",
                {
                    "hit_wall": int(self.reason_counts.get("hit_wall", 0)),
                    "hit_self": int(self.reason_counts.get("hit_self", 0)),
                    "starvation": int(self.reason_counts.get("starvation", 0)),
                    "time_limit": int(self.reason_counts.get("time_limit", 0)),
                    "unknown": int(self.reason_counts.get("unknown", 0)),
                },
                self.window_end_ep,
            )
        except Exception:
            pass

        self.count = 0
        self.window_start_ep = self.window_end_ep + 1
        self.sum_foods = 0
        self.sum_steps = 0
        self.max_foods = 0
        self.max_steps = 0
        for key in list(self.reason_counts.keys()):
            self.reason_counts[key] = 0


class TrainProgressReporter:
    """Progress callback adapter passed into the training loop."""

    def __init__(
        self,
        *,
        env: Any,
        agent: Any,
        logger: Any,
        visualizer: Any,
        tui_viewer: Any,
        tui_live: Any = None,
        use_console_progress: bool,
        episode_log_interval: int,
    ) -> None:
        self.env = env
        self.agent = agent
        self.logger = logger
        self.visualizer = visualizer
        self.tui_viewer = tui_viewer
        self.tui_live = tui_live
        self.use_console_progress = bool(use_console_progress)
        self.window = EpisodeWindowAggregator(interval=episode_log_interval, logger=logger)

    def _maybe_update_curves(self) -> None:
        """Move training artifact side effects out of env.step()."""

        env = self.env
        if env is None or not getattr(env, "auto_plot_food_curve", False):
            return
        food_curve_path = getattr(env, "food_curve_path", None)
        if not food_curve_path:
            return
        every = max(1, int(getattr(env, "food_curve_update_every", 100)))
        history = getattr(env, "episode_scores_history", None)
        if not history or (len(history) % every) != 0:
            return
        try:
            env.plot_food_curve(food_curve_path)
        except Exception:
            pass

    def __call__(self, stats: dict[str, Any]) -> None:
        event = str(stats.get("event", ""))

        if (
            self.tui_viewer is not None
            and getattr(self.tui_viewer, "enabled", False)
            and self.tui_live is not None
        ):
            try:
                self.tui_viewer.maybe_render(self.env, stats, live=self.tui_live)
            except Exception:
                pass

        if not self.use_console_progress:
            return

        step = int(stats.get("global_step", 0))
        total = max(1, int(stats.get("total_steps", 1)))
        pct = 100.0 * float(step) / float(total)
        eps = float(stats.get("epsilon", float("nan")))
        sps = float(stats.get("sps", float("nan")))
        loss = float(stats.get("last_td_loss", float("nan")))
        elapsed = format_duration(stats.get("elapsed_sec"))
        eta = format_duration(stats.get("eta_sec"))

        if event == "episode_end":
            self._maybe_update_curves()
            self.window.on_episode_end(stats)
            if self.visualizer is not None:
                self.visualizer.maybe_visualize(self.agent, stats)
            return

        line = (
            f"{pct:6.2f}% | step {step}/{total} | eps {eps:.3f} | "
            f"upd {stats.get('updates', 0)} | loss {loss:.4f} | "
            f"sps {sps:.0f} | elapsed {elapsed} | eta {eta}"
        )
        print(line, end="\r", flush=True)

    def finalize(self) -> None:
        self.window.flush()
