"""Shared progress-callback emitters for DQN single/vector training."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional
import time


class _DqnTrainProgressMixin:
    """Provide reusable step/episode progress callback payload emitters."""

    def _emit_step_progress(
        self,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]],
        *,
        start_t: float,
        total_env_steps: int,
        foods_this_ep: int,
        ep_len: int,
        ep_return: float,
    ) -> None:
        if progress_callback is None:
            return
        elapsed = max(1e-6, time.perf_counter() - start_t)
        sps = float(self.global_step) / elapsed
        remaining = max(0, int(total_env_steps) - int(self.global_step))
        eta_sec = float(remaining) / max(1e-6, sps)
        try:
            progress_callback(
                {
                    "event": "step",
                    "global_step": int(self.global_step),
                    "total_steps": int(total_env_steps),
                    "episode": int(self.episode),
                    "epsilon": float(self._epsilon()),
                    "updates": int(getattr(self, "_updates", 0)),
                    "last_td_loss": float(getattr(self, "_last_td_loss", float("nan"))),
                    "elapsed_sec": float(elapsed),
                    "eta_sec": float(eta_sec),
                    "sps": float(sps),
                    "foods_this_ep": int(foods_this_ep),
                    "ep_len": int(ep_len),
                    "ep_return": float(ep_return),
                }
            )
        except Exception:
            pass

    def _emit_episode_end_progress(
        self,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]],
        *,
        start_t: float,
        total_env_steps: int,
        foods_this_ep: int,
        ep_len: int,
        ep_return: float,
        end_reason: Any,
        max_foods_ever: int,
    ) -> None:
        if progress_callback is None:
            return
        elapsed = max(1e-6, time.perf_counter() - start_t)
        sps = float(self.global_step) / elapsed
        remaining = max(0, int(total_env_steps) - int(self.global_step))
        eta_sec = float(remaining) / max(1e-6, sps)
        try:
            progress_callback(
                {
                    "event": "episode_end",
                    "global_step": int(self.global_step),
                    "total_steps": int(total_env_steps),
                    "episode": int(self.episode),
                    "epsilon": float(self._epsilon()),
                    "updates": int(getattr(self, "_updates", 0)),
                    "last_td_loss": float(getattr(self, "_last_td_loss", float("nan"))),
                    "elapsed_sec": float(elapsed),
                    "eta_sec": float(eta_sec),
                    "sps": float(sps),
                    "foods_this_ep": int(foods_this_ep),
                    "max_foods_ever": int(max_foods_ever),
                    "ep_len": int(ep_len),
                    "ep_return": float(ep_return),
                    "end_reason": end_reason,
                }
            )
        except Exception:
            pass
