"""Info-dict extraction helpers for vectorized DQN training."""

from __future__ import annotations

from typing import Any


def _extract_ate_food(infos: Any, idx: int) -> bool:
    """Best-effort read of ate_food flag from vector infos."""
    try:
        if isinstance(infos, dict) and "ate_food" in infos and infos["ate_food"] is not None:
            return bool(infos["ate_food"][idx])
    except Exception:
        return False
    return False


def _extract_end_reason(infos: Any, idx: int) -> Any:
    """Best-effort read of end reason from vector infos."""
    reason = None
    try:
        if isinstance(infos, dict):
            if "final_info" in infos and infos["final_info"] is not None:
                fi = infos["final_info"][idx]
                if isinstance(fi, dict):
                    reason = fi.get("reason", None)
            if reason is None and "reason" in infos and infos["reason"] is not None:
                reason = infos["reason"][idx]
    except Exception:
        return None
    return reason


def _extract_final_observation(infos: Any, idx: int, default: Any) -> Any:
    """Best-effort read of final_observation (for truncation bootstrapping)."""
    try:
        if isinstance(infos, dict) and "final_observation" in infos and infos["final_observation"] is not None:
            return infos["final_observation"][idx]
    except Exception:
        return default
    return default
