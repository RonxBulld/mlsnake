"""Shared duration formatting helpers for training progress output."""

from __future__ import annotations


def format_duration(seconds: float | None) -> str:
    """Render a duration in HH:MM:SS format."""
    if seconds is None:
        seconds = 0.0
    sec = int(max(0, seconds))
    mins, sec = divmod(sec, 60)
    hours, mins = divmod(mins, 60)
    return f"{hours:02d}:{mins:02d}:{sec:02d}"
