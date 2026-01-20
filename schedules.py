"""Simple scheduling utilities for time-varying hyperparameters.

English: Minimal helpers to express parameters as functions of global step.
中文：用于随训练步数变化地调度超参数的简单工具。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class Schedule:
    """Wrap a function f(t) -> value as a callable schedule."""

    fn: Callable[[int], float]

    def __call__(self, t: int) -> float:
        return float(self.fn(int(t)))


def constant_schedule(value: float) -> Schedule:
    """Return a schedule that always outputs the same value."""

    def fn(_: int) -> float:
        return float(value)

    return Schedule(fn)


def linear_schedule(start: float, end: float, duration: int, t0: int = 0) -> Schedule:
    """Piecewise-linear schedule from start to end over a given duration.

    - For t <= t0: returns start.
    - For t >= t0 + duration: returns end.
    - Otherwise: returns the linear interpolation between start and end.
    """
    duration = max(1, int(duration))
    t0 = int(t0)

    def fn(t: int) -> float:
        t = int(t)
        if t <= t0:
            return float(start)
        if t >= t0 + duration:
            return float(end)
        x = (t - t0) / float(duration)
        return float((1.0 - x) * start + x * end)

    return Schedule(fn)


def three_phase_linear_schedule(
    start: float,
    mid: float,
    end: float,
    t1: int,
    t2: int,
) -> Schedule:
    """Three-phase linear schedule: start -> mid -> end.

    Phase 1: [0, t1]       linear from start to mid
    Phase 2: [t1, t2]      linear from mid to mid (constant if t2 == t1)
    Phase 3: [t2, +inf)    linear from mid to end (or constant if end==mid)
    """
    t1 = max(0, int(t1))
    t2 = max(t1, int(t2))

    def fn(t: int) -> float:
        t = int(t)
        if t <= t1:
            # early: start -> mid
            if t1 == 0:
                return float(mid)
            x = t / float(t1)
            return float((1.0 - x) * start + x * mid)
        if t <= t2:
            # middle: stay at mid
            return float(mid)
        # late: mid -> end over [t2, 2*t2 - t1] by default
        # if t2 == t1, this degenerates to constant end=mid.
        span = max(1, t2 - t1)
        x = (t - t2) / float(span)
        x = max(0.0, min(1.0, x))
        return float((1.0 - x) * mid + x * end)

    return Schedule(fn)


__all__ = [
    "Schedule",
    "constant_schedule",
    "linear_schedule",
    "three_phase_linear_schedule",
]

