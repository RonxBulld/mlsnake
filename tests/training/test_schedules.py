import math

import pytest

from mlsnake.config.schedules import (
    Schedule,
    constant_schedule,
    linear_schedule,
)


def test_constant_schedule_returns_same_value():
    s = constant_schedule(0.5)
    for t in [0, 1, 10, 12345]:
        assert math.isclose(s(t), 0.5, rel_tol=1e-6, abs_tol=1e-6)


@pytest.mark.parametrize("start,end,duration", [(1.0, 0.0, 10), (0.0, 1.0, 5)])
def test_linear_schedule_endpoints(start, end, duration):
    s = linear_schedule(start=start, end=end, duration=duration, t0=0)
    assert math.isclose(s(0), start, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(s(duration), end, rel_tol=1e-6, abs_tol=1e-6)


def test_linear_schedule_clamps_before_and_after():
    s = linear_schedule(start=1.0, end=0.0, duration=10, t0=5)
    # before t0 -> start
    assert math.isclose(s(0), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(s(5), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    # after t0+duration -> end
    assert math.isclose(s(20), 0.0, rel_tol=1e-6, abs_tol=1e-6)

