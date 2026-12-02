"""Tests for surrogate_safety_abm.data.trajectory (4-way verified).

Per assertion:
  V1 = analytic / hand-computed
  V2 = independent library call (np.diff, direct savgol_filter)
  V3 = answer key from another module (statistics.mean, math.hypot)
  V4 = mutation-friendly (proven by separate mutation runs)
"""
from __future__ import annotations

import math
import statistics

import numpy as np
import pytest
from scipy.signal import savgol_filter

from surrogate_safety_abm.data.trajectory import (
    ProcessedTrajectory,
    TrajectoryPoint,
    build_trajectory,
    compute_kinematics,
    smooth_positions,
)


# ---------------------------------------------------------------- compute_kinematics

def test_kinematics_linear_ramp():
    t = np.linspace(0.0, 1.0, 21)
    x, y = 3.0 * t, 4.0 * t
    speed, heading = compute_kinematics(t, x, y)

    # V1: analytic — hypot(3,4)=5, atan2(4,3)
    np.testing.assert_allclose(speed, 5.0, atol=1e-12)
    np.testing.assert_allclose(heading, math.atan2(4.0, 3.0), atol=1e-12)

    # V2: independent — central difference at interior points
    # shape speed[1:-1] == (x[2:]-x[:-2])/(t[2:]-t[:-2]) == (19,)
    cx = (x[2:] - x[:-2]) / (t[2:] - t[:-2])
    cy = (y[2:] - y[:-2]) / (t[2:] - t[:-2])
    np.testing.assert_allclose(speed[1:-1], np.hypot(cx, cy), atol=1e-12)

    # V3: answer key — statistics.mean of interior speeds == 5 exactly
    assert statistics.mean(speed[1:-1]) == pytest.approx(5.0, abs=1e-12)


def test_kinematics_stationary():
    t = np.linspace(0.0, 1.0, 11)
    x = np.full_like(t, 7.0)
    y = np.full_like(t, -2.0)
    speed, heading = compute_kinematics(t, x, y)
    # speed is well-defined and must be exactly 0
    np.testing.assert_allclose(speed, 0.0, atol=1e-12)
    # heading is arctan2(0,0): mathematically undefined. Any value is a
    # float artifact, so only assert heading is a valid angle (finite, in [-pi,pi]).
    assert np.all(np.isfinite(heading))
    assert np.all(np.abs(heading) <= np.pi + 1e-12)


def test_kinematics_heading_quadrants():
    t = np.linspace(0.0, 1.0, 11)
    for vx, vy, expected in [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, math.pi / 2),
        (-1.0, 0.0, math.pi),
        (0.0, -1.0, -math.pi / 2),
    ]:
        speed, heading = compute_kinematics(t, vx * t, vy * t)
        np.testing.assert_allclose(speed, 1.0, atol=1e-12)
        np.testing.assert_allclose(heading, expected, atol=1e-12)


def test_kinematics_nonuniform_time_linear():
    t = np.array([0.0, 0.1, 0.35, 0.6, 1.0])
    x, y = 3.0 * t, 4.0 * t
    speed, heading = compute_kinematics(t, x, y)
    np.testing.assert_allclose(speed, 5.0, atol=1e-12)
    np.testing.assert_allclose(heading, math.atan2(4.0, 3.0), atol=1e-12)


# ---------------------------------------------------------------- smooth_positions

def test_smooth_preserves_linear():
    # V1: order-2 SG exactly preserves a linear ramp
    t = np.arange(20, dtype=float)
    x, y = 3.0 * t + 1.0, -2.0 * t + 5.0
    xs, ys = smooth_positions(x, y, window=7, polyorder=2)
    np.testing.assert_allclose(xs, x, atol=1e-10)
    np.testing.assert_allclose(ys, y, atol=1e-10)


def test_smooth_matches_scipy_directly():
    # V2: identical to direct savgol_filter
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal(30), rng.standard_normal(30)
    xs, ys = smooth_positions(x, y, window=7, polyorder=2)
    np.testing.assert_array_equal(xs, savgol_filter(x, 7, 2))
    np.testing.assert_array_equal(ys, savgol_filter(y, 7, 2))


def test_smooth_short_input_returns_unchanged():
    # Branch: len < window → return inputs verbatim (same objects)
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([4.0, 5.0, 6.0])
    xs, ys = smooth_positions(x, y, window=7)
    assert xs is x
    assert ys is y


def test_smooth_exact_window_filters_nonlinear():
    # Branch boundary: len(x) == window must FILTER, not short-circuit.
    # Nonlinear signal distinguishes the two paths.
    t = np.arange(7, dtype=float)
    x = t ** 2
    xs, _ = smooth_positions(x, x, window=7, polyorder=2)
    assert not np.array_equal(xs, x)


# ---------------------------------------------------------------- build_trajectory

def _linear_points(n: int, vx: float = 3.0, vy: float = 4.0, dt: float = 0.1):
    return [TrajectoryPoint(frame=i, time_s=i * dt, x_m=vx * i * dt, y_m=vy * i * dt)
            for i in range(n)]


def test_build_trajectory_too_short():
    assert build_trajectory(1, "car", _linear_points(5), min_length=10) is None


def test_build_trajectory_linear_ramp():
    # V1: analytic speed ≡ 5. V2: shapes. V3: statistics.mean answer key.
    traj = build_trajectory(42, "car", _linear_points(20), min_length=10, smooth_window=7)
    assert isinstance(traj, ProcessedTrajectory)
    assert traj.track_id == 42
    assert traj.class_name == "car"
    assert traj.times_s.shape == (20,)
    assert traj.x_m.shape == (20,)
    assert traj.speed_mps.shape == (20,)
    np.testing.assert_allclose(traj.speed_mps, 5.0, atol=1e-10)
    np.testing.assert_allclose(traj.heading_rad, math.atan2(4.0, 3.0), atol=1e-10)
    assert statistics.mean(traj.speed_mps) == pytest.approx(5.0, abs=1e-10)


def test_build_trajectory_sorts_by_time():
    pts = _linear_points(15)
    perm = [5, 0, 14, 3, 7, 1, 2, 4, 6, 8, 9, 10, 11, 12, 13]
    traj = build_trajectory(1, "car", [pts[i] for i in perm],
                            min_length=10, smooth_window=7)
    assert traj is not None
    assert np.all(np.diff(traj.times_s) > 0)
    np.testing.assert_allclose(traj.speed_mps, 5.0, atol=1e-10)


def test_build_trajectory_custom_min_length():
    traj = build_trajectory(1, "car", _linear_points(5), min_length=5)
    assert traj is not None
    assert traj.times_s.shape == (5,)


def test_kinematics_answer_key_math_hypot():
    # V3 second answer key: math.hypot on endpoint finite differences
    t = np.linspace(0.0, 1.0, 21)
    x, y = 3.0 * t, 4.0 * t
    speed, _ = compute_kinematics(t, x, y)
    vx = (x[-1] - x[0]) / (t[-1] - t[0])
    vy = (y[-1] - y[0]) / (t[-1] - t[0])
    assert statistics.mean(speed) == pytest.approx(math.hypot(vx, vy), abs=1e-12)
