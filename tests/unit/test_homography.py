"""Tests for surrogate_safety_abm.data.homography (3-way verified)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from surrogate_safety_abm.data.homography import Homography


def _apply_cv2(h, x, y):
    out = cv2.perspectiveTransform(np.array([[[x, y]]], dtype=np.float64), h)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def _apply_cv2_array(h, pts):
    out = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), h)
    return out.reshape(-1, 2)


def test_scalar_identity():
    h = Homography(matrix=np.eye(3))
    wx, wy = h.pixel_to_world(3.5, -7.2)
    assert (wx, wy) == (3.5, -7.2)
    assert (wx, wy) == pytest.approx(_apply_cv2(np.eye(3), 3.5, -7.2))


def test_scalar_scale():
    m = np.array([[2.5, 0, 0], [0, 2.5, 0], [0, 0, 1]], dtype=np.float64)
    h = Homography(matrix=m)
    wx, wy = h.pixel_to_world(3.0, 4.0)
    assert (wx, wy) == pytest.approx((7.5, 10.0))
    assert (wx, wy) == pytest.approx(_apply_cv2(m, 3.0, 4.0))


def test_scalar_translation():
    m = np.array([[1, 0, 10], [0, 1, 20], [0, 0, 1]], dtype=np.float64)
    h = Homography(matrix=m)
    assert h.pixel_to_world(0.0, 0.0) == pytest.approx((10.0, 20.0))
    assert h.pixel_to_world(0.0, 0.0) == pytest.approx(_apply_cv2(m, 0.0, 0.0))


def test_scalar_projective():
    m = np.array([[2.0, 0.5, 5.0], [0.1, 1.0, -3.0],
                  [0.001, 0.002, 1.0]], dtype=np.float64)
    h = Homography(matrix=m)
    x, y = 10.0, 20.0
    w = 0.001*x + 0.002*y + 1.0
    expected = ((2.0*x + 0.5*y + 5.0) / w, (0.1*x + 1.0*y - 3.0) / w)
    wx, wy = h.pixel_to_world(x, y)
    assert (wx, wy) == pytest.approx(expected)
    assert (wx, wy) == pytest.approx(_apply_cv2(m, x, y))


def test_scalar_horizon_raises():
    m = np.array([[1, 0, 0], [0, 1, 0], [1, -1, 0]], dtype=np.float64)
    with pytest.raises(ValueError, match="horizon"):
        Homography(matrix=m).pixel_to_world(5.0, 5.0)


def test_scalar_near_horizon_raises():
    m = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1e-12]], dtype=np.float64)
    with pytest.raises(ValueError, match="horizon"):
        Homography(matrix=m).pixel_to_world(0.0, 0.0)


def test_array_identity():
    h = Homography(matrix=np.eye(3))
    pts = np.array([[0.0, 0.0], [1.0, 2.0], [-3.0, 4.5]])
    np.testing.assert_allclose(h.pixel_to_world_array(pts), pts)


def test_array_matches_scalar():
    m = np.array([[1.2, 0.1, 5.0], [0.0, 0.9, -3.0],
                  [0.001, 0.002, 1.0]], dtype=np.float64)
    h = Homography(matrix=m)
    pts = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
    arr = h.pixel_to_world_array(pts)
    for i, (x, y) in enumerate(pts):
        assert arr[i] == pytest.approx(h.pixel_to_world(float(x), float(y)))


def test_array_matches_cv2():
    m = np.array([[1.1, 0.2, 7.0], [0.3, 0.9, -2.0],
                  [0.0001, 0.0002, 1.0]], dtype=np.float64)
    h = Homography(matrix=m)
    pts = np.array([[5.0, 6.0], [7.0, 8.0]])
    np.testing.assert_allclose(
        h.pixel_to_world_array(pts), _apply_cv2_array(m, pts),
        rtol=1e-9, atol=1e-9)


def test_array_horizon_raises():
    m = np.array([[1, 0, 0], [0, 1, 0], [1, -1, 0]], dtype=np.float64)
    pts = np.array([[5.0, 5.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="horizon"):
        Homography(matrix=m).pixel_to_world_array(pts)


def test_from_gcps_identity():
    px = [(0, 0), (1, 0), (1, 1), (0, 1)]
    h = Homography.from_gcps(px, px)
    assert h.pixel_to_world(0.5, 0.5) == pytest.approx((0.5, 0.5))


def test_from_gcps_recovers_scale():
    s = 2.5
    px = [(0, 0), (10, 0), (10, 10), (0, 10)]
    world = [(x * s, y * s) for x, y in px]
    h = Homography.from_gcps(px, world)
    assert h.pixel_to_world(4.0, 4.0) == pytest.approx((10.0, 10.0))
    for (x, y), (ex, ey) in zip(px, world):
        assert h.pixel_to_world(float(x), float(y)) == pytest.approx((ex, ey), abs=1e-6)
    ref, _ = cv2.findHomography(
        np.array(px, dtype=np.float64), np.array(world, dtype=np.float64), method=0)
    assert h.matrix == pytest.approx(ref, abs=1e-9)


def test_from_gcps_realistic_projective():
    h_known = np.array([[2.0, 0.1, 5.0], [0.05, 1.5, -3.0],
                        [0.001, 0.0005, 1.0]], dtype=np.float64)
    px = [(0, 0), (100, 0), (100, 100), (0, 100), (50, 50)]
    world = [list(_apply_cv2(h_known, x, y)) for x, y in px]
    h = Homography.from_gcps(px, world)
    for (x, y), (ex, ey) in zip(px, world):
        assert h.pixel_to_world(float(x), float(y)) == pytest.approx((ex, ey), abs=1e-4)
    assert h.matrix / h.matrix[2, 2] == pytest.approx(h_known / h_known[2, 2], rel=1e-6, abs=1e-7)
    ref, _ = cv2.findHomography(
        np.array(px, dtype=np.float64), np.array(world, dtype=np.float64), method=0)
    assert h.matrix == pytest.approx(ref, abs=1e-9)


def test_from_gcps_too_few():
    with pytest.raises(ValueError, match="at least 4"):
        Homography.from_gcps([(0, 0), (1, 0), (1, 1)],
                             [(0, 0), (1, 0), (1, 1)])


def test_from_gcps_mismatched_lengths():
    with pytest.raises(ValueError, match="at least 4"):
        Homography.from_gcps(
            [(0, 0), (1, 0), (1, 1), (0, 1)],
            [(0, 0), (1, 0), (1, 1)])


def test_from_gcps_cv2_returns_none(monkeypatch):
    monkeypatch.setattr(cv2, "findHomography", lambda *a, **k: (None, None))
    with pytest.raises(RuntimeError, match="estimation failed"):
        Homography.from_gcps(
            [(0, 0), (1, 0), (1, 1), (0, 1)],
            [(0, 0), (1, 0), (1, 1), (0, 1)])
