"""Differential tests for data.observed_ssm (cross-checked against ssm/)."""
import math
import numpy as np
from surrogate_safety_abm.data.observed_ssm import ObservedTrack, compute_pairwise_conflicts
from surrogate_safety_abm.ssm import compute_ttc, compute_drac


def _track(tid, times, xs, ys, speeds, headings):
    return ObservedTrack(
        track_id=tid, class_name="car",
        times_s=np.array(times, float), x_m=np.array(xs, float),
        y_m=np.array(ys, float), speed_mps=np.array(speeds, float),
        heading_rad=np.array(headings, float),
    )


def test_headon_cross_check_against_ssm():
    T = [0, 0.1, 0.2]
    a = _track(1, T, [0,1,2], [0,0,0], [10,10,10], [0,0,0])
    b = _track(2, T, [10,9,8], [0,0,0], [10,10,10], [math.pi]*3)
    events = compute_pairwise_conflicts(
        [a, b], intersection_center_m=(5, 0),
        intersection_zone_m=10, conflict_radius_m=12,
        ttc_threshold_s=3.0, min_gap_m=2.0, min_speed_mps=1.4,
    )
    assert len(events) > 0
    for ev in events:
        v_rel = ev.distance_m / ev.ttc_s
        assert math.isclose(ev.ttc_s, compute_ttc(ev.distance_m, v_rel).ttc_seconds, rel_tol=1e-6)
        assert math.isclose(ev.drac_ms2, compute_drac(ev.distance_m, v_rel).drac_ms2, rel_tol=1e-6)


def test_empty_tracks_returns_no_events():
    assert compute_pairwise_conflicts([]) == []


def test_single_track_returns_no_events():
    a = _track(1, [0, 0.1], [0, 1], [0, 0], [10, 10], [0, 0])
    assert compute_pairwise_conflicts([a]) == []


def test_non_converging_returns_no_events():
    T = [0, 0.1, 0.2]
    a = _track(1, T, [0,1,2], [0,0,0], [10,10,10], [0,0,0])
    b = _track(2, T, [10,11,12], [0,0,0], [10,10,10], [0,0,0])
    assert compute_pairwise_conflicts([a, b], intersection_center_m=(6, 0)) == []


def test_below_min_speed_returns_no_events():
    T = [0, 0.1, 0.2]
    a = _track(1, T, [0,1,2], [0,0,0], [0.5]*3, [0,0,0])
    b = _track(2, T, [10,9,8], [0,0,0], [0.5]*3, [math.pi]*3)
    assert compute_pairwise_conflicts([a, b], intersection_center_m=(5, 0), min_speed_mps=1.4) == []


# ==================================================================
# Coverage additions — targets uncovered lines 29-42, 109, 114,
# 123, 128, 133, 137, 151 in observed_ssm.py.
# Each test isolates exactly one gate; earlier gates pass.
# ==================================================================
import math
from types import SimpleNamespace

import numpy as np
import pytest

from surrogate_safety_abm.data.observed_ssm import (
    ObservedTrack,
    _inside_zone,
    compute_pairwise_conflicts,
    to_observed_tracks,
)
from surrogate_safety_abm.data.trajectory import ProcessedTrajectory


def _cov_otrk(track_id, times, xs, ys, speeds, headings):
    return ObservedTrack(
        track_id=track_id,
        class_name="car",
        times_s=np.asarray(times, dtype=float),
        x_m=np.asarray(xs, dtype=float),
        y_m=np.asarray(ys, dtype=float),
        speed_mps=np.asarray(speeds, dtype=float),
        heading_rad=np.asarray(headings, dtype=float),
    )


class TestToObservedTracks:
    """Coverage for to_observed_tracks (lines 29-42)."""

    def test_from_processed_trajectory(self):
        src = ProcessedTrajectory(
            track_id=7, class_name="car",
            times_s=np.array([0.0, 0.5, 1.0]),
            x_m=np.array([1.0, 2.0, 3.0]),
            y_m=np.array([4.0, 5.0, 6.0]),
            speed_mps=np.array([0.0, 1.0, 2.0]),
            heading_rad=np.array([0.0, 0.1, 0.2]),
        )
        out = to_observed_tracks([src])
        assert len(out) == 1
        o = out[0]
        assert o.track_id == 7 and o.class_name == "car"
        np.testing.assert_array_equal(o.times_s, src.times_s)
        np.testing.assert_array_equal(o.x_m, src.x_m)
        np.testing.assert_array_equal(o.y_m, src.y_m)
        np.testing.assert_array_equal(o.speed_mps, src.speed_mps)
        np.testing.assert_array_equal(o.heading_rad, src.heading_rad)
        for f in (o.times_s, o.x_m, o.y_m, o.speed_mps, o.heading_rad):
            assert isinstance(f, np.ndarray)

    def test_from_plain_lists(self):
        src = SimpleNamespace(
            track_id=1, class_name="car",
            times_s=[0.0, 1.0], x_m=[1.0, 2.0], y_m=[3.0, 4.0],
            speed_mps=[5.0, 6.0], heading_rad=[0.0, 0.1],
        )
        out = to_observed_tracks([src])
        assert isinstance(out[0].times_s, np.ndarray)
        np.testing.assert_array_equal(out[0].times_s, [0.0, 1.0])

    def test_empty(self):
        assert to_observed_tracks([]) == []

    def test_multiple(self):
        def mk(i):
            return ProcessedTrajectory(
                track_id=i, class_name="car",
                times_s=np.array([0.0]), x_m=np.array([0.0]),
                y_m=np.array([0.0]), speed_mps=np.array([1.0]),
                heading_rad=np.array([0.0]))
        out = to_observed_tracks([mk(0), mk(1), mk(2)])
        assert [o.track_id for o in out] == [0, 1, 2]


class TestInsideZone:
    """Boundary behavior for _inside_zone."""

    def test_boundary_is_inclusive(self):
        # V1: <= is inclusive; on the edge means "inside"
        assert _inside_zone(10.0, 0.0, 0.0, 0.0, 10.0) is True
        assert _inside_zone(0.0, 10.0, 0.0, 0.0, 10.0) is True
        assert _inside_zone(-10.0, -10.0, 0.0, 0.0, 10.0) is True

    def test_just_outside(self):
        assert _inside_zone(10.0001, 0.0, 0.0, 0.0, 10.0) is False
        assert _inside_zone(0.0, 10.0001, 0.0, 0.0, 10.0) is False

    def test_center(self):
        assert _inside_zone(3.0, 4.0, 3.0, 4.0, 0.0) is True


class TestPairwiseBranchCoverage:
    """One test per `continue` gate; earlier gates pass, target fires."""

    def test_short_time_overlap_returns_no_events(self):
        # line 109: t_end - t_start = 0.05 < 0.2
        # geometry would emit if the pair weren't skipped
        a = _cov_otrk(1, [0.0, 0.2], [-5.0]*2, [0.0]*2, [5.0]*2, [0.0]*2)
        b = _cov_otrk(2, [0.15, 0.25], [5.0]*2, [0.0]*2, [5.0]*2,
                      [math.pi]*2)
        assert compute_pairwise_conflicts(
            [a, b], intersection_center_m=(0.0, 0.0)) == []

    def test_time_point_outside_overlap_window_skips(self):
        # line 114: t_k=0.0 < t_start=0.3; only t_k in [0.3, 0.5] processed
        a = _cov_otrk(1, [0.0, 0.5], [-5.0]*2, [0.0]*2, [5.0]*2, [0.0]*2)
        b = _cov_otrk(2, [0.3, 0.5], [5.0]*2, [0.0]*2, [5.0]*2,
                      [math.pi]*2)
        result = compute_pairwise_conflicts(
            [a, b], intersection_center_m=(0.0, 0.0))
        for ev in result:
            assert ev.time_s >= 0.3

    def test_agent_a_outside_zone_returns_no_events(self):
        # line 123: A at x=15 (outside), B at x=5 (inside); geometry would
        # emit if A weren't filtered
        a = _cov_otrk(1, [0.0, 0.5], [15.0]*2, [0.0]*2, [5.0]*2,
                      [math.pi]*2)
        b = _cov_otrk(2, [0.0, 0.5], [5.0]*2, [0.0]*2, [5.0]*2, [0.0]*2)
        assert compute_pairwise_conflicts(
            [a, b], intersection_center_m=(0.0, 0.0)) == []

    def test_agent_b_below_min_speed_returns_no_events(self):
        # line 128: A fast+in-zone, B slow; B heading pi would emit if not
        # filtered by the speed gate
        a = _cov_otrk(1, [0.0, 0.5], [0.0]*2, [0.0]*2, [5.0]*2, [0.0]*2)
        b = _cov_otrk(2, [0.0, 0.5], [5.0]*2, [0.0]*2, [0.5]*2,
                      [math.pi]*2)
        assert compute_pairwise_conflicts(
            [a, b], intersection_center_m=(0.0, 0.0)) == []

    def test_agent_b_outside_zone_returns_no_events(self):
        # line 133: A at 0 (inside), B at 11 (outside, gap 11 in range)
        a = _cov_otrk(1, [0.0, 0.5], [0.0]*2, [0.0]*2, [5.0]*2, [0.0]*2)
        b = _cov_otrk(2, [0.0, 0.5], [11.0]*2, [0.0]*2, [5.0]*2,
                      [math.pi]*2)
        assert compute_pairwise_conflicts(
            [a, b], intersection_center_m=(0.0, 0.0)) == []

    def test_gap_too_small_returns_no_events(self):
        # line 137 (gap < min_gap): gap=1 < 2
        a = _cov_otrk(1, [0.0, 0.5], [0.0]*2, [0.0]*2, [10.0]*2, [0.0]*2)
        b = _cov_otrk(2, [0.0, 0.5], [1.0]*2, [0.0]*2, [10.0]*2,
                      [math.pi]*2)
        assert compute_pairwise_conflicts(
            [a, b], intersection_center_m=(0.0, 0.0)) == []

    def test_gap_too_large_returns_no_events(self):
        # line 137 (gap > radius): gap=16 > 12
        a = _cov_otrk(1, [0.0, 0.5], [-8.0]*2, [0.0]*2, [10.0]*2, [0.0]*2)
        b = _cov_otrk(2, [0.0, 0.5], [8.0]*2, [0.0]*2, [10.0]*2,
                      [math.pi]*2)
        assert compute_pairwise_conflicts(
            [a, b], intersection_center_m=(0.0, 0.0)) == []

    def test_ttc_above_threshold_returns_no_events(self):
        # line 151: A speed 2, B speed 1.9 both +x; gap=5, v_rel=0.1,
        # ttc=50 > default 3.0
        a = _cov_otrk(1, [0.0, 0.5], [0.0]*2, [0.0]*2, [2.0]*2, [0.0]*2)
        b = _cov_otrk(2, [0.0, 0.5], [5.0]*2, [0.0]*2, [1.9]*2, [0.0]*2)
        assert compute_pairwise_conflicts(
            [a, b], intersection_center_m=(2.5, 0.0)) == []

    def test_headon_converging_produces_event_with_correct_values(self):
        # Happy path with known geometry: 3 events, TTC=1, DRAC=5
        a = _cov_otrk(1, [0.0, 0.5, 1.0], [-5.0]*3, [0.0]*3, [5.0]*3,
                      [0.0]*3)
        b = _cov_otrk(2, [0.0, 0.5, 1.0], [5.0]*3, [0.0]*3, [5.0]*3,
                      [math.pi]*3)
        result = compute_pairwise_conflicts(
            [a, b], intersection_center_m=(0.0, 0.0))
        assert len(result) == 3
        for ev in result:
            # V1: analytic
            assert ev.ttc_s == pytest.approx(1.0, rel=1e-6)
            assert ev.drac_ms2 == pytest.approx(5.0, rel=1e-6)
            assert ev.distance_m == pytest.approx(10.0)
            # V2: recompute independently
            gap = math.hypot(5.0 - (-5.0), 0.0)
            v_rel = (5.0 * math.cos(0.0) - 5.0 * math.cos(math.pi)) * 1.0
            assert gap / v_rel == pytest.approx(ev.ttc_s)
            assert (v_rel ** 2) / (2.0 * gap) == pytest.approx(ev.drac_ms2)
            assert ev.agent_a == "obs_1" and ev.agent_b == "obs_2"
