"""Tests for data.extractor — loader/detector/homography mocked."""
from __future__ import annotations
import csv
from dataclasses import FrozenInstanceError

import pytest

from surrogate_safety_abm.data.detection import Detection
from surrogate_safety_abm.data.extractor import (
    Extractor, RawTrack, _dedupe_by_iou, _iou, write_trajectories_csv,
)
from surrogate_safety_abm.data import extractor as extractor_mod


def _det(x1=0.0, y1=0.0, x2=10.0, y2=20.0, *, conf=0.9,
         cls_id=0, cls_name="hatchback", anal="car"):
    return Detection(class_id=cls_id, class_name=cls_name,
                     analytical_class=anal, confidence=conf,
                     x1=x1, y1=y1, x2=x2, y2=y2)


# ---------- RawTrack ----------
class TestRawTrack:
    def test_fields(self):
        rt = RawTrack(track_id=1, class_name="car",
                      frames=[0, 1], times_s=[0.0, 0.25],
                      centroids_px=[(10.0, 20.0), (11.0, 21.0)])
        assert rt.track_id == 1
        assert rt.frames == [0, 1]

    def test_frozen(self):
        rt = RawTrack(track_id=1, class_name="car",
                      frames=[], times_s=[], centroids_px=[])
        with pytest.raises(FrozenInstanceError):
            rt.track_id = 2  # type: ignore[misc]


# ---------- _iou ----------
class TestIoU:
    def test_identical_boxes(self):
        a = _det(0, 0, 10, 10)
        assert _iou(a, a) == 1.0

    def test_partial_overlap(self):
        a, b = _det(0, 0, 10, 10), _det(5, 5, 15, 15)
        assert _iou(a, b) == pytest.approx(25 / 175)

    def test_no_overlap_horizontal(self):
        assert _iou(_det(0, 0, 10, 10), _det(20, 0, 30, 10)) == 0.0

    def test_no_overlap_vertical(self):
        assert _iou(_det(0, 0, 10, 10), _det(0, 20, 10, 30)) == 0.0

    @pytest.mark.parametrize("nan_field",
        ["x1", "y1", "x2", "y2"])
    def test_nan_coords_returns_zero(self, nan_field):
        """NaN coords are semantically invalid → 0.0, not NaN."""
        import dataclasses, math
        base = _det(0, 0, 10, 10)
        a = dataclasses.replace(base, **{nan_field: math.nan})
        assert _iou(a, base) == 0.0
        assert _iou(base, a) == 0.0

    def test_zero_area_boxes(self):
        a = b = _det(5, 5, 5, 5)
        assert _iou(a, b) == 0.0


# ---------- _dedupe_by_iou ----------
class TestDedupeByIoU:
    def test_empty(self):
        assert _dedupe_by_iou([]) == []

    def test_no_overlap_keeps_all(self):
        pairs = [(1, _det(0, 0, 10, 10)), (2, _det(100, 100, 110, 110))]
        assert {t for t, _ in _dedupe_by_iou(pairs)} == {1, 2}

    def test_overlap_drops_lower_confidence(self):
        low = (1, _det(0, 0, 10, 10, conf=0.3))
        high = (2, _det(0, 0, 10, 10, conf=0.9))
        kept = _dedupe_by_iou([low, high])
        assert len(kept) == 1
        assert kept[0][0] == 2

    def test_below_threshold_keeps_both(self):
        a = (1, _det(0, 0, 10, 10))
        b = (2, _det(6, 6, 16, 16))
        assert len(_dedupe_by_iou([a, b])) == 2

    def test_custom_threshold(self):
        a = (1, _det(0, 0, 10, 10))
        b = (2, _det(5, 5, 15, 15))
        assert len(_dedupe_by_iou([a, b], iou_threshold=0.1)) == 1
        assert len(_dedupe_by_iou([a, b], iou_threshold=0.2)) == 2


# ---------- Extractor init ----------
def test_init_attrs():
    loader, detector, homog = object(), object(), object()
    ex = Extractor(loader, detector, homography=homog, stride=3)
    assert ex.loader is loader
    assert ex.detector is detector
    assert ex.homography is homog
    assert ex.stride == 3


# ---------- run() ----------
class _FakeLoader:
    def __init__(self, n_frames=5):
        self.n_frames = n_frames
    def frames(self, stride=1):
        for i in range(self.n_frames):
            yield i, i * 0.25, f"f{i}"


class _FakeDetector:
    def __init__(self, per_frame):
        self.per_frame = per_frame
        self.calls = 0
    def track(self, frame):
        out = self.per_frame[self.calls] if self.calls < len(self.per_frame) else []
        self.calls += 1
        return out


class TestRun:
    def test_basic_accumulates(self):
        d = _det(0, 0, 10, 10)
        det = _FakeDetector([[(1, d)], [(1, d)]])
        ex = Extractor(_FakeLoader(n_frames=2), det)
        tracks = ex.run()
        assert len(tracks) == 1
        t = tracks[0]
        assert t.track_id == 1
        assert t.frames == [0, 1]
        assert t.times_s == [0.0, 0.25]
        assert len(t.centroids_px) == 2

    def test_max_frames_limit(self):
        det = _FakeDetector([[(1, _det())]] * 10)
        ex = Extractor(_FakeLoader(n_frames=10), det)
        tracks = ex.run(max_frames=2)
        assert tracks[0].frames == [0, 1]

    def test_dedup_applied_in_run(self):
        a = _det(0, 0, 10, 10, conf=0.9)
        b = _det(0, 0, 10, 10, conf=0.3)
        det = _FakeDetector([[(1, a), (2, b)]])
        ex = Extractor(_FakeLoader(n_frames=1), det)
        tracks = ex.run()
        assert len(tracks) == 1 and tracks[0].track_id == 1

    def test_new_track_creates_entry(self):
        det = _FakeDetector([[(1, _det(0, 0, 10, 10))],
                             [(2, _det(100, 100, 110, 110))]])
        ex = Extractor(_FakeLoader(n_frames=2), det)
        assert {t.track_id for t in ex.run()} == {1, 2}

    def test_no_detections_returns_empty(self):
        det = _FakeDetector([[]] * 3)
        ex = Extractor(_FakeLoader(n_frames=3), det)
        assert ex.run() == []


# ---------- to_world_trajectories ----------
class _FakeHomog:
    def __init__(self, fail_at=()):
        self.fail_at = set(fail_at)
    def pixel_to_world(self, px, py):
        if (px, py) in self.fail_at:
            raise ValueError("bad point")
        return (px / 100.0, py / 100.0)


class _FakeProcessed:
    def __init__(self, track_id):
        self.track_id = track_id
        self.class_name = "hatchback"
        self.times_s, self.x_m, self.y_m = [], [], []
        self.speed_mps, self.heading_rad = [], []


class TestToWorld:
    def test_raises_without_homography(self):
        ex = Extractor(_FakeLoader(), _FakeDetector([]))
        with pytest.raises(RuntimeError, match="homography required"):
            ex.to_world_trajectories([])

    def test_happy_path_calls_build(self, monkeypatch):
        calls = []
        def fake_build(tid, cls, pts, min_length, smooth_window):
            calls.append((tid, cls, len(pts), min_length, smooth_window))
            return _FakeProcessed(tid)
        monkeypatch.setattr(extractor_mod, "build_trajectory", fake_build)
        ex = Extractor(_FakeLoader(), _FakeDetector([]), homography=_FakeHomog())
        raw = RawTrack(track_id=1, class_name="hatchback",
                       frames=[0, 1, 2], times_s=[0.0, 0.25, 0.5],
                       centroids_px=[(0.0, 0.0), (100.0, 200.0), (200.0, 300.0)])
        out = ex.to_world_trajectories([raw], min_length=2, smooth_window=3)
        assert len(out) == 1
        assert calls[0] == (1, "hatchback", 3, 2, 3)

    def test_value_error_skips_point(self, monkeypatch):
        calls = []
        def fake_build(tid, cls, pts, min_length, smooth_window):
            calls.append(len(pts))
            return _FakeProcessed(tid)
        monkeypatch.setattr(extractor_mod, "build_trajectory", fake_build)
        homog = _FakeHomog(fail_at=[(100.0, 200.0)])
        ex = Extractor(_FakeLoader(), _FakeDetector([]), homography=homog)
        raw = RawTrack(track_id=1, class_name="hatchback",
                       frames=[0, 1, 2], times_s=[0.0, 0.25, 0.5],
                       centroids_px=[(0.0, 0.0), (100.0, 200.0), (200.0, 300.0)])
        ex.to_world_trajectories([raw], min_length=1, smooth_window=1)
        assert calls == [2]

    def test_build_returning_none_drops_track(self, monkeypatch):
        monkeypatch.setattr(extractor_mod, "build_trajectory", lambda *a, **k: None)
        ex = Extractor(_FakeLoader(), _FakeDetector([]), homography=_FakeHomog())
        raw = RawTrack(track_id=1, class_name="x", frames=[0], times_s=[0.0],
                       centroids_px=[(0.0, 0.0)])
        assert ex.to_world_trajectories([raw]) == []

    def test_empty_tracks_returns_empty(self):
        ex = Extractor(_FakeLoader(), _FakeDetector([]), homography=_FakeHomog())
        assert ex.to_world_trajectories([]) == []


# ---------- write_trajectories_csv ----------
class TestWriteCsv:
    def _mk(self):
        t = _FakeProcessed(1)
        t.times_s = [0.0, 0.25]
        t.x_m = [1.0, 2.0]
        t.y_m = [3.0, 4.0]
        t.speed_mps = [5.0, 6.0]
        t.heading_rad = [0.5, 0.6]
        return t

    def test_writes_csv(self, tmp_path):
        out = tmp_path / "out.csv"
        write_trajectories_csv([self._mk()], out)
        lines = out.read_text().splitlines()
        assert lines[0].startswith("track_id,class,frame_idx")
        assert len(lines) == 3

    def test_creates_parent_dir(self, tmp_path):
        out = tmp_path / "nested" / "deep" / "out.csv"
        write_trajectories_csv([self._mk()], out)
        assert out.exists()

    def test_row_formatting(self, tmp_path):
        out = tmp_path / "out.csv"
        write_trajectories_csv([self._mk()], out)
        with out.open() as f:
            rows = list(csv.reader(f))
        assert rows[1] == ["1", "hatchback", "0", "0.000",
                           "1.0000", "3.0000", "5.0000", "0.5000"]

    def test_empty_list_writes_header_only(self, tmp_path):
        out = tmp_path / "out.csv"
        write_trajectories_csv([], out)
        assert out.read_text().count("\n") == 1
