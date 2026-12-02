"""Tests for data.detection — YOLO mocked, no model download."""
from __future__ import annotations
import sys
import types
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from surrogate_safety_abm.data.detection import (
    UVH26_CLASSES, UVH26_TO_ANALYTICAL, Detection, Detector,
)


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr)
    def cpu(self):
        return self
    def numpy(self):
        return self._arr


class _FakeBoxes:
    def __init__(self, *, cls=None, conf=None, xyxy=None, ids=None):
        self.cls = _FakeTensor(cls) if cls is not None else None
        self.conf = _FakeTensor(conf) if conf is not None else None
        self.xyxy = _FakeTensor(xyxy) if xyxy is not None else None
        self.id = _FakeTensor(ids) if ids is not None else None


class _FakeResults:
    def __init__(self, boxes):
        self.boxes = boxes


@pytest.fixture
def fake_yolo(monkeypatch):
    state = {"predict": None, "track": None, "init_called": False, "init_path": None}
    class _FakeYOLO:
        def __init__(self, path):
            state["init_called"] = True
            state["init_path"] = path
        def predict(self, frame, **kw):
            return state["predict"]
        def track(self, frame, **kw):
            return state["track"]
    mod = types.ModuleType("ultralytics")
    mod.YOLO = _FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    return state


@pytest.fixture
def weights(tmp_path):
    p = tmp_path / "best.pt"
    p.write_bytes(b"fake")
    return p


@pytest.fixture
def detector(weights, fake_yolo):
    return Detector(model_path=weights)


class TestDetection:
    def test_properties(self):
        d = Detection(class_id=0, class_name="hatchback", analytical_class="car",
                      confidence=0.9, x1=10.0, y1=20.0, x2=50.0, y2=80.0)
        assert d.centroid == (30.0, 80.0)
        assert d.width == 40.0
        assert d.height == 60.0
        assert d.aspect == 60.0 / 40.0

    def test_aspect_zero_width(self):
        d = Detection(class_id=0, class_name="hatchback", analytical_class="car",
                      confidence=0.9, x1=10.0, y1=20.0, x2=10.0, y2=80.0)
        assert d.aspect == 0.0

    def test_frozen(self):
        d = Detection(class_id=0, class_name="hatchback", analytical_class="car",
                      confidence=0.9, x1=0.0, y1=0.0, x2=1.0, y2=1.0)
        with pytest.raises(FrozenInstanceError):
            d.confidence = 0.5  # type: ignore[misc]


class TestClassTables:
    def test_uvh26_classes_complete(self):
        assert set(UVH26_CLASSES.keys()) == set(range(14))

    def test_to_analytical_covers_every_class(self):
        assert set(UVH26_TO_ANALYTICAL.keys()) == set(UVH26_CLASSES.values())

    @pytest.mark.parametrize("name,expected", [
        ("hatchback", "car"), ("sedan", "car"), ("suv", "car"),
        ("muv", "car"), ("van", "car"),
        ("bus", "bus"), ("mini_bus", "bus"), ("tempo_traveller", "bus"),
        ("truck", "truck"), ("lcv", "truck"),
        ("three_wheeler", "three_wheeler"),
        ("two_wheeler", "two_wheeler"),
        ("bicycle", "bicycle"), ("other", "other"),
    ])
    def test_to_analytical_mapping(self, name, expected):
        assert UVH26_TO_ANALYTICAL[name] == expected


class TestInit:
    def test_missing_weights_raises(self, tmp_path, fake_yolo):
        with pytest.raises(FileNotFoundError, match="UVH-26 weights not found"):
            Detector(model_path=tmp_path / "nope.pt")

    def test_success_stores_attrs(self, weights, fake_yolo):
        d = Detector(model_path=weights, confidence_threshold=0.5,
                     imgsz=640, tracker_yaml="custom.yaml")
        assert d.conf == 0.5
        assert d.imgsz == 640
        assert d.tracker_yaml == "custom.yaml"
        assert fake_yolo["init_called"] is True
        assert fake_yolo["init_path"] == str(weights)


class TestToDetection:
    def test_known_class_three_wheeler(self, detector):
        d = detector._to_detection(6, 0.87, np.array([1.0, 2.0, 3.0, 4.0]))
        assert d is not None
        assert d.class_id == 6
        assert d.class_name == "three_wheeler"
        assert d.analytical_class == "three_wheeler"
        assert d.confidence == 0.87
        assert (d.x1, d.y1, d.x2, d.y2) == (1.0, 2.0, 3.0, 4.0)

    def test_known_class_hatchback_maps_to_car(self, detector):
        # class_name != analytical_class — catches broken mapping
        d = detector._to_detection(0, 0.9, np.array([0, 0, 1, 1]))
        assert d.class_name == "hatchback"
        assert d.analytical_class == "car"

    def test_unknown_class_returns_none(self, detector):
        assert detector._to_detection(999, 0.5, np.array([0, 0, 1, 1])) is None


class TestDetect:
    def test_happy(self, detector, fake_yolo):
        fake_yolo["predict"] = [_FakeResults(_FakeBoxes(
            cls=[0, 6], conf=[0.9, 0.8],
            xyxy=[[10, 20, 50, 80], [100, 150, 140, 200]]))]
        dets = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
        assert len(dets) == 2
        assert dets[0].class_name == "hatchback"
        assert dets[1].class_name == "three_wheeler"

    def test_boxes_none_returns_empty(self, detector, fake_yolo):
        fake_yolo["predict"] = [_FakeResults(None)]
        assert detector.detect(np.zeros((10, 10, 3), dtype=np.uint8)) == []

    def test_unknown_class_filtered(self, detector, fake_yolo):
        fake_yolo["predict"] = [_FakeResults(_FakeBoxes(
            cls=[0, 999], conf=[0.9, 0.8],
            xyxy=[[10, 20, 50, 80], [100, 150, 140, 200]]))]
        dets = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))
        assert len(dets) == 1


class TestTrack:
    def test_happy(self, detector, fake_yolo):
        fake_yolo["track"] = [_FakeResults(_FakeBoxes(
            ids=[1, 2], cls=[0, 6], conf=[0.9, 0.8],
            xyxy=[[10, 20, 50, 80], [100, 150, 140, 200]]))]
        pairs = detector.track(np.zeros((10, 10, 3), dtype=np.uint8))
        assert len(pairs) == 2
        assert pairs[0][0] == 1
        assert pairs[0][1].class_name == "hatchback"
        assert pairs[1][0] == 2

    def test_boxes_none_returns_empty(self, detector, fake_yolo):
        fake_yolo["track"] = [_FakeResults(None)]
        assert detector.track(np.zeros((10, 10, 3), dtype=np.uint8)) == []

    def test_ids_none_returns_empty(self, detector, fake_yolo):
        fake_yolo["track"] = [_FakeResults(_FakeBoxes(
            cls=[0], conf=[0.9], xyxy=[[10, 20, 50, 80]]))]
        assert detector.track(np.zeros((10, 10, 3), dtype=np.uint8)) == []

    def test_unknown_class_filtered(self, detector, fake_yolo):
        fake_yolo["track"] = [_FakeResults(_FakeBoxes(
            ids=[1, 2], cls=[0, 999], conf=[0.9, 0.8],
            xyxy=[[10, 20, 50, 80], [100, 150, 140, 200]]))]
        pairs = detector.track(np.zeros((10, 10, 3), dtype=np.uint8))
        assert len(pairs) == 1 and pairs[0][0] == 1
