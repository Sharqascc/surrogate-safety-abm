"""Tests for surrogate_safety_abm.data.video_loader (4-way verified).

V1 = analytic (we chose the video params, so we know the truth)
V2 = ffprobe answer key (independent decoder)
V3 = PyAV answer key (independent decoder)
V4 = mutation — proven separately via audit script
"""
from __future__ import annotations

import shutil
import subprocess

import cv2
import numpy as np
import pytest

from surrogate_safety_abm.data.video_loader import VideoLoader


WIDTH, HEIGHT, FPS, N_FRAMES = 64, 64, 10.0, 5


def _write_video(path: Path, *, width=WIDTH, height=HEIGHT, fps=FPS, n=N_FRAMES) -> Path:
    """Write a video we control fully. mp4v/.mp4, fallback MJPG/.avi."""
    for fourcc_str, suffix in (("mp4v", ".mp4"), ("MJPG", ".avi")):
        candidate = path.with_suffix(suffix) if path.suffix != suffix else path
        vw = cv2.VideoWriter(
            str(candidate),
            cv2.VideoWriter_fourcc(*fourcc_str),
            fps, (width, height),
        )
        if not vw.isOpened():
            vw.release()
            continue
        for i in range(n):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = i * 40  # distinct per-frame channel value
            vw.write(frame)
        vw.release()
        if candidate.stat().st_size == 0:
            continue
        cap = cv2.VideoCapture(str(candidate))
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            return candidate
    pytest.skip("cv2 cannot write any usable video in this environment")


@pytest.fixture
def sample_video(tmp_path):
    return _write_video(tmp_path / "in")


def _ffprobe(path):
    if shutil.which("ffprobe") is None:
        pytest.skip("ffprobe not installed")
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames,width,height",
         "-of", "default=nw=1", str(path)],
        capture_output=True, text=True, timeout=30,
    )
    if r.returncode != 0:
        pytest.skip(f"ffprobe failed: {r.stderr[:200]}")
    return dict(l.split("=", 1) for l in r.stdout.strip().splitlines() if "=" in l)


def _pyav_count(path):
    try:
        import av
    except ImportError:
        pytest.skip("PyAV not installed")
    c = av.open(str(path))
    try:
        return sum(1 for _ in c.decode(video=0))
    finally:
        c.close()


# ---------------------------------------------------------------- metadata

def test_metadata_matches_what_we_wrote(sample_video):
    md = VideoLoader(sample_video).metadata
    assert md.width == WIDTH                                  # V1
    assert md.height == HEIGHT                                # V1
    assert md.fps == pytest.approx(FPS, rel=1e-6)             # V1
    assert md.n_frames == N_FRAMES                            # V1
    assert md.duration_s == pytest.approx(N_FRAMES / FPS, rel=1e-6)   # V1
    assert md.path == sample_video


def test_metadata_agrees_with_ffprobe(sample_video):
    info = _ffprobe(sample_video)                             # V2
    md = VideoLoader(sample_video).metadata
    assert md.n_frames == int(info["nb_read_frames"])
    assert md.width  == int(info["width"])
    assert md.height == int(info["height"])


def test_metadata_agrees_with_pyav(sample_video):
    av_n = _pyav_count(sample_video)                          # V3
    md = VideoLoader(sample_video).metadata
    assert md.n_frames == av_n


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="video not found"):
        VideoLoader(tmp_path / "nope.mp4")


def test_fps_zero_falls_back_to_30(monkeypatch, tmp_path):
    """If cv2 reports fps=0, code must fall back to 30.0."""
    class FakeCap:
        def __init__(self, *_a, **_k): pass
        def isOpened(self): return True
        def get(self, prop):
            return {
                cv2.CAP_PROP_FRAME_WIDTH: 64,
                cv2.CAP_PROP_FRAME_HEIGHT: 64,
                cv2.CAP_PROP_FPS: 0.0,
                cv2.CAP_PROP_FRAME_COUNT: 5,
            }.get(prop, 0)
        def release(self): pass
    p = tmp_path / "fake.mp4"
    p.write_bytes(b"x")
    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    md = VideoLoader(p).metadata
    assert md.fps == 30.0
    assert md.duration_s == pytest.approx(5 / 30.0)


# ---------------------------------------------------------------- frames()

def test_frames_stride1_yields_all(sample_video):
    got = list(VideoLoader(sample_video).frames(stride=1))
    assert len(got) == N_FRAMES                               # V1
    for k, (idx, t, frame) in enumerate(got):
        assert idx == k
        assert t == pytest.approx(k / FPS, rel=1e-6)
        assert frame.shape == (HEIGHT, WIDTH, 3)


def test_frames_stride2_yields_half(sample_video):
    got = list(VideoLoader(sample_video).frames(stride=2))
    assert [idx for idx, _, _ in got] == [0, 2, 4]            # V1


def test_frames_content_roundtrip(sample_video):
    """Decoded frames match what we encoded (per-frame channel value)."""
    for idx, _, frame in VideoLoader(sample_video).frames():
        expected = idx * 40
        actual = int(np.median(frame[:, :, 0]))
        assert abs(actual - expected) < 30, f"frame {idx}: {actual} vs {expected}"


def test_frames_stride_lt_1_raises(sample_video):
    loader = VideoLoader(sample_video)
    with pytest.raises(ValueError, match="stride must be >= 1"):
        list(loader.frames(stride=0))
    with pytest.raises(ValueError, match="stride must be >= 1"):
        list(loader.frames(stride=-1))


def test_frames_can_be_called_twice(sample_video):
    """Each call opens a fresh capture and exhausts it cleanly."""
    loader = VideoLoader(sample_video)
    a = list(loader.frames())
    b = list(loader.frames())
    assert len(a) == len(b) == N_FRAMES


def test_frames_length_agrees_with_metadata(sample_video):
    """V1 vs V1-consistency: metadata.n_frames must equal len(frames())."""
    loader = VideoLoader(sample_video)
    assert loader.metadata.n_frames == len(list(loader.frames()))
