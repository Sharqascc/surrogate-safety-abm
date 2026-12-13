"""Tests for UVH-26 weights path resolution.

Regression guard: data/detection.py formerly hardcoded
``/content/uvh26_weights/...`` as the default model path — only worked
on Colab. Resolver now searches $UVH26_WEIGHTS_DIR, ./uvh26_weights/,
then ~/uvh26_weights/ in that order.
"""
from __future__ import annotations

import pathlib

import pytest


def _touch(p: pathlib.Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("fake model")


def test_resolve_env_override(tmp_path, monkeypatch):
    """$UVH26_WEIGHTS_DIR takes priority."""
    env_dir = tmp_path / "env_weights"
    target = env_dir / "weights" / "YOLOv11-S" / "best.pt"
    _touch(target)
    monkeypatch.setenv("UVH26_WEIGHTS_DIR", str(env_dir))

    from surrogate_safety_abm.data.detection import _resolve_default_model_path
    assert _resolve_default_model_path() == target


def test_resolve_cwd_when_no_env(tmp_path, monkeypatch):
    """No env var → finds weights in cwd."""
    target = tmp_path / "uvh26_weights" / "weights" / "YOLOv11-S" / "best.pt"
    _touch(target)
    monkeypatch.delenv("UVH26_WEIGHTS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    from surrogate_safety_abm.data.detection import _resolve_default_model_path
    assert _resolve_default_model_path() == target


def test_resolve_env_beats_cwd(tmp_path, monkeypatch):
    """Ordering: env override wins over cwd."""
    env_dir = tmp_path / "env_weights"
    env_target = env_dir / "weights" / "YOLOv11-S" / "best.pt"
    _touch(env_target)

    cwd_dir = tmp_path / "cwd_wd"
    cwd_target = cwd_dir / "uvh26_weights" / "weights" / "YOLOv11-S" / "best.pt"
    _touch(cwd_target)

    monkeypatch.setenv("UVH26_WEIGHTS_DIR", str(env_dir))
    monkeypatch.chdir(cwd_dir)
    from surrogate_safety_abm.data.detection import _resolve_default_model_path
    assert _resolve_default_model_path() == env_target


def test_resolve_not_found_message_has_no_content_path(tmp_path, monkeypatch):
    """Regression: error must not mention /content/ (the old hardcoded path)."""
    monkeypatch.delenv("UVH26_WEIGHTS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    fake_home = tmp_path / "fakehome"
    fake_home.mkdir()
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: fake_home))

    from surrogate_safety_abm.data.detection import _resolve_default_model_path
    with pytest.raises(FileNotFoundError) as exc:
        _resolve_default_model_path()
    msg = str(exc.value)
    assert "UVH-26 weights not found" in msg
    assert "UVH26_WEIGHTS_DIR" in msg
    assert "/content/" not in msg, "regression: /content/ in error message"


def test_explicit_path_not_found_raises(tmp_path):
    """Explicit model_path that doesn't exist → FileNotFoundError naming it."""
    nonexistent = tmp_path / "does_not_exist.pt"
    from surrogate_safety_abm.data.detection import Detector
    with pytest.raises(FileNotFoundError) as exc:
        Detector(model_path=nonexistent)
    assert str(nonexistent) in str(exc.value)
