"""Tests for surrogate_safety_abm.release — CLI release pipeline."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from surrogate_safety_abm import release as rel


# ── _slugify ────────────────────────────────────────────────────────────

def test_slugify_basic():
    assert rel._slugify("feat: add X") == "feat-add-x"


def test_slugify_special_chars():
    assert rel._slugify("fix(status): cross-file & kwarg") == "fix-status-cross-file-kwarg"


def test_slugify_truncates():
    assert len(rel._slugify("a" * 100)) == 60


def test_slugify_empty_falls_back():
    assert rel._slugify("!!!") == "auto-branch"


# ── _resolve_token ──────────────────────────────────────────────────────

def test_resolve_token_from_flag(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    assert rel._resolve_token("ghp_abc") == "ghp_abc"


def test_resolve_token_from_github_token_env(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_env1")
    monkeypatch.delenv("GH_TOKEN", raising=False)
    assert rel._resolve_token(None) == "ghp_env1"


def test_resolve_token_from_gh_token_env(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setenv("GH_TOKEN", "ghp_env2")
    assert rel._resolve_token(None) == "ghp_env2"


def test_resolve_token_flag_wins(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_env")
    monkeypatch.setenv("GH_TOKEN", "ghp_env2")
    assert rel._resolve_token("ghp_flag") == "ghp_flag"


def test_resolve_token_missing_raises(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        rel._resolve_token(None)


# ── main() --dry-run ────────────────────────────────────────────────────

def _mock_run_clean(cmd, cwd, check=True):
    r = MagicMock()
    r.stdout = ""
    r.returncode = 0
    return r


def _mock_run_dirty(cmd, cwd, check=True):
    r = MagicMock()
    if cmd[:2] == ["git", "status"]:
        r.stdout = "M src/x.py\n"
    elif cmd[:3] == ["git", "rev-parse", "--short"]:
        r.stdout = "abc1234\n"
    else:
        r.stdout = ""
    r.returncode = 0
    return r


def test_main_dry_run_clean_tree(tmp_path, capsys):
    with patch.object(rel, "_run", side_effect=_mock_run_clean):
        rc = rel.main(["--commit-msg", "x", "--pr-title", "y",
                       "--dry-run", "--cwd", str(tmp_path)])
    assert rc == 1
    assert "nothing to commit" in capsys.readouterr().err


def test_main_dry_run_dirty_tree(tmp_path, capsys):
    with patch.object(rel, "_run", side_effect=_mock_run_dirty):
        rc = rel.main(["--commit-msg", "x", "--pr-title", "add foo",
                       "--dry-run", "--cwd", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "branch" in out
    assert "release/add-foo" in out


# ── main() full path with mocked externals ─────────────────────────────

class _FakeCtx:
    def __init__(self, data):
        self._b = json.dumps(data).encode()
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
    def read(self):
        return self._b


def _api_factory(pr_exists=False, conclusion="success"):
    calls = {"poll": 0, "pr_created": 0}
    def _api(url, token, method="GET", data=None):
        if "pulls?head=" in url:
            if pr_exists:
                return _FakeCtx([{"number": 7, "html_url": "..."}])
            return _FakeCtx([])
        if url.endswith("/pulls") and method == "POST":
            calls["pr_created"] += 1
            return _FakeCtx({"number": 42, "html_url": "https://example/42"})
        if "check-runs" in url:
            calls["poll"] += 1
            return _FakeCtx({"check_runs": [
                {"name": "test", "status": "completed", "conclusion": conclusion}
            ]})
        if url.endswith("/merge"):
            return _FakeCtx({"merged": True, "sha": "def5678abcd"})
        return _FakeCtx({})
    return _api, calls


def test_main_full_success(tmp_path, capsys):
    api, _ = _api_factory(pr_exists=False)
    with patch.object(rel, "_run", side_effect=_mock_run_dirty), \
         patch.object(rel, "_api", side_effect=api), \
         patch.object(rel.time, "sleep"), \
         patch.object(rel, "_resolve_token", return_value="ghp_x"):
        rc = rel.main(["--commit-msg", "test", "--pr-title", "add feature",
                       "--cwd", str(tmp_path), "--timeout", "10"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "PR #42" in out
    assert "merged: def5678" in out


def test_main_check_failure_aborts_merge(tmp_path, capsys):
    api, _ = _api_factory(pr_exists=False, conclusion="failure")
    with patch.object(rel, "_run", side_effect=_mock_run_dirty), \
         patch.object(rel, "_api", side_effect=api), \
         patch.object(rel.time, "sleep"), \
         patch.object(rel, "_resolve_token", return_value="ghp_x"):
        rc = rel.main(["--commit-msg", "test", "--pr-title", "add feature",
                       "--cwd", str(tmp_path), "--timeout", "10"])
    assert rc == 1
    assert "check failed" in capsys.readouterr().err


def test_main_no_wait_returns_after_pr_create(tmp_path, capsys):
    api, calls = _api_factory(pr_exists=False)
    with patch.object(rel, "_run", side_effect=_mock_run_dirty), \
         patch.object(rel, "_api", side_effect=api), \
         patch.object(rel, "_resolve_token", return_value="ghp_x"):
        rc = rel.main(["--commit-msg", "test", "--pr-title", "add feature",
                       "--cwd", str(tmp_path), "--no-wait"])
    assert rc == 0
    assert calls["poll"] == 0
    assert "not polling" in capsys.readouterr().out


def test_main_reuses_existing_pr(tmp_path, capsys):
    api, calls = _api_factory(pr_exists=True)
    with patch.object(rel, "_run", side_effect=_mock_run_dirty), \
         patch.object(rel, "_api", side_effect=api), \
         patch.object(rel.time, "sleep"), \
         patch.object(rel, "_resolve_token", return_value="ghp_x"):
        rc = rel.main(["--commit-msg", "test", "--pr-title", "add feature",
                       "--cwd", str(tmp_path), "--timeout", "10"])
    assert rc == 0
    assert calls["pr_created"] == 0
    assert "PR #7" in capsys.readouterr().out
