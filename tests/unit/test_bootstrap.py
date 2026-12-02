"""Unit tests for bootstrap.py."""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
import time

from surrogate_safety_abm import bootstrap


def _fake_version_factory(present):
    def _version(name):
        if name in present:
            return "1.0.0"
        raise importlib.metadata.PackageNotFoundError(name)

    return _version


def test_check_environment_ok_when_all_present(monkeypatch):
    all_names = set(bootstrap._RUNTIME_DEPS) | set(bootstrap._DEV_DEPS)
    monkeypatch.setattr(importlib.metadata, "version", _fake_version_factory(all_names))
    rep = bootstrap.check_environment()
    assert rep.python_ok is True
    assert rep.ok is True
    assert rep.missing_runtime == []
    assert rep.missing_dev == []


def test_check_environment_reports_missing_runtime(monkeypatch):
    present = set(bootstrap._DEV_DEPS) | {
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
        "seaborn",
        "pydantic",
    }
    monkeypatch.setattr(importlib.metadata, "version", _fake_version_factory(present))
    rep = bootstrap.check_environment()
    assert rep.ok is False
    assert "networkx" in rep.missing_runtime


def test_check_environment_reports_missing_dev(monkeypatch):
    present = set(bootstrap._RUNTIME_DEPS) | {"pytest"}
    monkeypatch.setattr(importlib.metadata, "version", _fake_version_factory(present))
    rep = bootstrap.check_environment()
    assert rep.ok is True
    assert set(rep.missing_dev) == {"hypothesis", "mypy", "ruff"}










def test_install_deps_invokes_pip(monkeypatch, tmp_path):
    captured = {}

    def _fake_run(cmd, check=False):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, returncode=0)

    monkeypatch.setattr(bootstrap.subprocess, "run", _fake_run)
    rc = bootstrap.install_deps(dev=True)
    assert rc == 0
    assert "-m" in captured["cmd"]
    assert "pip" in captured["cmd"]
    assert "install" in captured["cmd"]
    assert "[dev]" in captured["cmd"][-1]


def test_print_doctor_report_ok_returns_zero(monkeypatch):
    all_names = set(bootstrap._RUNTIME_DEPS) | set(bootstrap._DEV_DEPS)
    monkeypatch.setattr(importlib.metadata, "version", _fake_version_factory(all_names))
    assert bootstrap.print_doctor_report() == 0


def test_ensure_environment_no_install_when_broken(monkeypatch):
    present = set(bootstrap._DEV_DEPS)
    monkeypatch.setattr(importlib.metadata, "version", _fake_version_factory(present))
    install_called = {"value": False}

    def _fake_install(dev=True):
        install_called["value"] = True
        return 0

    monkeypatch.setattr(bootstrap, "install_deps", _fake_install)
    rc = bootstrap.ensure_environment(no_install=True)
    assert rc == 1
    assert install_called["value"] is False


def test_ensure_environment_installs_when_allowed(monkeypatch):
    state = {"phase": "broken"}
    calls = {"count": 0}

    def _fake_check():
        calls["count"] += 1
        if state["phase"] == "broken":
            return bootstrap.EnvironmentReport(
                python_ok=True, python_version="3.11.0", missing_runtime=["numpy"], missing_dev=[]
            )
        return bootstrap.EnvironmentReport(
            python_ok=True, python_version="3.11.0", missing_runtime=[], missing_dev=[]
        )

    def _fake_install(dev=True):
        state["phase"] = "ok"
        return 0

    monkeypatch.setattr(bootstrap, "check_environment", _fake_check)
    monkeypatch.setattr(bootstrap, "install_deps", _fake_install)
    rc = bootstrap.ensure_environment(no_install=False)
    assert rc == 0
    assert calls["count"] >= 2


"""Tests for surrogate_safety_abm.bootstrap (3-way verified).

V1 = direct behavioral assertions
V2 = monkeypatched environments (present / missing / install fails)
V3 = mutations (separately audited)
"""

from types import SimpleNamespace

import pytest

from surrogate_safety_abm import bootstrap
from surrogate_safety_abm.bootstrap import (
    EnvironmentReport,
    check_environment,
    ensure_environment,
    install_deps,
    print_doctor_report,
    repo_root,
)


# ---------------- _installed_version ----------------

def test_installed_version_present(monkeypatch):
    monkeypatch.setattr("importlib.metadata.version", lambda name: "1.2.3")
    assert bootstrap._installed_version("numpy") == "1.2.3"


def test_installed_version_missing(monkeypatch):
    from importlib.metadata import PackageNotFoundError
    def fake(name):
        raise PackageNotFoundError(name)
    monkeypatch.setattr("importlib.metadata.version", fake)
    assert bootstrap._installed_version("nonexistent-pkg") is None


# ---------------- _check_python ----------------

def test_check_python_returns_tuple():
    ok, ver = bootstrap._check_python()
    assert isinstance(ok, bool)
    assert ver.count(".") == 2  # major.minor.micro


# ---------------- check_environment ----------------

def test_check_environment_all_present(monkeypatch):
    monkeypatch.setattr(bootstrap, "_installed_version", lambda name: "1.0.0")
    rep = check_environment()
    assert rep.missing_runtime == []
    assert rep.missing_dev == []
    assert "numpy" in rep.versions
    assert rep.ok is True


def test_check_environment_missing_runtime(monkeypatch):
    def fake(name):
        return None if name == "numpy" else "1.0.0"
    monkeypatch.setattr(bootstrap, "_installed_version", fake)
    rep = check_environment()
    assert "numpy" in rep.missing_runtime
    assert rep.ok is False


# ---------------- EnvironmentReport.ok ----------------

def test_ok_property_requires_runtime():
    good = EnvironmentReport(python_ok=True, python_version="3.13.0")
    assert good.ok is True
    bad = EnvironmentReport(python_ok=True, python_version="3.13.0",
                            missing_runtime=["numpy"])
    assert bad.ok is False
    old_py = EnvironmentReport(python_ok=False, python_version="3.10.0")
    assert old_py.ok is False


# ---------------- repo_root ----------------

def test_repo_root_finds_pyproject():
    root = repo_root()
    assert (root / "pyproject.toml").exists()


# ---------------- install_deps ----------------

def test_install_deps_success(monkeypatch, capsys):
    monkeypatch.setattr("subprocess.run",
                        lambda *a, **k: SimpleNamespace(returncode=0))
    rc = install_deps(dev=True)
    assert rc == 0
    out = capsys.readouterr().out
    assert "Installing" in out
    assert "Install complete" in out


def test_install_deps_failure(monkeypatch, capsys):
    monkeypatch.setattr("subprocess.run",
                        lambda *a, **k: SimpleNamespace(returncode=42))
    rc = install_deps(dev=True)
    assert rc == 42
    err = capsys.readouterr().err
    assert "Install failed with exit code 42" in err


# ---------------- ensure_environment ----------------

def _broken():
    return EnvironmentReport(python_ok=True, python_version="3.13.0",
                             missing_runtime=["numpy"])


def _ready():
    return EnvironmentReport(python_ok=True, python_version="3.13.0")


def test_ensure_environment_ok(monkeypatch):
    monkeypatch.setattr(bootstrap, "check_environment", _ready)
    assert ensure_environment() == 0


def test_ensure_environment_no_install(monkeypatch, capsys):
    monkeypatch.setattr(bootstrap, "check_environment", _broken)
    monkeypatch.setattr(bootstrap, "print_doctor_report", lambda report=None: 1)
    rc = ensure_environment(no_install=True)
    assert rc == 1
    err = capsys.readouterr().err
    assert "surrogate-safety setup" in err


def test_ensure_environment_installs(monkeypatch):
    calls = {"n": 0}
    def fake_check():
        calls["n"] += 1
        return _broken() if calls["n"] == 1 else _ready()
    monkeypatch.setattr(bootstrap, "check_environment", fake_check)
    monkeypatch.setattr(bootstrap, "install_deps", lambda dev=True: 0)
    assert ensure_environment() == 0
    assert calls["n"] == 2


def test_ensure_environment_install_fails(monkeypatch):
    monkeypatch.setattr(bootstrap, "check_environment", _broken)
    monkeypatch.setattr(bootstrap, "install_deps", lambda dev=True: 42)
    assert ensure_environment() == 42


def test_ensure_environment_install_ok_but_still_broken(monkeypatch):
    monkeypatch.setattr(bootstrap, "check_environment", _broken)
    monkeypatch.setattr(bootstrap, "install_deps", lambda dev=True: 0)
    assert ensure_environment() == 1


# ---------------- print_doctor_report ----------------

def test_print_doctor_report_ready(capsys):
    rc = print_doctor_report(EnvironmentReport(python_ok=True, python_version="3.13.0"))
    out = capsys.readouterr().out
    assert rc == 0
    assert "Environment: READY" in out


def test_print_doctor_report_dev_missing(capsys):
    rep = EnvironmentReport(python_ok=True, python_version="3.13.0",
                            missing_dev=["pytest"])
    rc = print_doctor_report(rep)
    out = capsys.readouterr().out
    assert rc == 0
    assert "dev dep(s) missing" in out


def test_print_doctor_report_runtime_missing(capsys):
    rc = print_doctor_report(_broken())
    out = capsys.readouterr().out
    assert rc == 1
    assert "NOT READY" in out

def test_repo_root_fallback_when_no_pyproject_anywhere(monkeypatch):
    """Cover line 79 fallback: no ancestor has pyproject.toml."""
    from pathlib import Path as _P
    real_exists = _P.exists
    def fake_exists(self):
        if self.name == "pyproject.toml":
            return False
        return real_exists(self)
    monkeypatch.setattr(_P, "exists", fake_exists)
    root = repo_root()
    assert root.name == "surrogate_safety_abm"
    assert (root / "bootstrap.py").exists()
