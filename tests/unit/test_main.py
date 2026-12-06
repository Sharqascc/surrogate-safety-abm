"""Tests for the main dispatcher and release command."""
from __future__ import annotations

import subprocess
import sys

import pytest

from surrogate_safety_abm import main


def test_version_flag_returns_zero(capsys):
    rc = main.dispatch(["--version"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out  # some version string, unknown on editable install


def test_help_returns_zero(capsys):
    rc = main.dispatch(["--help"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "simulate" in out and "release" in out


def test_unknown_command_returns_two(capsys):
    rc = main.dispatch(["not-a-command"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "unknown command" in err


def test_registry_contains_all_commands():
    for name in ("setup", "doctor", "simulate", "metrics", "release"):
        assert name in main._COMMANDS


def test_lazy_import_doctor_survives_missing_numpy():
    """doctor must run when numpy is unavailable — the whole point of lazy imports.

    We don't try to simulate numpy-missing in a subprocess here (that's what
    the manual proof did). Instead, we assert that the top of main.py contains
    no eager import of cli / metrics_cli / release at module scope.
    """
    src = subprocess.run(
        [sys.executable, "-c",
         "import inspect, surrogate_safety_abm.main as m; "
         "print(inspect.getsource(m))"],
        capture_output=True, text=True).stdout
    head = src.split("def _version", 1)[0]
    for bad in ("import cli", "import metrics_cli", "import release"):
        assert bad not in head, f"eager import found at module scope: {bad}"


def test_release_help(capsys):
    """argparse --help raises SystemExit(0); assert on the exit code, not the return."""
    with pytest.raises(SystemExit) as exc_info:
        main.dispatch(["release", "--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "--commit-msg" in out
    assert "--dry-run" in out
