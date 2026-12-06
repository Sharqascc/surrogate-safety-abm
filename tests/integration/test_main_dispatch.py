"""Integration tests for surrogate_safety_abm.main — dispatch routing.

These are the "everything through main.py" tests. They prove:
  - dispatch() routes each subcommand to the right handler
  - unknown commands return 2
  - --no-install is stripped anywhere in argv and propagated to ensure_environment
  - cli.main / metrics_cli.main are only reachable via dispatch
  - no other module defines a __main__ guard (single-entry invariant)
  - end-to-end `simulate --dry-run` works
"""
from __future__ import annotations

import inspect
import sys

import pytest

from surrogate_safety_abm import bootstrap, cli, main, metrics_cli


# ---------------- basic usage paths ----------------

def test_dispatch_empty_prints_usage(capsys):
    rc = main.dispatch([])
    assert rc == 0
    out = capsys.readouterr().out
    assert "usage: surrogate-safety" in out
    assert "simulate" in out and "metrics" in out


def test_dispatch_help_short(capsys):
    assert main.dispatch(["-h"]) == 0
    assert "usage:" in capsys.readouterr().out


def test_dispatch_help_long(capsys):
    assert main.dispatch(["--help"]) == 0
    assert "usage:" in capsys.readouterr().out


def test_dispatch_help_word(capsys):
    assert main.dispatch(["help"]) == 0
    assert "usage:" in capsys.readouterr().out


def test_dispatch_unknown_command(capsys):
    rc = main.dispatch(["--bogus"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "unknown command" in err
    assert "usage:" in err


# ---------------- setup / doctor ----------------

def test_dispatch_setup_calls_install(monkeypatch):
    captured = {}
    def fake_install(dev=True):
        captured["dev"] = dev
        return 7
    monkeypatch.setattr(bootstrap, "install_deps", fake_install)
    assert main.dispatch(["setup"]) == 7
    assert captured["dev"] is True


def test_dispatch_doctor_calls_report(monkeypatch):
    called = {"n": 0}
    def fake_report(report=None):
        called["n"] += 1
        return 0
    monkeypatch.setattr(bootstrap, "print_doctor_report", fake_report)
    assert main.dispatch(["doctor"]) == 0
    assert called["n"] == 1


# ---------------- simulate routing ----------------

def test_dispatch_simulate_passes_rest_to_cli(monkeypatch):
    monkeypatch.setattr(bootstrap, "ensure_environment", lambda no_install=False: 0)
    captured = {}
    def fake_cli(rest):
        captured["rest"] = rest
        return 0
    monkeypatch.setattr(cli, "main", fake_cli)
    assert main.dispatch(["simulate", "--city", "surat", "--duration", "1"]) == 0
    assert captured["rest"] == ["--city", "surat", "--duration", "1"]


def test_dispatch_simulate_env_fail_short_circuits(monkeypatch):
    monkeypatch.setattr(bootstrap, "ensure_environment", lambda no_install=False: 3)
    called = {"cli": False}
    monkeypatch.setattr(cli, "main", lambda rest: called.__setitem__("cli", True) or 0)
    assert main.dispatch(["simulate"]) == 3
    assert called["cli"] is False


# ---------------- metrics routing ----------------

def test_dispatch_metrics_passes_rest_to_metrics_cli(monkeypatch):
    monkeypatch.setattr(bootstrap, "ensure_environment", lambda no_install=False: 0)
    captured = {}
    def fake_metrics(rest):
        captured["rest"] = rest
        return 0
    monkeypatch.setattr(metrics_cli, "main", fake_metrics)
    assert main.dispatch(["metrics", "--observed", "a.csv"]) == 0
    assert captured["rest"] == ["--observed", "a.csv"]


def test_dispatch_metrics_env_fail_short_circuits(monkeypatch):
    monkeypatch.setattr(bootstrap, "ensure_environment", lambda no_install=False: 4)
    called = {"m": False}
    monkeypatch.setattr(metrics_cli, "main",
                        lambda rest: called.__setitem__("m", True) or 0)
    assert main.dispatch(["metrics"]) == 4
    assert called["m"] is False


# ---------------- --no-install handling ----------------

def test_no_install_stripped_before_subcommand(monkeypatch):
    captured = {}
    monkeypatch.setattr(bootstrap, "ensure_environment",
                        lambda no_install=False: captured.__setitem__("ni", no_install) or 0)
    monkeypatch.setattr(cli, "main", lambda rest: captured.__setitem__("rest", rest) or 0)
    main.dispatch(["--no-install", "simulate", "--dry-run"])
    assert captured["ni"] is True
    assert "--no-install" not in captured["rest"]


def test_no_install_stripped_after_subcommand(monkeypatch):
    captured = {}
    monkeypatch.setattr(bootstrap, "ensure_environment",
                        lambda no_install=False: captured.__setitem__("ni", no_install) or 0)
    monkeypatch.setattr(cli, "main", lambda rest: captured.__setitem__("rest", rest) or 0)
    main.dispatch(["simulate", "--no-install", "--dry-run"])
    assert captured["ni"] is True
    assert "--no-install" not in captured["rest"]


def test_no_install_propagated_to_ensure(monkeypatch):
    captured = {}
    monkeypatch.setattr(bootstrap, "ensure_environment",
                        lambda no_install=False: captured.__setitem__("ni", no_install) or 0)
    monkeypatch.setattr(cli, "main", lambda rest: 0)
    main.dispatch(["simulate", "--no-install"])
    assert captured["ni"] is True


# ---------------- main() shim + single-entry invariant ----------------

def test_main_calls_dispatch_with_sys_argv(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["surrogate-safety", "doctor"])
    called = {"n": 0}
    monkeypatch.setattr(bootstrap, "print_doctor_report",
                        lambda report=None: called.__setitem__("n", called["n"] + 1) or 0)
    assert main.main() == 0
    assert called["n"] == 1


def test_main_module_calls_both_handlers():
    """Guard: main.py must delegate to the sub-CLIs.

    Previously both calls lived in `dispatch`'s source. After the registry
    refactor they live in their respective handlers, so inspect those.
    Behaviour is separately covered by the mocking tests above.
    """
    assert "cli.main(" in inspect.getsource(main._cmd_simulate)
    assert "metrics_cli.main(" in inspect.getsource(main._cmd_metrics)


def test_only_main_has_main_guard():
    for name, mod in [("cli", cli), ("metrics_cli", metrics_cli),
                      ("bootstrap", bootstrap)]:
        src = inspect.getsource(mod)
        assert 'if __name__ == "__main__"' not in src, \
            f"{name}.py has a __main__ guard — should route through main.py only"


# ---------------- end-to-end (real, fast: --dry-run) ----------------

def test_e2e_simulate_dry_run_returns_0(capsys):
    rc = main.dispatch(["simulate", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0, f"dry-run failed; stderr was likely in stdout: {out!r}"
    assert "city:" in out
    assert "agents:" in out
    assert "duration:" in out
