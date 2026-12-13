"""Tests for sensitivity aggregation.

Rule 1: three-leg verification. The aggregator itself is the thing under
test, so we verify it against independent re-derivations and stdlib.
Rule 3: edge cases — n=0, n=1, all-equal, binary-exact, saboteur leg.
"""
from __future__ import annotations

import math
import statistics

import pytest


def test_parse_seeds_range_and_list():
    from surrogate_safety_abm.sensitivity import _parse_seeds
    assert _parse_seeds("1-3,5,42") == [1, 2, 3, 5, 42]


def test_parse_seeds_dedupes_and_sorts():
    from surrogate_safety_abm.sensitivity import _parse_seeds
    assert _parse_seeds("5,1-3,2,42") == [1, 2, 3, 5, 42]


def test_parse_seeds_reversed_raises():
    from surrogate_safety_abm.sensitivity import _parse_seeds
    with pytest.raises(ValueError, match="lo > hi"):
        _parse_seeds("10-1")


def test_parse_seeds_empty_raises():
    from surrogate_safety_abm.sensitivity import _parse_seeds
    with pytest.raises(ValueError):
        _parse_seeds("")


def test_aggregate_known_values():
    """[1,2,3,4,5] -> mean=3, sample stdev=sqrt(2.5)."""
    from surrogate_safety_abm.sensitivity import _aggregate_three_legs
    r = _aggregate_three_legs([1.0, 2.0, 3.0, 4.0, 5.0])
    assert r["n"] == 5
    assert math.isclose(r["mean"], 3.0, abs_tol=1e-12)
    assert math.isclose(r["stdev"], math.sqrt(2.5), abs_tol=1e-12)
    assert r["min"] == 1.0 and r["max"] == 5.0


def test_aggregate_against_stdlib():
    from surrogate_safety_abm.sensitivity import _aggregate_three_legs
    vals = [0.5, 1.5, 2.25, 3.75, 4.0, 2.5, 1.0]
    r = _aggregate_three_legs(vals)
    assert math.isclose(r["mean"], statistics.mean(vals), abs_tol=1e-12)
    assert math.isclose(r["stdev"], statistics.stdev(vals), abs_tol=1e-12)


def test_aggregate_single_value():
    from surrogate_safety_abm.sensitivity import _aggregate_three_legs
    r = _aggregate_three_legs([7.5])
    assert r["mean"] == 7.5
    assert r["stdev"] is None
    assert r["min"] == 7.5 and r["max"] == 7.5


def test_aggregate_empty():
    from surrogate_safety_abm.sensitivity import _aggregate_three_legs
    r = _aggregate_three_legs([])
    assert r["n"] == 0
    assert r["mean"] is None and r["stdev"] is None


def test_aggregate_all_equal():
    from surrogate_safety_abm.sensitivity import _aggregate_three_legs
    r = _aggregate_three_legs([2.5, 2.5, 2.5, 2.5])
    assert r["mean"] == 2.5
    assert r["stdev"] == 0.0


def test_aggregate_binary_exact():
    """[0.25, 0.75] -> mean=0.5, stdev=sqrt(0.125)."""
    from surrogate_safety_abm.sensitivity import _aggregate_three_legs
    r = _aggregate_three_legs([0.25, 0.75])
    assert math.isclose(r["mean"], 0.5, abs_tol=1e-15)
    assert math.isclose(r["stdev"], math.sqrt(0.125), abs_tol=1e-12)


def test_aggregate_leg_disagreement_raises(monkeypatch):
    """Sabotage leg 1 -> RuntimeError. Never silently pick a leg."""
    from surrogate_safety_abm import sensitivity
    orig = statistics.mean
    monkeypatch.setattr(statistics, "mean", lambda v: orig(v) + 1.0)
    with pytest.raises(RuntimeError, match="disagree"):
        sensitivity._aggregate_three_legs([1.0, 2.0, 3.0])


def test_registered_in_main_commands():
    from surrogate_safety_abm import main as main_mod
    assert "sensitivity" in main_mod._COMMANDS


def test_main_help(capsys):
    from surrogate_safety_abm import sensitivity
    with pytest.raises(SystemExit) as e:
        sensitivity.main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--seeds", "--sites", "--arrivals-per-hour",
                 "--out", "--paper-seed"):
        assert flag in out


def test_main_sites_rates_mismatch(capsys):
    from surrogate_safety_abm import sensitivity
    rc = sensitivity.main([
        "--city", "vadodara",
        "--sites", "qismat_chowck", "Akota_garden",
        "--arrivals-per-hour", "3556",
        "--out", "/tmp/nonexistent_sens_test",
    ])
    assert rc == 1
    assert "equal length" in capsys.readouterr().err
