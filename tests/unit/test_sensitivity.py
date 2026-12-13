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


# ─────────────────────────────────────────────────────────────────────
# Progress helpers. Rule 1: where a library exists we use it (e.g.
# math.isclose as answer key); where it does not (duration formatting,
# ASCII bar), the key is derived from the module docstring spec and the
# expected value is stated explicitly per case.
# ─────────────────────────────────────────────────────────────────────

def test_fmt_duration_under_60():
    from surrogate_safety_abm.sensitivity import _fmt_duration
    assert _fmt_duration(0) == "0s"
    assert _fmt_duration(1) == "1s"
    assert _fmt_duration(45) == "45s"
    assert _fmt_duration(59) == "59s"


def test_fmt_duration_minutes():
    from surrogate_safety_abm.sensitivity import _fmt_duration
    assert _fmt_duration(60) == "1m00s"
    assert _fmt_duration(125) == "2m05s"
    assert _fmt_duration(3599) == "59m59s"


def test_fmt_duration_hours():
    from surrogate_safety_abm.sensitivity import _fmt_duration
    assert _fmt_duration(3600) == "1h00m00s"
    assert _fmt_duration(3725) == "1h02m05s"
    assert _fmt_duration(7265) == "2h01m05s"


def test_fmt_duration_none_and_negative():
    from surrogate_safety_abm.sensitivity import _fmt_duration
    assert _fmt_duration(None) == "0s"
    assert _fmt_duration(-1) == "0s"
    assert _fmt_duration(-999.5) == "0s"


def test_progress_bar_full_and_empty():
    from surrogate_safety_abm.sensitivity import _progress_bar
    assert _progress_bar(0, 10, width=10) == "░" * 10
    assert _progress_bar(10, 10, width=10) == "█" * 10
    assert _progress_bar(10, 10) == "█" * 30     # default width
    assert _progress_bar(0, 10) == "░" * 30


def test_progress_bar_partial_half():
    from surrogate_safety_abm.sensitivity import _progress_bar
    bar = _progress_bar(5, 10, width=10)
    assert bar == "█" * 5 + "░" * 5
    assert len(bar) == 10


def test_progress_bar_fixed_length():
    from surrogate_safety_abm.sensitivity import _progress_bar
    for filled, total, w in [(0, 100, 20), (1, 100, 20), (99, 100, 20),
                             (5, 20, 20), (1, 3, 40)]:
        assert len(_progress_bar(filled, total, width=w)) == w


def test_progress_bar_zero_total():
    from surrogate_safety_abm.sensitivity import _progress_bar
    assert _progress_bar(0, 0, width=10) == "░" * 10
    assert _progress_bar(5, 0, width=10) == "░" * 10


def test_progress_bar_clamps_out_of_range():
    """filled<0 → empty; filled>total → full (never negative / >width)."""
    from surrogate_safety_abm.sensitivity import _progress_bar
    assert _progress_bar(-5, 10, width=10) == "░" * 10
    assert _progress_bar(50, 10, width=10) == "█" * 10


def test_progress_invariant_holds():
    """processed == fresh + cached + failed after every bump."""
    from surrogate_safety_abm.sensitivity import _Progress
    p = _Progress(total=10)
    assert p.processed == 0
    p.bump("fresh", 1.0); assert p.processed == 1
    p.bump("cached");     assert p.processed == 2
    p.bump("failed");     assert p.processed == 3
    p.bump("fresh", 2.0); assert p.processed == 4
    assert p.fresh == 2 and p.cached == 1 and p.failed == 1


def test_progress_unknown_kind_raises():
    from surrogate_safety_abm.sensitivity import _Progress
    p = _Progress(total=10)
    with pytest.raises(ValueError, match="unknown kind"):
        p.bump("bogus")


def test_progress_pct():
    from surrogate_safety_abm.sensitivity import _Progress
    p = _Progress(total=10)
    assert p.pct() == 0.0
    p.bump("fresh", 0.1)
    assert p.pct() == 10.0
    for _ in range(9):
        p.bump("cached")
    assert p.pct() == 100.0


def test_progress_pct_zero_total():
    from surrogate_safety_abm.sensitivity import _Progress
    assert _Progress(total=0).pct() == 0.0


def test_progress_eta_no_fresh_yet():
    from surrogate_safety_abm.sensitivity import _Progress
    p = _Progress(total=10)
    assert p.eta_s() is None


def test_progress_eta_exact():
    """One fresh run at 60s, total=10 -> remaining 9 * 60 = 540s."""
    from surrogate_safety_abm.sensitivity import _Progress
    p = _Progress(total=10)
    p.bump("fresh", 60.0)
    assert p.eta_s() == 540.0


def test_progress_eta_all_cached():
    """All remaining are cached -> ETA is 0 seconds (still not None)."""
    from surrogate_safety_abm.sensitivity import _Progress
    p = _Progress(total=2)
    p.bump("fresh", 60.0)
    p.bump("cached")
    assert p.eta_s() == 0.0


def test_progress_line_disabled():
    from surrogate_safety_abm.sensitivity import _Progress
    p = _Progress(total=10, enabled=False)
    p.bump("fresh", 1.0)
    assert p.line() == ""


def test_progress_line_enabled_contains_counters():
    from surrogate_safety_abm.sensitivity import _Progress
    p = _Progress(total=3, enabled=True)
    p.bump("fresh", 30.0); p.bump("cached")
    line = p.line()
    assert "2/3" in line
    assert "fresh=1" in line
    assert "cached=1" in line
    assert "failed=0" in line
    assert "ETA(max)" in line
