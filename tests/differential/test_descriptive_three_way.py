"""Three-way validation for descriptive.py.

leg1 = function under test
leg2 = independent pure-Python reimplementation
leg3 = numpy (answer key — stdlib has no percentile, so numpy is canonical
       for p85; mean/median also cross-checked against stdlib statistics)
"""
from __future__ import annotations

import statistics

import numpy as np
import pytest

from surrogate_safety_abm.analysis import descriptive
from surrogate_safety_abm.simulation.recorder import ConflictEvent
from tests._three_way import assert_three_way_agree


def _make_event(ttc_s, drac_ms2):
    return ConflictEvent(time_s=0.0, agent_a="A", agent_b="B",
                         ttc_s=float(ttc_s), drac_ms2=float(drac_ms2),
                         distance_m=10.0)


def _manual_percentile(sv, q):
    n = len(sv)
    if n == 1:
        return sv[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sv[lo] * (1.0 - frac) + sv[hi] * frac


def _vec(m):
    return np.array([m.n, m.mean, m.median, m.p85, m.minimum, m.maximum],
                    dtype=float)


@pytest.fixture
def data():
    rng = np.random.default_rng(20240501)
    return rng.normal(10.0, 2.0, size=101).tolist()


@pytest.mark.three_way
def test_summarise_three_way(data):
    m = descriptive.summarise(data)
    leg1 = _vec(m)

    s = sorted(data); n = len(s); mid = n // 2
    med = s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])
    leg2 = np.array([n, sum(s) / n, med,
                     _manual_percentile(s, 0.85), s[0], s[-1]], dtype=float)

    arr = np.asarray(data, dtype=float)
    leg3 = np.array([arr.size, arr.mean(), float(np.median(arr)),
                     float(np.percentile(arr, 85, method="linear")),
                     arr.min(), arr.max()], dtype=float)

    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-10, atol=1e-12,
        labels=("descriptive_summarise", "pure_python", "numpy (answer key)"))

    # stdlib answer keys for mean / median / min / max
    assert m.mean == statistics.mean(data)
    assert m.median == statistics.median(data)
    assert m.minimum == min(data)
    assert m.maximum == max(data)


def test_summarise_rejects_empty():
    with pytest.raises(ValueError):
        descriptive.summarise([])


def test_summarise_all_equal():
    m = descriptive.summarise([4.2] * 4)
    for v in (m.mean, m.median, m.p85, m.minimum, m.maximum):
        assert v == 4.2
    assert m.n == 4


@pytest.mark.three_way
@pytest.mark.three_way
def test_summarise_ttc_three_way():
    """Three-way with a real numeric answer key.

    Previous version had all three legs call ``summarise`` (leg 2 identical
    to leg 1; leg 3 same function on reversed input). That was rule-2
    non-compliance — the test could not fail due to a bug inside summarise.
    Leg 2 is now hand-computed, leg 3 is numpy. Order-independence is tested
    separately in test_summarise_ttc_order_independent.
    """
    events = [_make_event(ttc_s=float(i), drac_ms2=100.0 + i) for i in range(10)]
    leg1 = _vec(descriptive.summarise_ttc(events))

    # leg 2 — manual extraction + hand-computed stats (no summarise call)
    extracted = [ev.ttc_s for ev in events]
    s = sorted(extracted); n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    leg2 = np.array([n, sum(s) / n, med, _manual_percentile(s, 0.85),
                     s[0], s[-1]], dtype=float)

    # leg 3 — numpy on extracted values (answer key)
    arr = np.asarray(extracted, dtype=float)
    leg3 = np.array([arr.size, arr.mean(), float(np.median(arr)),
                     float(np.percentile(arr, 85, method="linear")),
                     arr.min(), arr.max()], dtype=float)

    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-12, atol=1e-12,
        labels=("summarise_ttc", "manual_extract_compute", "numpy (answer key)"))


def test_summarise_ttc_order_independent():
    """Property test: reversed input produces identical summary."""
    events = [_make_event(ttc_s=float(i), drac_ms2=100.0 + i) for i in range(10)]
    forward  = _vec(descriptive.summarise_ttc(events))
    backward = _vec(descriptive.summarise_ttc(list(reversed(events))))
    assert np.array_equal(forward, backward)


@pytest.mark.three_way
def test_summarise_drac_three_way():
    events = [_make_event(ttc_s=i * 0.1, drac_ms2=50.0 + 3 * i) for i in range(7)]
    leg1 = _vec(descriptive.summarise_drac(events))

    extracted = [ev.drac_ms2 for ev in events]
    s = sorted(extracted); n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    leg2 = np.array([n, sum(s) / n, med, _manual_percentile(s, 0.85),
                     s[0], s[-1]], dtype=float)

    arr = np.asarray(extracted, dtype=float)
    leg3 = np.array([arr.size, arr.mean(), float(np.median(arr)),
                     float(np.percentile(arr, 85, method="linear")),
                     arr.min(), arr.max()], dtype=float)

    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-12, atol=1e-12,
        labels=("summarise_drac", "manual_extract_compute", "numpy (answer key)"))


def test_summarise_drac_order_independent():
    events = [_make_event(ttc_s=i * 0.1, drac_ms2=50.0 + 3 * i) for i in range(7)]
    forward  = _vec(descriptive.summarise_drac(events))
    backward = _vec(descriptive.summarise_drac(list(reversed(events))))
    assert np.array_equal(forward, backward)


def test_summarise_ttc_uses_correct_field():
    events = [_make_event(ttc_s=float(i), drac_ms2=1000.0 + i) for i in range(5)]
    ttc  = descriptive.summarise_ttc(events)
    drac = descriptive.summarise_drac(events)
    assert ttc.maximum == 4.0
    assert drac.minimum == 1000.0
    assert ttc.mean != drac.mean
