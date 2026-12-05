"""Boundary and error-handling tests for ssm metrics.

NOT three-way — for edge cases the expected result is either a documented
constant (0.0), a sentinel (inf), or an exception. Each assertion is against
the documented behaviour in the module docstring, not a computed oracle.
"""
import math

import pytest

from surrogate_safety_abm.ssm.drac import compute_drac
from surrogate_safety_abm.ssm.pet  import compute_pet
from surrogate_safety_abm.ssm.ttc  import compute_ttc


# ── TTC ──────────────────────────────────────────────────────────────────

def test_ttc_zero_gap_is_immediate_conflict():
    r = compute_ttc(0.0, 5.0)
    assert r.ttc_seconds == 0.0
    assert r.is_converging is True


def test_ttc_negative_gap_raises():
    with pytest.raises(ValueError, match="gap must be non-negative"):
        compute_ttc(-1.0, 5.0)


@pytest.mark.parametrize("v", [0.0, -1.0, -5.0])
def test_ttc_non_positive_speed_is_infinite(v):
    r = compute_ttc(10.0, v)
    assert math.isinf(r.ttc_seconds)
    assert r.is_converging is False


# ── DRAC ─────────────────────────────────────────────────────────────────

def test_drac_zero_gap_is_infinite_critical():
    r = compute_drac(0.0, 5.0, 3.0)
    assert math.isinf(r.drac_ms2)
    assert r.is_critical is True


def test_drac_negative_gap_raises():
    with pytest.raises(ValueError, match="gap must be non-negative"):
        compute_drac(-1.0, 5.0)


def test_drac_non_positive_threshold_raises():
    with pytest.raises(ValueError, match="critical_threshold_ms2 must be positive"):
        compute_drac(10.0, 5.0, 0.0)


@pytest.mark.parametrize("v", [0.0, -1.0, -5.0])
def test_drac_non_positive_speed_is_zero_safe(v):
    r = compute_drac(10.0, v, 3.0)
    assert r.drac_ms2 == 0.0
    assert r.is_critical is False


def test_drac_exact_threshold_is_critical():
    """DRAC exactly at threshold must be critical (>= not >).

    Fixture chosen so DRAC is binary-exact 3.0: v=3.0, gap=1.5
    -> 9.0 / 3.0 = 3.0 (all values exactly representable in IEEE-754).
    The previous fixture used math.sqrt(6.0), whose square in float is
    5.999999999999999, NOT 6.0, so DRAC came out as 2.9999999999999996.
    That was a test bug, not an implementation bug.
    """
    r = compute_drac(1.5, 3.0, 3.0)
    assert r.drac_ms2 == 3.0, f"fixture must yield exactly 3.0, got {r.drac_ms2!r}"
    assert r.is_critical is True


def test_drac_safely_above_threshold_is_critical():
    r = compute_drac(1.0, 3.0, 3.0)   # DRAC = 9.0/2.0 = 4.5
    assert r.drac_ms2 == 4.5
    assert r.is_critical is True


def test_drac_safely_below_threshold_is_not_critical():
    r = compute_drac(1.0, 2.0, 3.0)   # DRAC = 4.0/2.0 = 2.0
    assert r.drac_ms2 == 2.0
    assert r.is_critical is False


# ── PET ──────────────────────────────────────────────────────────────────

def test_pet_overlap_clamped_to_zero():
    r = compute_pet(10.0, 5.0)   # second enters before first exits
    assert r.pet_seconds == 0.0
    assert r.is_collision is True


def test_pet_simultaneous_is_collision():
    r = compute_pet(5.0, 5.0)
    assert r.pet_seconds == 0.0
    assert r.is_collision is True


@pytest.mark.parametrize("bad_t", [-1e-9, -1.0, -100.0])
def test_pet_negative_first_exit_raises(bad_t):
    with pytest.raises(ValueError, match="first_exit_time must be non-negative"):
        compute_pet(bad_t, 5.0)


@pytest.mark.parametrize("bad_t", [-1e-9, -1.0, -100.0])
def test_pet_negative_second_entry_raises(bad_t):
    with pytest.raises(ValueError, match="second_entry_time must be non-negative"):
        compute_pet(5.0, bad_t)
