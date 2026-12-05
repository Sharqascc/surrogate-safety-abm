"""Three-way validation for ssm: compute_ttc, compute_pet, compute_drac.

SCOPE
-----
TTC, PET and DRAC are *definitional formulas* in surrogate-safety analysis
(Hayward 1972; Archer 2005; Cooper 1976). There is no external library or
statistical package that serves as an independent oracle for the physical
definitions themselves.

These tests DO verify
    The implementation computes the documented formula correctly, by
    comparing against two independently-coded computations:

      compute_ttc:  leg 2 = scipy.optimize.brentq on (gap - v*t) = 0
                    leg 3 = fractions.Fraction exact rational
      compute_pet:  leg 2 = integer-millisecond conversion
                    leg 3 = fractions.Fraction exact rational
      compute_drac: leg 2 = algebraically reordered (0.5 * v * (v/gap))
                    leg 3 = fractions.Fraction exact rational

    Agreement catches: sign errors, unit errors, operand order, formula
    typos, floating-point structure bugs.

These tests DO NOT verify
    The scientific validity of TTC/PET/DRAC as safety metrics. That
    requires comparison with observed traffic data (see Pawar 2022).
    An earlier version of this file labelled hand-typed values as
    "published_table" — there is no such table. Removed.

The earlier impl-tautology (leg 2 = gap/rel_speed, identical to the impl)
violated protocol rule 2 and has been replaced.
"""
from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass
from fractions import Fraction

import pytest
from scipy import optimize

from surrogate_safety_abm.ssm.drac import compute_drac
from surrogate_safety_abm.ssm.pet  import compute_pet
from surrogate_safety_abm.ssm.ttc  import compute_ttc
from tests._three_way import assert_three_way_agree


def _num_field(result):
    if is_dataclass(result):
        d = asdict(result)
    elif isinstance(result, dict):
        d = result
    elif isinstance(result, (int, float)) and not isinstance(result, bool):
        return float(result)
    else:
        raise TypeError(f"cannot extract numeric from {type(result).__name__}")
    for key in ("ttc_seconds", "pet_seconds", "drac_ms2"):
        v = d.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    raise ValueError(f"no primary field in {d}")


def _ttc_brentq(gap, v):
    upper = 2.0 * gap / v + 1.0
    return float(optimize.brentq(lambda t: gap - v * t, 0.0, upper))


def _ttc_exact(gap, v):
    return float(Fraction(gap) / Fraction(v))


def _pet_ms(exit_t, entry_t):
    return (round(entry_t * 1000) - round(exit_t * 1000)) / 1000.0


def _pet_exact(exit_t, entry_t):
    return float(Fraction(entry_t) - Fraction(exit_t))


def _drac_alt(gap, v):
    return 0.5 * v * (v / gap)


def _drac_exact(gap, v):
    return float(Fraction(v) ** 2 / (2 * Fraction(gap)))


@pytest.mark.three_way
@pytest.mark.parametrize("gap,v", [
    (10.0, 5.0), (20.0, 4.0), (100.0, 10.0), (5.0, 2.0), (2.5, 0.5),
])
def test_compute_ttc_three_way(gap, v):
    assert_three_way_agree(
        _num_field(compute_ttc(gap, v)),
        _ttc_brentq(gap, v),
        _ttc_exact(gap, v),
        rtol=1e-9, atol=1e-12,
        labels=("compute_ttc", "brentq_root_finding", "exact_rational"))


@pytest.mark.three_way
@pytest.mark.parametrize("exit_t,entry_t", [
    (10.0, 12.0), (5.0, 5.5), (100.0, 103.0), (0.0, 1.0),
])
def test_compute_pet_three_way(exit_t, entry_t):
    assert_three_way_agree(
        _num_field(compute_pet(exit_t, entry_t)),
        _pet_ms(exit_t, entry_t),
        _pet_exact(exit_t, entry_t),
        rtol=1e-9, atol=1e-12,
        labels=("compute_pet", "integer_milliseconds", "exact_rational"))


@pytest.mark.three_way
@pytest.mark.parametrize("gap,v,thr", [
    (10.0, 5.0,  3.0), (20.0, 10.0, 3.0),
    (5.0,  3.0,  3.0), (2.0,  5.0,  3.0), (1.0, 0.5, 3.0),
])
def test_compute_drac_three_way(gap, v, thr):
    assert_three_way_agree(
        _num_field(compute_drac(gap, v, thr)),
        _drac_alt(gap, v),
        _drac_exact(gap, v),
        rtol=1e-9, atol=1e-12,
        labels=("compute_drac", "algebraic_reorder", "exact_rational"))
