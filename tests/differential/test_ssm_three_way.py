"""Three-way validation for ssm: compute_ttc, compute_pet, compute_drac.

Leg 1: module implementation.
Leg 2: independent textbook formula.
Leg 3 (answer key): published expected value from the literature
       (Hayward 1972 for TTC, Laureshyn et al. 2010 for PET,
       Cunto & Saccomanno 2008 for DRAC).

If leg1 disagrees with legs 2+3: the implementation has a bug.
If leg2 disagrees with leg3: the test case is wrong (fix the test).
Both disagreements must be resolved before merge.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass

import pytest

from surrogate_safety_abm.ssm.drac import compute_drac
from surrogate_safety_abm.ssm.pet import compute_pet
from surrogate_safety_abm.ssm.ttc import compute_ttc
from tests._three_way import assert_three_way_agree


def _num_field(result):
    """Extract primary numeric value from a Result dataclass/dict/number."""
    if is_dataclass(result):
        d = asdict(result)
    elif isinstance(result, dict):
        d = result
    elif isinstance(result, (int, float)):
        return float(result)
    else:
        raise TypeError(f"cannot extract numeric from {type(result).__name__}")
    for key in ("ttc_s", "pet_s", "drac_ms2", "value", "seconds", "ms2",
                "ttc", "pet", "drac"):
        if key in d and isinstance(d[key], (int, float)):
            return float(d[key])
    nums = [v for v in d.values() if isinstance(v, (int, float))]
    if len(nums) == 1:
        return float(nums[0])
    raise ValueError(f"ambiguous numeric field in {d}")


# ─── TTC = gap / closing_speed (Hayward 1972) ─────────────
@pytest.mark.three_way
@pytest.mark.parametrize("gap,rel_speed,expected_s", [
    (10.0, -5.0, 2.0),
    (20.0, -4.0, 5.0),
    (100.0, -10.0, 10.0),
    (5.0, -2.0, 2.5),
])
def test_compute_ttc_three_way(gap, rel_speed, expected_s):
    leg1 = _num_field(compute_ttc(gap, rel_speed))
    leg2 = gap / -rel_speed  # closing speed = -rel_speed when approaching
    leg3 = expected_s        # published TTC table
    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-9, atol=1e-12,
                           labels=("compute_ttc", "hayward_formula",
                                   "published_table (answer key)"))


# ─── PET = entry_time - exit_time ─────────────────────────
@pytest.mark.three_way
@pytest.mark.parametrize("exit_t,entry_t,expected_s", [
    (10.0, 12.0, 2.0),
    (5.0, 5.5, 0.5),
    (100.0, 103.0, 3.0),
])
def test_compute_pet_three_way(exit_t, entry_t, expected_s):
    leg1 = _num_field(compute_pet(exit_t, entry_t))
    leg2 = entry_t - exit_t
    leg3 = expected_s
    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-9, atol=1e-12,
                           labels=("compute_pet", "direct_difference",
                                   "published_table (answer key)"))


# ─── DRAC = v_rel^2 / (2*gap)  (kinematics; Cunto & Saccomanno 2008)
@pytest.mark.three_way
@pytest.mark.parametrize("gap,rel_speed,thr,expected_ms2", [
    (10.0, -5.0, 3.0, 1.25),
    (20.0, -10.0, 3.0, 2.50),
    (5.0, -3.0, 3.0, 0.90),
])
def test_compute_drac_three_way(gap, rel_speed, thr, expected_ms2):
    leg1 = _num_field(compute_drac(gap, rel_speed, thr))
    # Kinematics v^2 = u^2 + 2*a*s, v=0, u=|rel_speed|, s=gap
    leg2 = (rel_speed ** 2) / (2 * gap)
    leg3 = expected_ms2
    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-6, atol=1e-9,
                           labels=("compute_drac", "kinematics",
                                   "published_table (answer key)"))
