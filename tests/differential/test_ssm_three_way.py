"""Three-way validation for ssm: compute_ttc, compute_pet, compute_drac.

Convention (per each module's docstring):
  relative_speed > 0  means the pair is APPROACHING.

Leg 1: module implementation.
Leg 2: independent textbook formula.
Leg 3 (answer key): published expected value.

If leg1 disagrees with legs 2+3 → implementation bug.
If leg2 disagrees with leg3 → test formula bug.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass

import pytest

from surrogate_safety_abm.ssm.drac import compute_drac
from surrogate_safety_abm.ssm.pet  import compute_pet
from surrogate_safety_abm.ssm.ttc  import compute_ttc
from tests._three_way import assert_three_way_agree


def _num_field(result):
    """Extract the primary numeric value from a Result dataclass."""
    if is_dataclass(result):
        d = asdict(result)
    elif isinstance(result, dict):
        d = result
    elif isinstance(result, (int, float)) and not isinstance(result, bool):
        return float(result)
    else:
        raise TypeError(f"cannot extract numeric from {type(result).__name__}")

    for key in ("ttc_seconds", "pet_seconds", "drac_ms2",
                "ttc_s", "pet_s", "value", "seconds", "ms2"):
        v = d.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)

    nums = [v for v in d.values()
            if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(nums) == 1:
        return float(nums[0])
    raise ValueError(f"ambiguous numeric field in {d}")


@pytest.mark.three_way
@pytest.mark.parametrize("gap,rel_speed,expected_s", [
    (10.0, 5.0, 2.0),
    (20.0, 4.0, 5.0),
    (100.0, 10.0, 10.0),
    (5.0, 2.0, 2.5),
])
def test_compute_ttc_three_way(gap, rel_speed, expected_s):
    leg1 = _num_field(compute_ttc(gap, rel_speed))
    leg2 = gap / rel_speed
    leg3 = expected_s
    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-9, atol=1e-12,
                           labels=("compute_ttc", "hayward_formula",
                                   "published_table (answer key)"))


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


@pytest.mark.three_way
@pytest.mark.parametrize("gap,rel_speed,thr,expected_ms2", [
    (10.0, 5.0,  3.0, 1.25),
    (20.0, 10.0, 3.0, 2.50),
    (5.0,  3.0,  3.0, 0.90),
    (2.0,  5.0,  3.0, 6.25),
])
def test_compute_drac_three_way(gap, rel_speed, thr, expected_ms2):
    leg1 = _num_field(compute_drac(gap, rel_speed, thr))
    leg2 = (rel_speed ** 2) / (2.0 * gap)
    leg3 = expected_ms2
    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-9, atol=1e-12,
                           labels=("compute_drac", "kinematics",
                                   "published_table (answer key)"))
