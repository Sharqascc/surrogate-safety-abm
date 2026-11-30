"""3-way verification of agent placement on real OSM intersection arms.

Rule:
  V1 formula        heading = (arm.angle_rad + pi) mod 2pi
  V2 atan2          heading = (atan2(pos - centre) + pi) mod 2pi
  V3 compass        model -> compass (pi/2 - θ), add pi, back to model
  Key hand-check    east arm -> agent at (+d, 0) heading pi
                    north arm -> agent at (0, +d) heading 3pi/2
                    etc.

Edge cases: short arm, backward compat (no intersection), real sites differ.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import pytest

from surrogate_safety_abm.config.city_profiles import VADODARA
from surrogate_safety_abm.environment.intersection import Approach, Intersection
from surrogate_safety_abm.simulation.scenario import generate_agents

REPO_ROOT = Path(__file__).parent.parent.parent
INT_DIR = REPO_ROOT / "data" / "intersections"


def _single_arm(angle_rad: float, length_m: float = 50.0) -> Intersection:
    ic = Intersection(intersection_id="test")
    ic.add_arm(Approach(arm_id="X", num_lanes=1, length_m=length_m, angle_rad=angle_rad))
    return ic


def _one_agent(intersection, seed=0):
    return generate_agents(VADODARA, seed=seed, n_vehicles=1,
                           intersection=intersection)[0]


class TestHandCheckable:
    """Single-arm intersections; expected result checkable by eye."""

    @pytest.mark.parametrize("angle_rad,exp_heading_rad,exp_axis,exp_sign,label", [
        (0.0,          math.pi,     "x", +1, "east arm"),
        (math.pi / 2,  3 * math.pi / 2, "y", +1, "north arm"),
        (math.pi,      0.0,         "x", -1, "west arm"),
        (3 * math.pi / 2, math.pi / 2, "y", -1, "south arm"),
    ])
    def test_hand_cardinal(self, angle_rad, exp_heading_rad, exp_axis, exp_sign, label):
        ic = _single_arm(angle_rad, length_m=50.0)
        a = _one_agent(ic)
        # Heading
        assert a.heading == pytest.approx(exp_heading_rad), label
        # Distance in [25, 50]
        d = math.hypot(a.position.x, a.position.y)
        assert 25.0 <= d <= 50.0, label
        # Position aligned with axis
        if exp_axis == "x":
            assert abs(a.position.y) < 1e-9, label
            assert a.position.x * exp_sign > 0, label
        else:
            assert abs(a.position.x) < 1e-9, label
            assert a.position.y * exp_sign > 0, label


class TestThreeWaysHeading:
    """V1 = V2 = V3 for heading on a skewed arm."""

    @pytest.mark.parametrize("theta", [0.0, 0.3, 1.234, 2.5, math.pi, 4.959, 5.9])
    def test_heading_three_ways(self, theta):
        ic = _single_arm(theta, length_m=80.0)
        a = _one_agent(ic)

        v1 = (theta + math.pi) % (2 * math.pi)                     # formula
        v2 = (math.atan2(a.position.y, a.position.x) + math.pi) % (2 * math.pi)  # from pos
        compass = (math.pi / 2 - theta) % (2 * math.pi)            # model -> compass
        v3 = (math.pi / 2 - (compass + math.pi)) % (2 * math.pi)   # compass -> model

        assert a.heading == pytest.approx(v1, abs=1e-9)
        assert a.heading == pytest.approx(v2, abs=1e-9)
        assert a.heading == pytest.approx(v3, abs=1e-9)


class TestThreeWaysPosition:
    """V1 hypot = V2 projection = V3 perpendicular-zero for position."""

    @pytest.mark.parametrize("theta", [0.0, 1.234, 2.5, 4.959])
    @pytest.mark.parametrize("L", [20.0, 50.0, 130.0])
    def test_position_three_ways(self, theta, L):
        ic = _single_arm(theta, length_m=L)
        a = _one_agent(ic)
        cx, cy = ic.centre.x, ic.centre.y
        px, py = a.position.x - cx, a.position.y - cy

        # V1: distance from centre
        d1 = math.hypot(px, py)
        # V2: projection onto outward direction (cos θ, sin θ)
        d2 = px * math.cos(theta) + py * math.sin(theta)
        # V3: perpendicular component should be zero
        perp = -px * math.sin(theta) + py * math.cos(theta)

        assert d1 == pytest.approx(d2, abs=1e-9)
        assert perp == pytest.approx(0.0, abs=1e-9)
        assert 0.5 * L <= d1 <= L


class TestEdgeCases:

    def test_short_arm_still_places_agent(self):
        ic = _single_arm(0.0, length_m=6.0)
        a = _one_agent(ic)
        d = math.hypot(a.position.x, a.position.y)
        assert 3.0 <= d <= 6.0
        assert a.heading == pytest.approx(math.pi)

    def test_backward_compat_no_intersection(self):
        a1 = generate_agents(VADODARA, seed=42, n_vehicles=5)
        a2 = generate_agents(VADODARA, seed=42, n_vehicles=5)
        for x, y in zip(a1, a2, strict=True):
            assert x.position.x == pytest.approx(y.position.x)
            assert x.position.y == pytest.approx(y.position.y)
            assert x.heading == pytest.approx(y.heading)

    def test_deterministic_with_intersection(self):
        ic = _single_arm(1.234, length_m=60.0)
        a1 = generate_agents(VADODARA, seed=42, n_vehicles=6, intersection=ic)
        a2 = generate_agents(VADODARA, seed=42, n_vehicles=6, intersection=ic)
        for x, y in zip(a1, a2, strict=True):
            assert x.position.x == pytest.approx(y.position.x)
            assert x.position.y == pytest.approx(y.position.y)
            assert x.heading == pytest.approx(y.heading)


class TestRealSitesDiffer:
    """The whole point of the fix: two real sites → different agents."""

    def test_qismat_and_akota_produce_different_positions(self):
        manifest = json.loads((INT_DIR / "manifest.json").read_text())
        ic_q = Intersection.from_osm(
            INT_DIR / "qismat_chowck.graphml",
            manifest["qismat_chowck"]["node_id"],
        )
        ic_a = Intersection.from_osm(
            INT_DIR / "Akota_garden.graphml",
            manifest["Akota_garden"]["node_id"],
        )
        a_q = generate_agents(VADODARA, seed=42, n_vehicles=10, intersection=ic_q)
        a_a = generate_agents(VADODARA, seed=42, n_vehicles=10, intersection=ic_a)

        differ_pos = 0
        differ_head = 0
        for x, y in zip(a_q, a_a, strict=True):
            if abs(x.position.x - y.position.x) > 0.1 or abs(x.position.y - y.position.y) > 0.1:
                differ_pos += 1
            if abs(x.heading - y.heading) > 0.01:
                differ_head += 1

        assert differ_pos >= 8, f"only {differ_pos}/10 positions differ"
        assert differ_head >= 8, f"only {differ_head}/10 headings differ"
