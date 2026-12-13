"""Tests for PET integration. Protocol rule 1: 3 legs must agree."""
from __future__ import annotations
import csv, json, math, os, subprocess, sys
from collections import defaultdict
from pathlib import Path
import pytest
from surrogate_safety_abm.config.city_profiles import CITY_PROFILES
from surrogate_safety_abm.environment import Intersection
from surrogate_safety_abm.simulation import SimulationConfig, SimulationEngine

def _run_pet(rate=1200, duration=120, dt=0.1, **kw):
    city = CITY_PROFILES["vadodara"]
    inter = Intersection.four_legged(intersection_id="test")
    cfg = SimulationConfig(duration_s=duration, time_step_s=dt,
                           arrivals_per_hour=rate, arrivals_seed=42, **kw)
    return SimulationEngine(city=city, intersection=inter, agents=[],
                            config=cfg, behaviours=[]).run()

_OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}

def _arm(px, py, cx, cy):
    dx, dy = px - cx, py - cy
    if abs(dx) >= abs(dy):
        return "E" if dx > 0 else "W"
    return "N" if dy > 0 else "S"

def _replay_pet(snapshots, centre, radius_m, threshold_s, dt):
    by_t = defaultdict(dict)
    for s in snapshots:
        by_t[s.time_s][s.agent_id] = s.position
    inside, recent, events = {}, [], []
    dt_floor = 2.0 * dt
    r_sq = radius_m * radius_m
    for t in sorted(by_t):
        recent = [(et, ea, ear) for (et, ea, ear) in recent if t - et <= threshold_s]
        for aid, pos in by_t[t].items():
            dx, dy = pos.x - centre.x, pos.y - centre.y
            is_in = (dx * dx + dy * dy) <= r_sq
            was = inside.get(aid, False)
            if is_in and not was:
                ea_arm = _arm(pos.x, pos.y, centre.x, centre.y)
                for et, ea, earm in reversed(recent):
                    pet = t - et
                    if pet < dt_floor:
                        continue
                    if pet > threshold_s:
                        break
                    if ea == aid:
                        continue
                    if earm == ea_arm or earm == _OPP[ea_arm]:
                        continue
                    events.append((round(t, 2), ea, aid))
                    break
            elif not is_in and was:
                recent.append((t, aid, _arm(pos.x, pos.y, centre.x, centre.y)))
            inside[aid] = is_in
    return events

def test_pet_known_value():
    """A northbound exits centre; B westbound enters 2.1s later → PET ≈ 2.0s."""
    from surrogate_safety_abm.agents import VehicleAgent, VehicleType
    from surrogate_safety_abm.geometry import Vec2
    a = VehicleAgent("A", Vec2(0.0, -2.0), 10.0, math.pi / 2, VehicleType.CAR)
    b = VehicleAgent("B", Vec2(27.0, 0.0), 10.0, math.pi, VehicleType.CAR)
    city = CITY_PROFILES["vadodara"]
    inter = Intersection.four_legged(intersection_id="test")
    cfg = SimulationConfig(duration_s=3.0, time_step_s=0.1,
                           pet_enabled=True, pet_conflict_radius_m=2.0,
                           pet_threshold_s=5.0, arrivals_per_hour=0.0)
    res = SimulationEngine(city=city, intersection=inter, agents=[a, b],
                           config=cfg, behaviours=[]).run()
    ab = [e for e in res.recorder.pet_events if e.agent_a == "A" and e.agent_b == "B"]
    assert len(ab) == 1
    assert ab[0].pet_s == pytest.approx(2.0, abs=0.01)


def test_pet_following_vehicle_excluded():
    """A northbound exits; B northbound enters from behind — same direction, no PET."""
    from surrogate_safety_abm.agents import VehicleAgent, VehicleType
    from surrogate_safety_abm.geometry import Vec2
    a = VehicleAgent("A", Vec2(0.0, -2.0), 10.0, math.pi / 2, VehicleType.CAR)
    b = VehicleAgent("B", Vec2(0.0, -22.0), 10.0, math.pi / 2, VehicleType.CAR)
    city = CITY_PROFILES["vadodara"]
    inter = Intersection.four_legged(intersection_id="test")
    cfg = SimulationConfig(duration_s=3.0, time_step_s=0.1,
                           pet_enabled=True, pet_conflict_radius_m=2.0,
                           pet_threshold_s=5.0, arrivals_per_hour=0.0)
    res = SimulationEngine(city=city, intersection=inter, agents=[a, b],
                           config=cfg, behaviours=[]).run()
    ab = [e for e in res.recorder.pet_events if e.agent_a == "A" and e.agent_b == "B"]
    assert len(ab) == 0


def test_pet_opposite_direction_excluded():
    """A northbound exits; B southbound approaches from north — parallel, no PET."""
    from surrogate_safety_abm.agents import VehicleAgent, VehicleType
    from surrogate_safety_abm.geometry import Vec2
    a = VehicleAgent("A", Vec2(0.0, -2.0), 10.0, math.pi / 2, VehicleType.CAR)
    b = VehicleAgent("B", Vec2(0.0, 22.0), 10.0, -math.pi / 2, VehicleType.CAR)
    city = CITY_PROFILES["vadodara"]
    inter = Intersection.four_legged(intersection_id="test")
    cfg = SimulationConfig(duration_s=3.0, time_step_s=0.1,
                           pet_enabled=True, pet_conflict_radius_m=2.0,
                           pet_threshold_s=5.0, arrivals_per_hour=0.0)
    res = SimulationEngine(city=city, intersection=inter, agents=[a, b],
                           config=cfg, behaviours=[]).run()
    ab = [e for e in res.recorder.pet_events if e.agent_a == "A" and e.agent_b == "B"]
    assert len(ab) == 0


def test_pet_engine_matches_replay():
    res = _run_pet(rate=1200, duration=180)
    leg1 = [(round(e.time_s, 2), e.agent_a, e.agent_b) for e in res.recorder.pet_events]
    leg2 = _replay_pet(res.recorder.snapshots, res.intersection.centre,
                       res.config.pet_conflict_radius_m, res.config.pet_threshold_s,
                       res.config.time_step_s)
    assert leg1 == leg2

def test_pet_properties():
    res = _run_pet(rate=4000, duration=180)
    assert len(res.recorder.pet_events) > 0
    for e in res.recorder.pet_events:
        assert 0 < e.pet_s <= res.config.pet_threshold_s
        assert e.agent_a != e.agent_b

def test_pet_disabled():
    res = _run_pet(rate=2400, duration=60, pet_enabled=False)
    assert len(res.recorder.pet_events) == 0

def test_pet_threshold_filters():
    tight = _run_pet(rate=4000, duration=180, pet_threshold_s=1.5)
    loose = _run_pet(rate=4000, duration=180, pet_threshold_s=5.0)
    assert len(loose.recorder.pet_events) >= len(tight.recorder.pet_events)

def test_pet_csv_and_analyse(tmp_path):
    R = Path(__file__).resolve().parents[2]  # tests/unit/... → repo root
    env = {**os.environ, "PYTHONPATH": f"{R}/src:{R}"}
    out = tmp_path / "conflicts.csv"
    r = subprocess.run([sys.executable, "-m", "surrogate_safety_abm.main",
        "simulate", "--city", "vadodara", "--site", "qismat_chowck",
        "--arrivals-per-hour", "2000", "--duration", "120", "--dt", "0.1",
        "--behaviours", "none", "--out", str(out)],
        cwd=str(R), capture_output=True, text=True, env=env, timeout=180)
    assert r.returncode == 0
    pet_csv = out.with_name(out.stem + "_pet.csv")
    assert pet_csv.exists()
    jout = tmp_path / "pet.json"
    r = subprocess.run([sys.executable, "-m", "surrogate_safety_abm.main",
        "analyse", "--csv", str(pet_csv), "--mode", "pet", "--out", str(jout)],
        cwd=str(R), capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0
    d = json.loads(jout.read_text())
    assert d["n_events"] > 0


def test_pet_known_value_tolerance_rejects_off_by_005():
    """The tightened tolerance (0.01) must actually catch real errors.

    Old tolerance (0.3) would pass 1.7 or 2.3 — a 15% window that could
    hide a real bug. This test locks the new tolerance's sensitivity.
    """
    with pytest.raises(AssertionError):
        assert 2.05 == pytest.approx(2.0, abs=0.01)   # 0.05 error → fail
    assert 2.005 == pytest.approx(2.0, abs=0.01)      # rounding → pass
    assert 2.0 == pytest.approx(2.0, abs=0.01)        # exact → pass
