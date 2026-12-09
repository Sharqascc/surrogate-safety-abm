"""Tests for PET integration. Protocol rule 1: 3 legs must agree."""
from __future__ import annotations
import csv, json, os, subprocess, sys
from collections import defaultdict
from pathlib import Path
import pytest
from surrogate_safety_abm.config.city_profiles import CITY_PROFILES
from surrogate_safety_abm.environment import Intersection
from surrogate_safety_abm.simulation import SimulationConfig, SimulationEngine

def _run_pet(rate=1200, duration=120, dt=0.5, **kw):
    city = CITY_PROFILES["vadodara"]
    inter = Intersection.four_legged(intersection_id="test")
    cfg = SimulationConfig(duration_s=duration, time_step_s=dt,
                           arrivals_per_hour=rate, arrivals_seed=42, **kw)
    return SimulationEngine(city=city, intersection=inter, agents=[],
                            config=cfg, behaviours=[]).run()

def _replay_pet(snapshots, centre, zone_m, threshold_s):
    by_t = defaultdict(dict)
    for s in snapshots:
        by_t[s.time_s][s.agent_id] = s.position
    inside, last_exit, events = {}, None, []
    for t in sorted(by_t):
        for aid, pos in by_t[t].items():
            is_in = abs(pos.x - centre.x) <= zone_m and abs(pos.y - centre.y) <= zone_m
            was = inside.get(aid, False)
            if is_in and not was:
                if last_exit is not None:
                    et, ea = last_exit
                    pet = t - et
                    if 0 < pet <= threshold_s and ea != aid:
                        events.append((round(t, 2), ea, aid))
            elif not is_in and was:
                last_exit = (t, aid)
            inside[aid] = is_in
    return events

def test_pet_known_value():
    from surrogate_safety_abm.agents import VehicleAgent, VehicleType
    from surrogate_safety_abm.geometry import Vec2
    a = VehicleAgent("A", Vec2(5.0, 0.0), 10.0, 0.0, VehicleType.CAR)
    b = VehicleAgent("B", Vec2(-50.0, 0.0), 10.0, 0.0, VehicleType.CAR)
    city = CITY_PROFILES["vadodara"]
    inter = Intersection.four_legged(intersection_id="test")
    cfg = SimulationConfig(duration_s=6.0, time_step_s=0.5,
                           pet_enabled=True, pet_zone_m=15.0, pet_threshold_s=10.0,
                           arrivals_per_hour=0.0)
    res = SimulationEngine(city=city, intersection=inter, agents=[a, b],
                           config=cfg, behaviours=[]).run()
    ab = [e for e in res.recorder.pet_events
          if e.agent_a == "A" and e.agent_b == "B"]
    assert len(ab) == 1
    assert ab[0].pet_s == pytest.approx(2.0, abs=0.6)

def test_pet_engine_matches_replay():
    res = _run_pet(rate=1200, duration=180)
    leg1 = [(round(e.time_s, 2), e.agent_a, e.agent_b) for e in res.recorder.pet_events]
    leg2 = _replay_pet(res.recorder.snapshots, res.intersection.centre,
                       res.config.pet_zone_m, res.config.pet_threshold_s)
    assert leg1 == leg2

def test_pet_properties():
    res = _run_pet(rate=2400, duration=180)
    assert len(res.recorder.pet_events) > 0
    for e in res.recorder.pet_events:
        assert 0 < e.pet_s <= res.config.pet_threshold_s
        assert e.agent_a != e.agent_b

def test_pet_disabled():
    res = _run_pet(rate=2400, duration=60, pet_enabled=False)
    assert len(res.recorder.pet_events) == 0

def test_pet_threshold_filters():
    tight = _run_pet(rate=2400, duration=120, pet_threshold_s=1.5)
    loose = _run_pet(rate=2400, duration=120, pet_threshold_s=5.0)
    assert len(loose.recorder.pet_events) >= len(tight.recorder.pet_events)

def test_pet_csv_and_analyse(tmp_path):
    R = Path(__file__).resolve().parents[2]  # tests/unit/... → repo root
    env = {**os.environ, "PYTHONPATH": f"{R}/src:{R}"}
    out = tmp_path / "conflicts.csv"
    r = subprocess.run([sys.executable, "-m", "surrogate_safety_abm.main",
        "simulate", "--city", "vadodara", "--site", "qismat_chowck",
        "--arrivals-per-hour", "2000", "--duration", "120", "--dt", "0.5",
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
