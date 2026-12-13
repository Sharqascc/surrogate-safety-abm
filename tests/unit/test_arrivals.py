"""Tests for the arrival-process simulation mode.

Protocol rule 1: 3 independent legs must agree on arrival count.
  leg 1 = unique agent ids in snapshot log (empirical spawns)
  leg 2 = arrivals_per_hour * duration_s / 3600 (theoretical)
  leg 3 = distribution over time (no burst, sustained flow)
"""
from __future__ import annotations

from collections import Counter

import pytest

from surrogate_safety_abm.config.city_profiles import CITY_PROFILES
from surrogate_safety_abm.environment import Intersection
from surrogate_safety_abm.simulation import SimulationConfig, SimulationEngine


def _run(v_per_hour: float, duration_s: float = 120.0, dt: float = 0.5,
         city: str = "vadodara", site: str | None = None):
    city_profile = CITY_PROFILES[city]
    if site == "qismat":
        inter = Intersection.from_osm(
            "data/intersections/qismat_chowck.graphml",
            "8499269593", intersection_id="qismat")
    else:
        inter = Intersection.four_legged(intersection_id="test")
    engine = SimulationEngine(
        city=city_profile, intersection=inter, agents=[],
        config=SimulationConfig(
            duration_s=duration_s, time_step_s=dt,
            arrivals_per_hour=v_per_hour, arrivals_seed=42),
    )
    return engine.run()


# ── leg 1 vs leg 2: arrival count agreement ─────────────────────────────

@pytest.mark.parametrize("v_per_hour,duration_s", [
    (600.0, 120.0),
    (3600.0, 120.0),
    (7200.0, 60.0),
])
def test_arrival_count_three_ways(v_per_hour, duration_s):
    """Protocol rule 1: empirical spawns ≈ theoretical arrivals."""
    res = _run(v_per_hour, duration_s, dt=0.5)
    unique_ids = {s.agent_id for s in res.recorder.snapshots}
    leg1 = len(unique_ids)
    leg2 = round(v_per_hour * duration_s / 3600)
    tolerance = max(5, leg2 * 0.10)
    assert abs(leg1 - leg2) <= tolerance, (
        f"leg1={leg1} vs leg2={leg2}, tolerance={tolerance}"
    )


# ── leg 3a: sustained flow at high rate ─────────────────────────────────

@pytest.mark.parametrize("v_per_hour", [2400.0, 3600.0])
def test_sustained_flow_high_rate(v_per_hour):
    """At high traffic, every window has conflicts (continuous flow).

    1200 v/hr is excluded — at that rate conflicts are legitimately
    sparse (one vehicle every 3 s, 15 s windows often have none).
    This is physical reality, not a burst artifact.
    """
    res = _run(v_per_hour, duration_s=120.0, dt=0.5)
    n_buckets = 8
    window_s = res.config.duration_s / n_buckets
    buckets = Counter()
    for ev in res.recorder.conflicts:
        buckets[int(ev.time_s // window_s)] += 1
    populated = sum(1 for b in range(n_buckets) if buckets.get(b, 0) > 0)
    assert populated == n_buckets, (
        f"only {populated}/{n_buckets} buckets populated; "
        f"distribution={dict(buckets)}"
    )


# ── leg 3b: no bucket-0 burst ───────────────────────────────────────────

@pytest.mark.parametrize("v_per_hour", [1200.0, 2400.0])
def test_no_initial_burst(v_per_hour):
    """The first time bucket must not dominate — pre-population fix.

    Before the pre_count fix, 20s worth of arrivals were pre-loaded at
    t=0, producing a burst of ~16 conflicts in bucket 0 and zero later.
    After: bucket 0 should be comparable to the rest.
    """
    res = _run(v_per_hour, duration_s=120.0, dt=0.5)
    n_buckets = 8
    window_s = res.config.duration_s / n_buckets
    buckets = Counter()
    for ev in res.recorder.conflicts:
        buckets[int(ev.time_s // window_s)] += 1
    b0 = buckets.get(0, 0)
    total = sum(buckets.values())
    if total == 0:
        pytest.skip("no conflicts at this rate — cannot assess burst")
    # bucket 0 must not hold > 50% of all conflicts (was ~75% before fix)
    assert b0 <= 0.5 * total, (
        f"bucket 0 = {b0}/{total} ({100*b0/total:.0f}%) — burst not fixed"
    )


# ── sanity ──────────────────────────────────────────────────────────────

def test_higher_arrival_rate_more_conflicts():
    r_low = _run(1200.0, duration_s=180.0, dt=0.5)
    r_high = _run(2400.0, duration_s=180.0, dt=0.5)
    assert len(r_high.recorder.conflicts) > len(r_low.recorder.conflicts)


# ── backward compat ─────────────────────────────────────────────────────

def test_closed_population_backward_compatible():
    """arrivals_per_hour=0 must not spawn agents after t=0."""
    city_profile = CITY_PROFILES["vadodara"]
    inter = Intersection.four_legged(intersection_id="test")
    from surrogate_safety_abm.simulation.scenario import generate_agents
    agents = list(generate_agents(city_profile, seed=42, n_vehicles=8,
                                  intersection=inter))
    engine = SimulationEngine(
        city=city_profile, intersection=inter, agents=agents,
        config=SimulationConfig(duration_s=60.0, time_step_s=0.5,
                                arrivals_per_hour=0.0),
    )
    res = engine.run()
    unique_ids = {s.agent_id for s in res.recorder.snapshots}
    assert len(unique_ids) == 8


# ── calibrate module ────────────────────────────────────────────────────

def test_calibrate_recommend_shape():
    from surrogate_safety_abm.calibrate import recommend
    rec = recommend("vadodara", "qismat_chowck", duration_s=3600.0, dwell_s=20.0)
    assert rec["arrivals_per_hour"] == 4000
    assert rec["confidence"] == "medium"


def test_calibrate_city_fallback():
    from surrogate_safety_abm.calibrate import recommend
    rec = recommend("surat", None)
    assert rec["arrivals_per_hour"] == 5000
    assert rec["confidence"] == "low"


def test_calibrate_unknown_city_raises():
    from surrogate_safety_abm.calibrate import recommend
    with pytest.raises(KeyError):
        recommend("atlantis", "somewhere")


def test_calibrate_main_json(capsys):
    import json
    from surrogate_safety_abm import calibrate
    rc = calibrate.main(["--city", "vadodara", "--site", "qismat_chowck", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    # Default: reference PCU/h divided by avg PCU/vehicle (1.125) → 3556
    assert data["arrivals_per_hour"] == 3556
    assert data["pcu_per_hour"] == 4000
    assert abs(data["avg_pcu"] - 1.125) < 0.001


def test_calibrate_main_raw_pcu(capsys):
    """--raw-pcu returns reference PCU/h without vehicle conversion."""
    import json
    from surrogate_safety_abm import calibrate
    rc = calibrate.main(["--city", "vadodara", "--site", "qismat_chowck",
                         "--raw-pcu", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["arrivals_per_hour"] == 4000
    assert "avg_pcu" not in data


def test_calibrate_doc_serious_range():
    """The stated SERIOUS range in calibrate.py must match verified behaviour.

    History: pre-PCU-correction, calibrated runs produced ~12-21% SERIOUS.
    After PCU correction (Dec 10) the verified range is 21-28%. The string
    was stale from Dec 8 through Dec 13. This test locks the doc to the
    current verified range so drift is caught before another paper goes out.

    Parses via ast because the claim is split across adjacent string
    literals in the source (concatenated at import, not in file text).
    """
    import ast, re
    from pathlib import Path
    src = Path(__file__).resolve().parents[2] / "src/surrogate_safety_abm/calibrate.py"
    tree = ast.parse(src.read_text())
    found = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            m = re.search(r"SERIOUS to (\d+)-(\d+)%", node.value)
            if m:
                found = (int(m.group(1)), int(m.group(2)))
                break
    assert found is not None, (
        "no 'SERIOUS to X-Y%' claim found in calibrate.py string constants"
    )
    assert found == (21, 28), (
        f"calibrate.py says SERIOUS {found[0]}-{found[1]}% but verified range is 21-28%"
    )


def test_calibrated_serious_share_in_plausible_band(tmp_path):
    """A 300s calibrated run must produce SERIOUS% in [15, 35].

    Independent guard: even if the doc string isn't updated, a code drift
    that pushes SERIOUS% outside this band will fail this test. The 300s
    window yields ~1000 conflicts so sample variance is well below the
    band width at the verified 21-28% range.
    """
    import json, os, subprocess, sys
    from pathlib import Path
    R = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": f"{R}/src:{R}"}
    out = tmp_path / "c.csv"
    r = subprocess.run([sys.executable, "-m", "surrogate_safety_abm.main",
        "simulate", "--city", "vadodara", "--site", "qismat_chowck",
        "--arrivals-per-hour", "3556", "--duration", "300", "--dt", "0.1",
        "--behaviours", "calibrated", "--out", str(out)],
        cwd=str(R), capture_output=True, text=True, env=env, timeout=180)
    assert r.returncode == 0, r.stderr[-400:]
    jout = tmp_path / "sev.json"
    r = subprocess.run([sys.executable, "-m", "surrogate_safety_abm.main",
        "analyse", "--csv", str(out), "--mode", "severity", "--out", str(jout)],
        cwd=str(R), capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr[-400:]
    d = json.loads(jout.read_text())
    ser_pct = 100 * d["proportions"]["SERIOUS"]
    assert 15.0 <= ser_pct <= 35.0, (
        f"calibrated SERIOUS {ser_pct:.1f}% outside [15, 35]"
    )

def test_fleet_size_bounded_by_calibration():
    """Fleet must stay near calibrate's predicted bound.

    Bug found 2026-12-08 at 1h scale: stopped agents accumulated inside
    the exit radius indefinitely (fleet 20 → 63 over 60 min). Fixed in
    PR #46 by max_dwell_s=60 + max_dist=1.0x. This test guards both.
    """
    from collections import Counter
    from surrogate_safety_abm.calibrate import recommend

    res = _run(4000, duration_s=300, dt=0.5)
    pred = recommend("vadodara", "qismat_chowck",
                     duration_s=300, dwell_s=20.0)["expected_fleet_size"]
    per_t = Counter(s.time_s for s in res.recorder.snapshots)
    max_fleet = max(per_t.values()) if per_t else 0
    assert max_fleet <= pred * 2.5, (
        f"fleet too large: {max_fleet} vs predicted {pred} "
        f"(allowed <= {pred * 2.5:.0f})"
    )


def test_stalled_agents_get_removed():
    """No agent should remain in sim beyond max_dwell_s=60s."""
    res = _run(4000, duration_s=300, dt=0.5)
    first_seen, last_seen = {}, {}
    for s in res.recorder.snapshots:
        first_seen.setdefault(s.agent_id, s.time_s)
        last_seen[s.agent_id] = s.time_s
    dwells = [last_seen[a] - first_seen[a] for a in first_seen]
    if not dwells:
        pytest.skip("no agents in snapshot")
    assert max(dwells) <= 65.0, (
        f"agent stayed {max(dwells):.1f}s (max_dwell_s=60, allowance 5s)"
    )
