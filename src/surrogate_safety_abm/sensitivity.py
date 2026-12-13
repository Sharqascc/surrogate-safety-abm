
"""Multi-seed sensitivity analysis for the paper's headline numbers.

Runs `simulate` + `analyse` (severity + pet) per (site, seed), then
aggregates mean / sample-stdev / min / max with three-leg verification
of the aggregator (rule 1 of the validation protocol).

Design rules:
  - Resumable: each (site, seed) result cached as JSON; rerun skips
    existing pairs unless --no-resume is passed
  - Every aggregate value computed three independent ways, asserted to
    agree; if legs disagree, RuntimeError — never silently pick one
  - Seed used in the paper (default 42) is checked for inclusion within
    1 SD of the across-seed mean

Output:
  {out}/{site}_seed{NN}.json  (per run)
  {out}/summary.json          (aggregates + paper-seed check)

Standard subcommands used internally: `simulate`, `analyse`. This module
only orchestrates; every simulation routes through `main.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path


_METRICS = ("conflicts", "serious_pct", "pet_events",
            "pet_median", "pet_critical_pct", "per_1k")


def _parse_seeds(spec: str) -> list[int]:
    """Parse '1-5,10,42' into sorted unique [1,2,3,4,5,10,42]."""
    seeds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"bad seed range: {part!r} (lo > hi)")
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(part))
    if not seeds:
        raise ValueError(f"empty seed spec: {spec!r}")
    return sorted(set(seeds))


def _aggregate_three_legs(values: list[float]) -> dict:
    """Mean and sample stdev, computed three independent ways.

    Legs:
      1. statistics.mean / statistics.stdev (stdlib, ddof=1)
      2. manual sum/n and Bessel's n-1 formula
      3. numpy.mean / numpy.std(ddof=1)

    Returns {"n", "mean", "stdev", "min", "max"}.
    n==0 -> all None; n==1 -> mean=value, stdev=None (undefined).
    Raises RuntimeError if any two legs disagree (rule 4: never loosen).
    """
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "stdev": None, "min": None, "max": None}
    if n == 1:
        v = float(values[0])
        return {"n": 1, "mean": v, "stdev": None, "min": v, "max": v}

    l1_mean = statistics.mean(values)
    l1_stdev = statistics.stdev(values)

    l2_mean = sum(values) / n
    l2_stdev = math.sqrt(sum((x - l2_mean) ** 2 for x in values) / (n - 1))

    import numpy as np
    arr = np.asarray(values, dtype=float)
    l3_mean = float(np.mean(arr))
    l3_stdev = float(np.std(arr, ddof=1))

    for name, a, b, tol in [
        ("mean  L1-L2", l1_mean, l2_mean, 1e-12),
        ("mean  L1-L3", l1_mean, l3_mean, 1e-12),
        ("stdev L1-L2", l1_stdev, l2_stdev, 1e-10),
        ("stdev L1-L3", l1_stdev, l3_stdev, 1e-10),
    ]:
        if not math.isclose(a, b, rel_tol=tol, abs_tol=tol):
            raise RuntimeError(f"three-leg {name} disagree: {a} vs {b}")

    return {"n": n, "mean": float(l1_mean), "stdev": float(l1_stdev),
            "min": float(min(values)), "max": float(max(values))}


def _find_repo_root() -> Path:
    """Walk up from cwd / __file__ to locate pyproject.toml."""
    roots = [Path.cwd(), Path(__file__).resolve().parents[2]]
    for start in roots:
        for p in [start, *start.parents]:
            if (p / "pyproject.toml").exists():
                return p
    raise RuntimeError("cannot locate repo root (pyproject.toml not found)")


def _run_one(city, site, seed, rate, duration, dt, behaviours, out_dir, repo_root):
    """simulate + analyse(severity) + analyse(pet) for one (site, seed)."""
    env = {**os.environ, "PYTHONPATH": f"{repo_root}/src:{repo_root}"}
    csv_path = out_dir / f"{site}_seed{seed:02d}.csv"
    sev_path = out_dir / f"{site}_seed{seed:02d}_sev.json"
    pet_path = out_dir / f"{site}_seed{seed:02d}_pet.json"

    def run(cmd):
        return subprocess.run(cmd, cwd=str(repo_root),
                              capture_output=True, text=True,
                              env=env, timeout=1800)

    r = run([sys.executable, "-m", "surrogate_safety_abm.main", "simulate",
             "--city", city, "--site", site,
             "--arrivals-per-hour", str(rate),
             "--duration", str(duration), "--dt", str(dt),
             "--seed", str(seed), "--behaviours", behaviours,
             "--out", str(csv_path)])
    if r.returncode != 0:
        raise RuntimeError(f"simulate failed: {r.stderr[-400:]}")

    r = run([sys.executable, "-m", "surrogate_safety_abm.main", "analyse",
             "--csv", str(csv_path), "--mode", "severity",
             "--out", str(sev_path)])
    if r.returncode != 0:
        raise RuntimeError(f"severity failed: {r.stderr[-400:]}")

    pet_csv = csv_path.with_name(csv_path.stem + "_pet.csv")
    r = run([sys.executable, "-m", "surrogate_safety_abm.main", "analyse",
             "--csv", str(pet_csv), "--mode", "pet",
             "--thresholds", "1.5",
             "--arrivals-per-hour", str(rate),
             "--duration", str(duration),
             "--out", str(pet_path)])
    if r.returncode != 0:
        raise RuntimeError(f"PET failed: {r.stderr[-400:]}")

    sev = json.loads(sev_path.read_text())
    pet = json.loads(pet_path.read_text())
    return {
        "site": site, "seed": seed, "city": city, "rate": rate,
        "duration": duration, "dt": dt, "behaviours": behaviours,
        "conflicts": sev["n_events"],
        "serious_pct": 100.0 * sev["proportions"]["SERIOUS"],
        "pet_events": pet["n_events"],
        "pet_median": pet["pet_stats"]["median"],
        "pet_critical_pct": 100.0 * pet["by_threshold"]["lt_1.5s"]["pct"],
        "per_1k": pet.get("per_1000_entering"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="surrogate-safety sensitivity",
        description="Multi-seed sensitivity analysis with three-leg-verified stats.",
    )
    ap.add_argument("--city", required=True)
    ap.add_argument("--sites", nargs="+", required=True,
                    help="intersection ids, e.g. qismat_chowck Akota_garden")
    ap.add_argument("--arrivals-per-hour", nargs="+", type=int, required=True,
                    help="one rate per site, in same order as --sites")
    ap.add_argument("--seeds", default="1-10,42",
                    help="seed spec like '1-10,42' (default)")
    ap.add_argument("--duration", type=float, default=3600.0)
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--behaviours", default="calibrated",
                    choices=["none", "standard", "calibrated"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--paper-seed", type=int, default=42)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    if len(args.sites) != len(args.arrivals_per_hour):
        print(f"error: --sites ({len(args.sites)}) and --arrivals-per-hour "
              f"({len(args.arrivals_per_hour)}) must have equal length",
              file=sys.stderr)
        return 1

    seeds = _parse_seeds(args.seeds)
    args.out.mkdir(parents=True, exist_ok=True)
    repo_root = _find_repo_root()

    per_site: dict[str, list[dict]] = {s: [] for s in args.sites}
    for site, rate in zip(args.sites, args.arrivals_per_hour):
        for seed in seeds:
            run_path = args.out / f"{site}_seed{seed:02d}.json"
            if run_path.exists() and not args.no_resume:
                result = json.loads(run_path.read_text())
                per_site[site].append(result)
                print(f"  {site:20s} seed={seed:2d}  cached")
                continue
            try:
                result = _run_one(args.city, site, seed, rate,
                                  args.duration, args.dt, args.behaviours,
                                  args.out, repo_root)
            except RuntimeError as e:
                print(f"  {site:20s} seed={seed:2d}  FAILED: {e}",
                      file=sys.stderr)
                continue
            run_path.write_text(json.dumps(result, indent=2))
            per_site[site].append(result)
            print(f"  {site:20s} seed={seed:2d}  conf={result['conflicts']:5d}  "
                  f"ser={result['serious_pct']:5.1f}%  "
                  f"pet_n={result['pet_events']:4d}  "
                  f"med={result['pet_median']:.2f}s  "
                  f"per_1k={result['per_1k']:.0f}")

    summary = {"city": args.city, "paper_seed": args.paper_seed,
               "seeds": seeds, "sites": {}}
    for site, runs in per_site.items():
        if not runs:
            print(f"warning: no successful runs for {site}", file=sys.stderr)
            continue
        agg = {"site": site, "seeds": [r["seed"] for r in runs]}
        for m in _METRICS:
            agg[m] = _aggregate_three_legs([float(r[m]) for r in runs])
        summary["sites"][site] = agg

    paper_runs = {s: [r for r in runs if r["seed"] == args.paper_seed]
                  for s, runs in per_site.items()}
    within: dict = {}
    for site, agg in summary["sites"].items():
        within[site] = {}
        pr = paper_runs[site][0] if paper_runs[site] else None
        for m in _METRICS:
            if pr is None or agg[m]["mean"] is None or agg[m]["stdev"] is None or agg[m]["stdev"] == 0:
                within[site][m] = None
            else:
                within[site][m] = abs(pr[m] - agg[m]["mean"]) <= agg[m]["stdev"]
    summary["paper_seed_within_1sd"] = within

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    print()
    header = f"{'site':20s} {'metric':18s} {'mean':>10s} {'sd':>10s} {'min':>10s} {'max':>10s} {'paper':>10s}"
    print(header); print("-" * len(header))
    for site, agg in summary["sites"].items():
        for m in _METRICS:
            s = agg[m]
            pr = paper_runs[site][0][m] if paper_runs[site] else None
            pr_s = f"{pr:.4g}" if pr is not None else "?"
            sd_s = f"{s['stdev']:.4g}" if s["stdev"] is not None else "n/a"
            flag = " OK" if within[site][m] is True else (" OUT" if within[site][m] is False else "")
            print(f"{site:20s} {m:18s} {s['mean']:>10.4g} {sd_s:>10s} "
                  f"{s['min']:>10.4g} {s['max']:>10.4g} {pr_s:>10s}{flag}")
    return 0
