"""Analysis subcommand: single-CSV descriptive, severity, episodes, GPD.

Routed from main.py as `surrogate-safety analyse`. Input is a conflicts CSV
produced by `simulate` (columns: time_s, agent_a, agent_b, ttc_s, drac_ms2,
distance_m). Output is JSON with the mode-specific summary.

Modes:
  descriptive  summarise TTC and DRAC separately (count/mean/median/p85/min/max)
  severity     count each event by Pawar (2022) severity class
  episodes     collapse per-pair events into episodes, then count by severity
  gpd          fit a generalized Pareto to the lower TTC tail
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

from surrogate_safety_abm.analysis import descriptive, extreme_value, severity
from surrogate_safety_abm.analysis import episodes as ep_mod
from surrogate_safety_abm.simulation.recorder import ConflictEvent


class _AnalyseError(Exception):
    """Internal: bad input; main() converts to exit code 1."""

_REQUIRED_COLS = ("time_s", "agent_a", "agent_b", "ttc_s", "drac_ms2", "distance_m")


def _read_events(path: Path) -> list[ConflictEvent]:
    if not path.exists():
        raise _AnalyseError(f"file not found: {path}")
    with path.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise _AnalyseError(f"empty CSV: {path}")
        missing = set(_REQUIRED_COLS) - set(reader.fieldnames)
        if missing:
            raise _AnalyseError(f"missing columns in {path}: {sorted(missing)}")
        events = []
        for i, row in enumerate(reader, start=2):
            try:
                events.append(ConflictEvent(
                    time_s=float(row["time_s"]),
                    agent_a=row["agent_a"],
                    agent_b=row["agent_b"],
                    ttc_s=float(row["ttc_s"]),
                    drac_ms2=float(row["drac_ms2"]),
                    distance_m=float(row["distance_m"]),
                ))
            except (ValueError, KeyError) as e:
                raise _AnalyseError(f"bad row at {path}:{i}: {e}") from None
    return events


def _sum_to_dict(s):
    return asdict(s) if is_dataclass(s) else s


def _mode_descriptive(events):
    return {
        "n_events": len(events),
        "ttc":  _sum_to_dict(descriptive.summarise_ttc(events)),
        "drac": _sum_to_dict(descriptive.summarise_drac(events)),
    }


def _mode_severity(events):
    counts = severity.severity_counts(events)
    n = len(events)
    return {
        "n_events": n,
        "counts":      {s.name: counts[s] for s in severity.Severity},
        "proportions": {s.name: (counts[s] / n) for s in severity.Severity},
    }


def _mode_episodes(events, max_gap_s: float):
    eps = ep_mod.collapse_episodes(events, max_gap_s=max_gap_s)
    sev = ep_mod.episode_severity_counts(eps)
    return {
        "n_events": len(events),
        "n_episodes": len(eps),
        "rows_per_episode": (len(events) / len(eps)) if eps else 0.0,
        "max_gap_s": max_gap_s,
        "severity_counts": {s.name: sev[s] for s in severity.Severity},
        "episodes": [
            {"agent_a": e.agent_a, "agent_b": e.agent_b,
             "start_s": e.start_time_s, "end_s": e.end_time_s,
             "min_ttc_s": e.min_ttc_s, "max_drac_ms2": e.max_drac_ms2,
             "min_distance_m": e.min_distance_m, "event_count": e.event_count}
            for e in eps
        ],
    }


def _mode_gpd(events, threshold: float):
    try:
        fit = extreme_value.fit_ttc_gpd([e.ttc_s for e in events], threshold=threshold)
    except ValueError as e:
        return {"error": str(e)}
    return {"threshold_s": fit.threshold, "shape": fit.shape,
            "scale": fit.scale, "n_exceedances": fit.n_exceedances}


_PET_REQUIRED_COLS = ("time_s", "agent_a", "agent_b", "pet_s")


def _read_pet_events(path: Path):
    from surrogate_safety_abm.simulation.recorder import PETEvent
    if not path.exists():
        raise _AnalyseError(f"file not found: {path}")
    with path.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise _AnalyseError(f"empty CSV: {path}")
        missing = set(_PET_REQUIRED_COLS) - set(reader.fieldnames)
        if missing:
            raise _AnalyseError(f"missing columns in {path}: {sorted(missing)}")
        events = []
        for i, row in enumerate(reader, start=2):
            try:
                events.append(PETEvent(
                    time_s=float(row["time_s"]),
                    agent_a=row["agent_a"],
                    agent_b=row["agent_b"],
                    pet_s=float(row["pet_s"]),
                ))
            except (ValueError, KeyError) as e:
                raise _AnalyseError(f"bad row at {path}:{i}: {e}") from None
    return events


def _mode_pet(pet_events, thresholds=(1.5,), arrivals_per_hour=None, duration_s=None):
    import statistics
    pets = sorted(e.pet_s for e in pet_events)
    n = len(pets)
    if n == 0:
        return {"n_events": 0, "pet_stats": {}, "below_thresholds": {},
                "by_threshold": {}, "unique_pairs": 0}
    def _q(q):
        return pets[min(int(q * n), n - 1)]
    by_threshold = {}
    for th in thresholds:
        c = sum(1 for p in pets if p < th)
        by_threshold[f"lt_{th}s"] = {"count": c, "pct": 100.0 * c / n}
    result = {
        "n_events": n,
        "pet_stats": {
            "min": pets[0], "p10": _q(0.10), "median": statistics.median(pets),
            "mean": statistics.mean(pets), "p90": _q(0.90), "max": pets[-1],
        },
        "below_thresholds": {
            "critical_1_5s": sum(1 for p in pets if p < 1.5),
            "warning_3_0s": sum(1 for p in pets if p < 3.0),
        },
        "by_threshold": by_threshold,
        "unique_pairs": len({(e.agent_a, e.agent_b) for e in pet_events}),
    }
    if arrivals_per_hour is not None and duration_s is not None and duration_s > 0:
        entering = arrivals_per_hour * duration_s / 3600.0
        if entering > 0:
            result["per_1000_entering"] = 1000.0 * n / entering
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="surrogate-safety analyse",
        description="Summarise / classify / collapse / fit a single conflicts CSV.",
    )
    p.add_argument("--csv", type=Path, required=True,
                   help="conflicts CSV produced by `simulate`")
    p.add_argument("--mode", choices=("descriptive", "severity", "episodes", "gpd", "pet"),
                   required=True)
    p.add_argument("--max-gap-s", type=float, default=0.5,
                   help="episodes mode: gap (s) used to join events into one episode")
    p.add_argument("--gpd-threshold", type=float, default=1.0,
                   help="gpd mode: TTC threshold (s); values below are the tail")
    p.add_argument("--thresholds", type=str, default="1.5",
                   help="Comma-separated PET thresholds for by_threshold")
    p.add_argument("--arrivals-per-hour", type=float, default=None,
                   help="For per-1,000-entering rate; omit to skip")
    p.add_argument("--duration", type=float, default=None,
                   help="Duration (s); inferred from CSV if omitted")
    p.add_argument("--out", type=Path, required=True, help="output JSON path")
    args = p.parse_args(argv)

    if args.mode == "pet":
        try:
            pet_events = _read_pet_events(args.csv)
        except _AnalyseError as e:
            print(str(e), file=sys.stderr)
            return 1
        if not pet_events:
            print(f"no PET events in {args.csv}", file=sys.stderr)
            return 1
        thresholds = tuple(float(x) for x in args.thresholds.split(","))
        _duration = args.duration
        if _duration is None:
            with args.csv.open() as _f:
                _times = [float(r["time_s"]) for r in csv.DictReader(_f)]
            _duration = (max(_times) + 0.1) if _times else None
        result = _mode_pet(pet_events, thresholds=thresholds,
                           arrivals_per_hour=args.arrivals_per_hour,
                           duration_s=_duration)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(f"wrote {args.out}")
        print(f"  n_events    : {result['n_events']}")
        print(f"  unique_pairs: {result['unique_pairs']}")
        for k, v in result["pet_stats"].items():
            print(f"    {k:>8}: {v:.3f} s")
        for k, v in result["below_thresholds"].items():
            print(f"    {k:>15}: {v}")
        return 0

    try:
        events = _read_events(args.csv)
    except _AnalyseError as e:
        print(str(e), file=sys.stderr)
        return 1
    if not events:
        print(f"no conflict events in {args.csv}", file=sys.stderr)
        return 1

    if args.mode == "descriptive":
        result = _mode_descriptive(events)
    elif args.mode == "severity":
        result = _mode_severity(events)
    elif args.mode == "episodes":
        result = _mode_episodes(events, args.max_gap_s)
    else:
        result = _mode_gpd(events, args.gpd_threshold)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"wrote {args.out}")

    if args.mode == "descriptive":
        for k in ("ttc", "drac"):
            s = result[k]
            print(f"  {k:<5} mean={s['mean']:.3f}  median={s['median']:.3f}  p85={s['p85']:.3f}")
    elif args.mode == "severity":
        for k, v in result["counts"].items():
            print(f"  {k:<10} {v:>4}  ({result['proportions'][k]*100:5.1f}%)")
    elif args.mode == "episodes":
        print(f"  n_events   : {result['n_events']}")
        print(f"  n_episodes : {result['n_episodes']}")
        print(f"  rows/ep    : {result['rows_per_episode']:.2f}")
        for k, v in result["severity_counts"].items():
            print(f"    {k:<10} {v:>4}")
    else:
        if "error" in result:
            print(f"  error: {result['error']}", file=sys.stderr)
            return 1
        print(f"  shape={result['shape']:.6f}  scale={result['scale']:.6f}  n_exceed={result['n_exceedances']}")
    return 0
