"""Simulation subcommand of surrogate-safety.

Invoked via ``surrogate-safety simulate``. Not a console entry point on
its own; the dispatcher in ``surrogate_safety_abm.main`` handles
dependency bootstrap before calling ``main()``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from surrogate_safety_abm.agents import Agent, VehicleAgent, VehicleType
from surrogate_safety_abm.behaviour import EvasiveBrakingModel, GapAcceptanceModel
from surrogate_safety_abm.behaviour.base import BehaviourModel
from surrogate_safety_abm.config.city_profiles import CITY_PROFILES
from surrogate_safety_abm.environment import Intersection
from surrogate_safety_abm.geometry import Vec2
from surrogate_safety_abm.simulation import SimulationConfig, SimulationEngine
from surrogate_safety_abm.simulation.scenario import generate_agents

_BEHAVIOURS_CHOICES = ("none", "standard", "calibrated")
_CALIBRATED_SOFT_TTC_S = 2.0
_CALIBRATED_HARD_TTC_S = 1.0


def _build_demo_agents() -> list[Agent]:
    """Create a small synthetic 4-vehicle scenario (backward-compat default)."""
    return [
        VehicleAgent("v1", Vec2(-40.0, 0.0), 12.0, 0.0, VehicleType.CAR),
        VehicleAgent("v2", Vec2(0.0, -40.0), 10.0, 1.5707963, VehicleType.TWO_WHEELER),
        VehicleAgent("v3", Vec2(40.0, 0.0), 8.0, 3.14159265, VehicleType.THREE_WHEELER),
        VehicleAgent("v4", Vec2(0.0, 40.0), 9.0, -1.5707963, VehicleType.CAR),
    ]


def _resolve_behaviours(kind: str) -> list[BehaviourModel]:
    """Map a --behaviours choice to a list of behaviour models."""
    if kind == "none":
        return []
    if kind == "standard":
        from surrogate_safety_abm.simulation.scenario import standard_behaviours
        return standard_behaviours()
    if kind == "calibrated":
        return [
            GapAcceptanceModel(),
            EvasiveBrakingModel(
                soft_brake_ttc_s=_CALIBRATED_SOFT_TTC_S,
                hard_brake_ttc_s=_CALIBRATED_HARD_TTC_S,
            ),
        ]
    raise ValueError(f"unknown behaviours kind: {kind!r}")


def main(argv: list[str] | None = None) -> int:
    """Run the simulation and write conflict events to CSV."""
    parser = argparse.ArgumentParser(
        prog="surrogate-safety simulate",
        description="Run the surrogate-safety-ABM simulation.",
    )
    parser.add_argument("--city", choices=sorted(CITY_PROFILES.keys()), default="surat")
    parser.add_argument(
        "--site",
        choices=["qismat_chowck", "Akota_garden"],
        default=None,
        help="use a real OSM intersection as the simulation site",
    )
    parser.add_argument(
        "--arrivals-per-hour", type=float, default=0.0,
        help="PCU/hour; 0 = use --vehicle-count closed population. "
             "If set, engine spawns at this rate and removes exiting vehicles.",
    )
    parser.add_argument("--calibrated", action="store_true",
                        help="auto-set arrivals from calibrate.recommend_vehicles()")
    parser.add_argument(
        "--vehicle-count",
        type=int,
        default=None,
        help="number of agents to spawn (default: 4-vehicle demo)",
    )
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--behaviours",
        choices=_BEHAVIOURS_CHOICES,
        default="standard",
        help=(
            "behaviour stack: none (kinematic only), "
            "standard (default braking), calibrated (gentler braking)"
        ),
    )
    parser.add_argument("--warm-up", type=float, default=0.0)
    parser.add_argument("--conflict-radius", type=float, default=15.0)
    parser.add_argument("--ttc-threshold", type=float, default=5.0)
    parser.add_argument("--min-gap", type=float, default=2.0)
    parser.add_argument("--intersection-zone", type=float, default=10.0)
    parser.add_argument("--pet-threshold", type=float, default=5.0)
    parser.add_argument("--pet-zone", type=float, default=2.0,
                        help="PET conflict radius in metres around junction centre")
    parser.add_argument("--no-pet", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("output/conflicts.csv"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print resolved config and exit without simulating",
    )
    parser.add_argument(
        "--min-arm-length", type=float, default=5.0,
        help="filter OSM arms shorter than N metres (filters connector nodes)",
    )
    args = parser.parse_args(argv)

    if getattr(args, "calibrated", False):
        from surrogate_safety_abm.calibrate import recommend_vehicles
        _rec = recommend_vehicles(args.city, args.site, args.duration)
        args.arrivals_per_hour = _rec["arrivals_per_hour"]
        print(f"calibrated: {_rec['pcu_per_hour']} PCU/h "
              f"÷ {_rec['avg_pcu']} avg PCU → {_rec['arrivals_per_hour']} veh/h")

    city = CITY_PROFILES[args.city]
    if args.site is not None:
        import json
        manifest_path = Path("data/intersections/manifest.json")
        if not manifest_path.exists():
            for parent in [Path.cwd(), *Path.cwd().parents]:
                candidate = parent / "data" / "intersections" / "manifest.json"
                if candidate.exists():
                    manifest_path = candidate
                    break
        if not manifest_path.exists():
            print("error: manifest.json not found", file=sys.stderr)
            return 2
        manifest = json.loads(manifest_path.read_text())
        if args.site not in manifest:
            print(f"error: unknown site {args.site!r}", file=sys.stderr)
            return 2
        graphml = manifest_path.parent / f"{args.site}.graphml"
        intersection = Intersection.from_osm(
            graphml, manifest[args.site]["node_id"], intersection_id=args.site,
            min_arm_length_m=args.min_arm_length,
        )
    else:
        intersection = Intersection.four_legged(intersection_id=args.city)

    if args.arrivals_per_hour > 0.0:
        # Arrival process: engine spawns and removes vehicles.
        # Starting agents list is empty; engine pre-populates.
        agents: list[Agent] = []
    elif args.vehicle_count is not None:
        if args.vehicle_count < 1:
            print(
                f"--vehicle-count must be >= 1, got {args.vehicle_count}",
                file=sys.stderr,
            )
            return 2
        agents: list[Agent] = list(
            generate_agents(city, seed=args.seed, n_vehicles=args.vehicle_count,
                            intersection=intersection)
        )
    else:
        agents = _build_demo_agents()

    config = SimulationConfig(
        duration_s=args.duration,
        time_step_s=args.dt,
        warm_up_s=args.warm_up,
        conflict_radius_m=args.conflict_radius,
        ttc_threshold_s=args.ttc_threshold,
        min_gap_m=args.min_gap,
        intersection_zone_m=args.intersection_zone,
        arrivals_per_hour=args.arrivals_per_hour,
        pet_enabled=not args.no_pet,
        pet_threshold_s=args.pet_threshold,
        pet_conflict_radius_m=args.pet_zone,
    )

    try:
        behaviours = _resolve_behaviours(args.behaviours)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(f"city:             {city.name}")
        print(f"agents:           {len(agents)}")
        print(f"behaviours:       {[type(b).__name__ for b in behaviours]}")
        print(f"duration:         {config.duration_s}s (dt={config.time_step_s}s)")
        print(f"seed:             {args.seed}")
        print(f"conflict_radius:  {config.conflict_radius_m}m")
        print(f"ttc_threshold:    {config.ttc_threshold_s}s")
        print(f"out:              {args.out}")
        return 0

    engine = SimulationEngine(
        city=city,
        intersection=intersection,
        agents=agents,
        config=config,
        behaviours=behaviours,
    )
    result = engine.run()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "agent_a", "agent_b", "ttc_s", "drac_ms2", "distance_m"])
        for ev in result.recorder.conflicts:
            writer.writerow(
                [
                    ev.time_s,
                    ev.agent_a,
                    ev.agent_b,
                    ev.ttc_s,
                    ev.drac_ms2,
                    ev.distance_m,
                ]
            )

    pet_path = None
    if config.pet_enabled and result.recorder.pet_events:
        pet_path = args.out.with_name(args.out.stem + "_pet.csv")
        with pet_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "agent_a", "agent_b", "pet_s"])
            for ev in result.recorder.pet_events:
                w.writerow([ev.time_s, ev.agent_a, ev.agent_b, ev.pet_s])

    print(f"Simulation complete: {result.steps_completed} steps")
    print(f"  Conflict events: {len(result.recorder.conflicts)}")
    if config.pet_enabled:
        print(f"  PET events:      {len(result.recorder.pet_events)}")
    print(f"  Snapshots:       {len(result.recorder.snapshots)}")
    print(f"  Output:          {args.out}")
    return 0
