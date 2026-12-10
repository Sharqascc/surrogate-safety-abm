"""Calibration helper: reference volumes for Indian intersections.

Values are drawn from IRC:106-1990 and Indo-HCM 2018 typical peak-hour
volumes for urban plain-area roads. They are STARTING ESTIMATES — the paper
must replace them with observed peak-hour counts at the study sites.

Arrival-rate model:
    total_throughput  = arrivals_per_hour * duration_s / 3600
    fleet_at_any_time = arrivals_per_hour * dwell_s / 3600
    dwell_s ~= (2 * arm_length_m) / average_speed_mps
"""
from __future__ import annotations

import argparse
import json
import sys

# PCU = Passenger Car Unit; heterogeneous traffic (bikes/cars/autos) is
# normalized to PCU using the city's pcu_composition weights.
#
# Sourced from IRC:106-1990 Table 1 and Indo-HCM 2018 §7 (urban intersections).
# Confidence: "medium" = within ±30% of typical for this intersection class.
# Paper MUST cite observed counts, not these values.
REFERENCE_VOLUMES: dict[tuple[str, str], dict] = {
    # city, site -> reference
    ("vadodara", "qismat_chowck"): {
        "pcu_per_hour": 4000,
        "source": "Indo-HCM 2018 urban mixed (CBD-adjacent)",
        "confidence": "medium",
        "notes": "4-arm major junction, university + commercial catchment",
    },
    ("vadodara", "Akota_garden"): {
        "pcu_per_hour": 2500,
        "source": "Indo-HCM 2018 suburban residential",
        "confidence": "medium",
        "notes": "4-arm junction, residential + stadium catchment",
    },
    # City-level fallbacks for hypothetical sites
    ("vadodara", "*"): {
        "pcu_per_hour": 3000, "source": "Indo-HCM 2018 city mean",
        "confidence": "low", "notes": "city-level fallback",
    },
    ("surat", "*"): {
        "pcu_per_hour": 5000, "source": "IRC:106 CBD mean",
        "confidence": "low", "notes": "Surat CBD average",
    },
    ("ahmedabad", "*"): {
        "pcu_per_hour": 6000, "source": "IRC:106 CBD mean",
        "confidence": "low", "notes": "Ahmedabad CBD average",
    },
}


# Paper config derived from the tuning session (2026-12-08).
# Justification for each parameter documented inline; must be cited in Methods.
PAPER_DETECTION_CONFIG = {
    "conflict_radius_m": 60.0,
    "_radius_rationale": "60 m / 12 m/s (Vadodara v85) = 5.0 s TTC window. "
                         "Must exceed SLIGHT threshold (3 s) so SAFE class "
                         "is non-empty. Standard range 30-100 m (Pawar 2022).",
    "intersection_zone_m": 60.0,
    "_zone_rationale": "matches radius so zone filter doesn't truncate detection",
    "ttc_threshold_s": 5.0,
    "_ttc_rationale": "5 s window includes SAFE band (3-5 s); narrower windows "
                      "yield SAFE=0 which is inconsistent with the protocol.",
    "min_arm_length_m": 15.0,
    "_arm_rationale": "filters OSM connector nodes below 15 m; Qismat & Akota "
                      "both have <10 m artifact arms that place vehicles at centre.",
    "behaviours": "calibrated",
    "_behaviours_rationale": "kinematic mode reports collision potential (71% "
                             "SERIOUS); calibrated braking brings SERIOUS to "
                             "12-21%, matching literature range. Caveat: "
                             "braking thresholds (2.0s/1.0s) are literature-derived, "
                             "not field-calibrated (see FINDINGS #9).",
}


def _lookup(city: str, site: str | None) -> dict:
    """Resolve the reference volume for (city, site), falling back to city mean."""
    if site and (city, site) in REFERENCE_VOLUMES:
        return REFERENCE_VOLUMES[(city, site)]
    if (city, "*") in REFERENCE_VOLUMES:
        return REFERENCE_VOLUMES[(city, "*")]
    raise KeyError(f"no reference volume for city={city!r} site={site!r}")


def _avg_pcu(city: str) -> float:
    """Average PCU per vehicle for a city's composition mix.

    Vadodara mix (2W .45, 3W .10, car .30, HGV .10, bus .05) with PCU
    factors (.5, 1.5, 1.0, 3.0, 3.0) gives 1.125. Used to convert
    reference PCU/h volumes to vehicle counts.
    """
    from surrogate_safety_abm.agents.vehicle import VEHICLE_PCU
    from surrogate_safety_abm.config.city_profiles import CITY_PROFILES
    profile = CITY_PROFILES[city]
    return sum(share * VEHICLE_PCU[vt]
               for vt, share in profile.pcu_composition.items())


def recommend(
    city: str,
    site: str | None,
    duration_s: float = 3600.0,
    dwell_s: float = 20.0,
) -> dict:
    """Return recommended simulate parameters for a site.

    Args:
        city: City name (e.g. 'vadodara').
        site: Intersection id (e.g. 'qismat_chowck'), or None for city mean.
        duration_s: Simulation duration in seconds.
        dwell_s: Approximate time a vehicle spends in the 50m intersection
            region (2 * arm_length / speed). Default 20s.

    Returns:
        Dict with arrivals_per_hour, duration_s, expected_total_throughput,
        expected_fleet_size, source, confidence.
    """
    ref = _lookup(city, site)
    v = ref["pcu_per_hour"]
    total = v * duration_s / 3600.0
    fleet = v * dwell_s / 3600.0
    return {
        "city": city,
        "site": site,
        "arrivals_per_hour": v,
        "duration_s": duration_s,
        "dwell_s": dwell_s,
        "expected_total_throughput": round(total),
        "expected_fleet_size": round(fleet, 1),
        "source": ref["source"],
        "confidence": ref["confidence"],
        "notes": ref.get("notes", ""),
    }


def recommend_vehicles(
    city: str,
    site: str | None,
    duration_s: float = 3600.0,
    dwell_s: float = 20.0,
) -> dict:
    """recommend() but returning vehicle arrivals/h instead of PCU/h.

    Uses the city's ``pcu_composition`` and ``VEHICLE_PCU`` to compute
    average PCU per vehicle (Vadodara: 1.125), then divides the
    reference PCU/h by this factor. ``simulate --calibrated`` uses this
    so spawned vehicles match the published PCU target.
    """
    rec = recommend(city, site, duration_s, dwell_s)
    avg = _avg_pcu(city)
    rec["pcu_per_hour"] = rec["arrivals_per_hour"]
    rec["avg_pcu"] = round(avg, 3)
    rec["arrivals_per_hour"] = round(rec["arrivals_per_hour"] / avg)
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="surrogate-safety calibrate",
        description="Reference peak-hour volumes and recommended simulate parameters.",
    )
    ap.add_argument("--city", default="vadodara",
                    choices=["vadodara", "surat", "ahmedabad"])
    ap.add_argument("--site", default=None,
                    help="intersection id (e.g. qismat_chowck)")
    ap.add_argument("--duration", type=float, default=3600.0,
                    help="simulated duration in seconds (default 3600)")
    ap.add_argument("--dwell", type=float, default=20.0,
                    help="approx time in intersection region (s, default 20)")
    ap.add_argument("--raw-pcu", action="store_true",
                    help="Return arrivals as PCU/h (no vehicle conversion)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.raw_pcu:
            rec = recommend(args.city, args.site, args.duration, args.dwell)
        else:
            rec = recommend_vehicles(args.city, args.site, args.duration, args.dwell)
    except KeyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(rec, indent=2))
        return 0

    print(f"Calibration for {args.city}" + (f"/{args.site}" if args.site else ""))
    print(f"  arrival rate         : {rec['arrivals_per_hour']} PCU/hour")
    print(f"  source               : {rec['source']}")
    print(f"  confidence           : {rec['confidence']}")
    if rec["notes"]:
        print(f"  notes                : {rec['notes']}")
    print(f"  duration             : {rec['duration_s']:.0f}s")
    print(f"  expected throughput  : ~{rec['expected_total_throughput']} vehicles")
    print(f"  expected fleet       : ~{rec['expected_fleet_size']} at any moment")
    print()
    print("Recommended simulate flags:")
    print(f"  --city {args.city}" + (f" --site {args.site}" if args.site else "")
          + f" --arrivals-per-hour {rec['arrivals_per_hour']}"
          + f" --duration {rec['duration_s']:.0f}")
    print()
    print("NOTE: reference values must be validated against observed field counts")
    print("      before publishing.")
    return 0
