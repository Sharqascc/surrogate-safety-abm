"""City-driven scenario generation for simulations."""

from __future__ import annotations

import math

import numpy as np

from surrogate_safety_abm.agents import VehicleAgent, VehicleType
from surrogate_safety_abm.behaviour import (
    BehaviourModel,
    EvasiveBrakingModel,
    GapAcceptanceModel,
    sample_critical_gap_s,
    sample_speed_mps,
)
from surrogate_safety_abm.config.city_profiles import CityProfile
from surrogate_safety_abm.environment.intersection import Intersection
from surrogate_safety_abm.geometry import Vec2

_ARM_BASES: list[tuple[Vec2, float]] = [
    (Vec2(-60.0, 0.0), 0.0),  # west, heading east
    (Vec2(60.0, 0.0), math.pi),  # east, heading west
    (Vec2(0.0, -60.0), math.pi / 2.0),  # south, heading north
    (Vec2(0.0, 60.0), -math.pi / 2.0),  # north, heading south
]


def generate_one_agent(
    city: CityProfile,
    rng: "np.random.Generator",
    intersection: "Intersection | None",
    idx: int,
) -> VehicleAgent:
    """Generate a single VehicleAgent positioned on an arm heading inward.

    Used both by ``generate_agents`` (closed population) and by the engine's
    arrival process (one call per arrival).
    """
    import math
    types = list(city.pcu_composition.keys())
    weights = np.array([city.pcu_composition[t] for t in types], dtype=float)
    weights = weights / weights.sum()

    type_idx = int(rng.choice(len(types), p=weights))
    vehicle_type: VehicleType = types[type_idx]
    speed = sample_speed_mps(city, rng)
    gap = sample_critical_gap_s(city, rng)

    arm_ids = sorted(intersection.arms.keys()) if intersection is not None else None
    if intersection is not None and arm_ids:
        arm = intersection.arms[arm_ids[idx % len(arm_ids)]]
        d = float(rng.uniform(0.5 * arm.length_m, arm.length_m))
        position = Vec2(
            intersection.centre.x + d * math.cos(arm.angle_rad),
            intersection.centre.y + d * math.sin(arm.angle_rad),
        )
        heading = (arm.angle_rad + math.pi) % (2 * math.pi)
    else:
        base, heading = _ARM_BASES[idx % len(_ARM_BASES)]
        offset = float(rng.uniform(0.0, 30.0))
        position = Vec2(
            base.x + offset * math.cos(heading),
            base.y + offset * math.sin(heading),
        )

    return VehicleAgent(
        agent_id=f"v{idx + 1}",
        position=position, speed=speed, heading=heading,
        vehicle_type=vehicle_type,
        max_speed=max(speed, 16.7),
        target_speed=speed,
        critical_gap_s=gap,
    )


def generate_agents(
    city: CityProfile,
    seed: int,
    n_vehicles: int = 12,
    intersection: "Intersection | None" = None,
) -> list[VehicleAgent]:
    """Generate a closed fleet of n_vehicles at t=0.

    Backward-compatible wrapper. For arrival-process simulations, use
    ``generate_one_agent`` directly (engine calls it per arrival).
    """
    rng = np.random.default_rng(seed)
    return [generate_one_agent(city, rng, intersection, i) for i in range(n_vehicles)]

def standard_behaviours() -> list[BehaviourModel]:
    """Return the standard behaviour stack.

    GapAcceptanceModel then EvasiveBrakingModel. Neither uses city-profile
    parameters. Speeds and gap acceptance ARE city-parameterised; braking
    is not (uses EvasiveBrakingModel defaults).
    """
    return [GapAcceptanceModel(), EvasiveBrakingModel()]


