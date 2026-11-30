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


def generate_agents(
    city: CityProfile,
    seed: int,
    n_vehicles: int = 12,
    intersection: "Intersection | None" = None,
) -> list[VehicleAgent]:
    """Generate a heterogeneous fleet for a given city profile.

    Vehicle types are drawn from ``city.pcu_composition``; speeds and
    critical gaps are sampled from the city's v85 and gap distributions.

    Args:
        city: City profile driving the sampling distributions.
        seed: RNG seed for reproducibility.
        n_vehicles: Number of vehicles to generate.

    Returns:
        A list of :class:`VehicleAgent` positioned on the four arms.
    """
    rng = np.random.default_rng(seed)
    types = list(city.pcu_composition.keys())
    weights = np.array([city.pcu_composition[t] for t in types], dtype=float)
    weights = weights / weights.sum()

    agents: list[VehicleAgent] = []
    arm_ids = sorted(intersection.arms.keys()) if intersection is not None else None
    for idx in range(n_vehicles):
        type_idx = int(rng.choice(len(types), p=weights))
        vehicle_type: VehicleType = types[type_idx]
        speed = sample_speed_mps(city, rng)
        gap = sample_critical_gap_s(city, rng)
        if intersection is not None and arm_ids:
            # Place agent on a real OSM arm: outward at distance d in
            # [0.5*L, L], heading INTO the intersection (angle_rad + pi).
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
        # The sampled speed can exceed VehicleAgent's default max_speed
        # of 16.7 m/s (~60 km/h): sample_speed_mps clips to 1.1 * v85,
        # and Ahmedabad's v85 = 55 km/h gives an upper clip of 16.81 m/s.
        # Raise max_speed to at least the sampled speed so the agent can
        # carry its profile-calibrated cruise speed without violating
        # __post_init__'s "initial speed <= max_speed" invariant.
        agents.append(
            VehicleAgent(
                agent_id=f"v{idx + 1}",
                position=position,
                speed=speed,
                heading=heading,
                vehicle_type=vehicle_type,
                max_speed=max(speed, 16.7),
                target_speed=speed,
                critical_gap_s=gap,
            )
        )
    return agents


def make_city_behaviours(city: CityProfile) -> list[BehaviourModel]:
    """Return the standard behaviour stack for a city simulation.

    Args:
        city: City profile (currently used to configure yield deceleration).

    Returns:
        A list of behaviour models in execution order.
    """
    del city  # deceleration currently uses model defaults
    return [
        GapAcceptanceModel(),
        EvasiveBrakingModel(),
    ]
