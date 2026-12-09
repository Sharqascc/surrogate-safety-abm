"""Discrete-time simulation engine with conflict detection.

The engine advances all agents at fixed time steps, records their
trajectories, and detects conflicts between pairs of agents that are
within a conflict radius and on a converging course.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, sin

from surrogate_safety_abm.agents.base import Agent
from surrogate_safety_abm.behaviour.base import BehaviourModel
from surrogate_safety_abm.config.city_profiles import CityProfile
from surrogate_safety_abm.environment.intersection import Intersection
from surrogate_safety_abm.simulation.recorder import ConflictEvent, Recorder
from surrogate_safety_abm.ssm import compute_drac, compute_ttc

DEFAULT_CONFLICT_RADIUS_M: float = 15.0
"""Default radius (metres) within which agent pairs are evaluated."""

DEFAULT_TTC_THRESHOLD_S: float = 5.0
"""Default TTC threshold (seconds) below which a conflict is recorded."""

DEFAULT_MIN_GAP_M: float = 2.0
"""Minimum gap (metres). Pairs closer than this are collisions,
not conflicts, and are excluded from SSM analysis."""


@dataclass
class SimulationConfig:
    """Time and detection parameters for a simulation run.

    Attributes:
        duration_s: Total simulation duration in seconds.
        time_step_s: Integration time step in seconds.
        warm_up_s: Warm-up period during which nothing is recorded.
        conflict_radius_m: Pairwise proximity threshold for detection.
        ttc_threshold_s: TTC below which a conflict event is recorded.
        min_gap_m: Minimum gap (m). Closer pairs are collisions,
            not conflicts, and are excluded from SSM analysis.
        intersection_zone_m: Half-side (m) of the square zone
            around the intersection centre. Only pairs with both
            agents inside are evaluated.
    """

    duration_s: float = 60.0
    time_step_s: float = 0.1
    warm_up_s: float = 0.0
    conflict_radius_m: float = DEFAULT_CONFLICT_RADIUS_M
    ttc_threshold_s: float = DEFAULT_TTC_THRESHOLD_S
    min_gap_m: float = DEFAULT_MIN_GAP_M
    intersection_zone_m: float = 10.0
    arrivals_per_hour: float = 0.0   # 0 = closed population
    arrivals_seed: int = 42
    pet_enabled: bool = True
    pet_threshold_s: float = 5.0
    pet_conflict_radius_m: float = 2.0
    min_speed_mps: float = 1.4

    def __post_init__(self) -> None:
        """Validate the configuration values."""
        if self.duration_s <= 0.0:
            raise ValueError("duration_s must be positive")
        if self.time_step_s <= 0.0:
            raise ValueError("time_step_s must be positive")
        if self.warm_up_s < 0.0:
            raise ValueError("warm_up_s must be non-negative")
        if self.warm_up_s >= self.duration_s:
            raise ValueError("warm_up_s must be less than duration_s")
        if self.conflict_radius_m <= 0.0:
            raise ValueError("conflict_radius_m must be positive")
        if self.ttc_threshold_s <= 0.0:
            raise ValueError("ttc_threshold_s must be positive")
        if self.min_gap_m < 0.0:
            raise ValueError("min_gap_m must be non-negative")
        if self.pet_threshold_s <= 0.0:
            raise ValueError("pet_threshold_s must be positive")
        if self.pet_conflict_radius_m < 0.0:
            raise ValueError("pet_conflict_radius_m must be non-negative")
        if self.min_speed_mps < 0.0:
            raise ValueError("min_speed_mps must be non-negative")
        if self.intersection_zone_m <= 0.0:
            raise ValueError("intersection_zone_m must be positive")


@dataclass
class SimulationResult:
    """Output of a completed simulation run."""

    config: SimulationConfig
    city: CityProfile
    intersection: Intersection
    recorder: Recorder
    steps_completed: int


def _closing_speed(a: Agent, b: Agent, gap: float) -> float:
    """Return the component of relative velocity along the a->b line.

    Positive values indicate the two agents are approaching each other.
    """
    if gap <= 1e-9:
        return 0.0
    ux = (b.position.x - a.position.x) / gap
    uy = (b.position.y - a.position.y) / gap
    va_proj = a.speed * (cos(a.heading) * ux + sin(a.heading) * uy)
    vb_proj = b.speed * (cos(b.heading) * ux + sin(b.heading) * uy)
    return va_proj - vb_proj


@dataclass
class SimulationEngine:
    """Discrete-time engine over a fixed set of agents at one intersection."""

    city: CityProfile
    intersection: Intersection
    agents: list[Agent] = field(default_factory=list)
    config: SimulationConfig = field(default_factory=SimulationConfig)
    behaviours: list[BehaviourModel] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate that agent identifiers are unique."""
        ids = [a.agent_id for a in self.agents]
        if len(ids) != len(set(ids)):
            raise ValueError("agent_id values must be unique")
        import numpy as _np
        self._rng = _np.random.default_rng(self.config.arrivals_seed)
        self._spawn_idx = len(self.agents)
        self._next_arrival_t = 0.0
        from collections import deque
        self._pet_recent_exits: deque = deque()
        self._pet_centre_inside: dict[str, bool] = {}

    def _step_agents(self, dt: float) -> None:
        for behaviour in self.behaviours:
            behaviour.apply(self.agents, self.intersection, dt)
        for agent in self.agents:
            agent.step(dt)

    @staticmethod
    def _pet_arm(px: float, py: float, cx: float, cy: float) -> str:
        dx, dy = px - cx, py - cy
        if abs(dx) >= abs(dy):
            return "E" if dx > 0 else "W"
        return "N" if dy > 0 else "S"

    def _detect_pet(self, time_s: float, recorder: Recorder) -> None:
        """Point-based PET (Cooper 1984): track crossings of a 2m circle at
        the junction centre. Excludes same-direction (following) and
        opposite-direction (parallel) traffic — only crossing paths count."""
        if not self.config.pet_enabled or self.config.pet_conflict_radius_m <= 0.0:
            return
        from surrogate_safety_abm.simulation.recorder import PETEvent
        _OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}
        cx = self.intersection.centre.x
        cy = self.intersection.centre.y
        r_sq = self.config.pet_conflict_radius_m ** 2
        dt_floor = 2.0 * self.config.time_step_s
        thresh = self.config.pet_threshold_s
        while self._pet_recent_exits and time_s - self._pet_recent_exits[0][0] > thresh:
            self._pet_recent_exits.popleft()
        for a in self.agents:
            dx = a.position.x - cx
            dy = a.position.y - cy
            inside = (dx * dx + dy * dy) <= r_sq
            was = self._pet_centre_inside.get(a.agent_id, False)
            if inside and not was:
                entry_arm = self._pet_arm(a.position.x, a.position.y, cx, cy)
                for exit_t, exit_id, exit_arm in reversed(self._pet_recent_exits):
                    pet = time_s - exit_t
                    if pet < dt_floor:
                        continue
                    if pet > thresh:
                        break
                    if exit_id == a.agent_id:
                        continue
                    if exit_arm == entry_arm or exit_arm == _OPP[entry_arm]:
                        continue
                    recorder.record_pet(PETEvent(
                        time_s=time_s, agent_a=exit_id,
                        agent_b=a.agent_id, pet_s=pet))
                    break
            elif not inside and was:
                exit_arm = self._pet_arm(a.position.x, a.position.y, cx, cy)
                self._pet_recent_exits.append((time_s, a.agent_id, exit_arm))
            self._pet_centre_inside[a.agent_id] = inside

    def _detect_conflicts(self, time_s: float, recorder: Recorder) -> None:
        n = len(self.agents)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = self.agents[i], self.agents[j]
                if a.speed < self.config.min_speed_mps or b.speed < self.config.min_speed_mps:
                    continue
                cx = self.intersection.centre.x
                cy = self.intersection.centre.y
                zone = self.config.intersection_zone_m
                if (
                    abs(a.position.x - cx) > zone
                    or abs(a.position.y - cy) > zone
                    or abs(b.position.x - cx) > zone
                    or abs(b.position.y - cy) > zone
                ):
                    continue
                gap = a.position.distance_to(b.position)
                if gap > self.config.conflict_radius_m:
                    continue
                if gap < self.config.min_gap_m:
                    # Physically overlapping pair: collision, not conflict.
                    continue
                rel_speed = _closing_speed(a, b, gap)
                ttc = compute_ttc(gap=gap, relative_speed=rel_speed)
                if not ttc.is_converging:
                    continue
                if ttc.ttc_seconds > self.config.ttc_threshold_s:
                    continue
                drac = compute_drac(gap=gap, relative_speed=rel_speed)
                recorder.record_conflict(
                    ConflictEvent(
                        time_s=time_s,
                        agent_a=a.agent_id,
                        agent_b=b.agent_id,
                        ttc_s=ttc.ttc_seconds,
                        drac_ms2=drac.drac_ms2,
                        distance_m=gap,
                    )
                )

    def run(self) -> SimulationResult:
        """Run to completion; closed-population or arrival-process per config."""
        dt = self.config.time_step_s
        total_steps = round(self.config.duration_s / dt)
        warmup_steps = round(self.config.warm_up_s / dt)
        recorder = Recorder()

        if self.config.arrivals_per_hour > 0:
            self._run_with_arrivals(recorder, dt, total_steps, warmup_steps)
        else:
            self._run_closed_population(recorder, dt, total_steps, warmup_steps)

        return SimulationResult(
            config=self.config,
            city=self.city,
            intersection=self.intersection,
            recorder=recorder,
            steps_completed=total_steps,
        )

    def _run_closed_population(self, recorder, dt, total_steps, warmup_steps):
        """All agents present at t=0; none arrive after (backward compat)."""
        for step in range(total_steps):
            time_s = (step + 1) * dt
            self._step_agents(dt)
            if step >= warmup_steps:
                recorder.record_step(time_s, self.agents)
                self._detect_conflicts(time_s, recorder)
                self._detect_pet(time_s, recorder)

    def _run_with_arrivals(self, recorder, dt, total_steps, warmup_steps):
        """Arrival process: vehicles enter at rate arrivals_per_hour.

        Deterministic spacing (one every 3600/V seconds). Vehicles leaving
        the intersection region are removed; new arrivals spawn on the arms
        heading inward. Fleet size reflects dwell time and rate.
        """
        from surrogate_safety_abm.simulation.scenario import generate_one_agent

        interval_s = 3600.0 / self.config.arrivals_per_hour
        # Minimal pre-population: 1 vehicle to avoid empty t=0.
        # Prior version pre-loaded 20s worth of arrivals, which created
        # a visible burst at t=0 (16 conflicts in first bucket, then
        # sparse). Minimal pre-pop lets traffic build naturally.
        pre_count = 1
        self._spawn_times: dict[str, float] = {}
        for _ in range(pre_count):
            a = generate_one_agent(
                self.city, self._rng, self.intersection, self._spawn_idx)
            self.agents.append(a)
            self._spawn_times[a.agent_id] = 0.0
            self._spawn_idx += 1

        max_dist = max(a.length_m for a in self.intersection.arms.values())
        max_dwell_s = 60.0  # cap; stopped agents can't accumulate past this
        centre = self.intersection.centre

        for step in range(total_steps):
            time_s = (step + 1) * dt
            self._step_agents(dt)

            self.agents = [
                a for a in self.agents
                if (a.position.distance_to(centre) < max_dist
                    and (time_s - self._spawn_times.get(a.agent_id, 0.0)) < max_dwell_s)
            ]

            while self._next_arrival_t <= time_s:
                a = generate_one_agent(
                    self.city, self._rng, self.intersection, self._spawn_idx)
                self.agents.append(a)
                self._spawn_times[a.agent_id] = time_s
                self._spawn_idx += 1
                self._next_arrival_t += interval_s

            if step >= warmup_steps:
                recorder.record_step(time_s, self.agents)
                self._detect_conflicts(time_s, recorder)
                self._detect_pet(time_s, recorder)

