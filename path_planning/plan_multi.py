#!/usr/bin/env python3
"""Plan static-safe routes for agents on a USD floor.

The default ``single_agent_static`` mode deliberately leaves moving-person
coordination to the downstream MotionBricks predictive controller.  The legacy
``fixed_speed_rvo`` mode remains available for comparisons and older workflows.
"""

from __future__ import annotations

import argparse
import bisect
import heapq
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from planning_core import (
    DEFAULT_MAX_CELLS,
    EPSILON,
    cell_to_world,
    erode_for_circle,
    load_floor,
    minimum_swept_point_distance,
    move_is_walkable,
    nearest_valid,
    rasterize,
    segment_is_clear,
    space_time_astar,
    trajectory_length,
    world_to_cell,
)


Point = tuple[float, float]

SUPPORTED_LOCOMOTION_STYLES = {
    "walk",
    "slow_walk",
    "hand_crawling",
    "walk_boxing",
    "elbow_crawling",
    "stealth_walk",
    "injured_walk",
    "walk_stealth",
    "walk_happy_dance",
    "walk_zombie",
    "walk_gun",
    "walk_scared",
    "walk_left",
    "walk_right",
}


@dataclass(frozen=True)
class AgentSpec:
    id: str
    radius: float
    start: Point
    goal: Point
    speed: float
    locomotion_style: str = "walk"


@dataclass(frozen=True)
class Motion:
    velocity: np.ndarray
    duration: float
    arrives: bool = False


@dataclass
class AgentState:
    spec: AgentSpec
    valid: np.ndarray
    actual_start: Point
    actual_goal: Point
    global_path: tuple[Point, ...]
    position: np.ndarray
    velocity: np.ndarray
    waypoint_index: int
    arrived: bool = False
    arrival_time: float | None = None
    avoidance_steps: int = 0
    coordination_events: int = 0


@dataclass(frozen=True)
class Settings:
    planning_mode: str
    clearance: float
    person_clearance: float
    g1_minimum_radius: float
    motionbricks_safety_padding: float
    clearance_preference_weight: float
    resolution: float
    time_step: float
    neighbor_distance: float
    time_horizon: float
    waypoint_tolerance: float
    goal_tolerance: float
    max_simulation_time: float
    deadlock_timeout: float
    snap_distance: float
    max_cells: int
    angular_samples: int


def _point(value: Any, label: str) -> Point:
    if not isinstance(value, list) or len(value) != 2:
        raise RuntimeError(f"{label} must be a JSON array [u, v].")
    try:
        point = (float(value[0]), float(value[1]))
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"{label} must contain two numbers.") from error
    if not all(math.isfinite(component) for component in point):
        raise RuntimeError(f"{label} must contain finite numbers.")
    return point


def load_scenario(path: Path) -> tuple[Path, list[AgentSpec], Settings, str | None, str | None]:
    if not path.is_file():
        raise RuntimeError(f"Scenario file does not exist: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read scenario JSON: {error}") from error
    if not isinstance(data, dict):
        raise RuntimeError("The scenario root must be a JSON object.")

    raw_usd = data.get("usd_file")
    if not isinstance(raw_usd, str) or not raw_usd.strip():
        raise RuntimeError("usd_file is required and must be a path string.")
    usd_path = Path(raw_usd)
    if not usd_path.is_absolute():
        usd_path = path.parent / usd_path
    if not usd_path.is_file():
        raise RuntimeError(f"USD file does not exist: {usd_path}")

    raw_agents = data.get("agents")
    if not isinstance(raw_agents, list) or not raw_agents:
        raise RuntimeError("agents must be a non-empty JSON array.")
    if "agent_count" not in data:
        raise RuntimeError("agent_count is required.")
    declared_count = data["agent_count"]
    if isinstance(declared_count, bool) or not isinstance(declared_count, int) or declared_count != len(raw_agents):
        raise RuntimeError("agent_count must equal the number of entries in agents.")

    agents: list[AgentSpec] = []
    ids: set[str] = set()
    for index, item in enumerate(raw_agents):
        label = f"agents[{index}]"
        if not isinstance(item, dict):
            raise RuntimeError(f"{label} must be a JSON object.")
        agent_id = str(item.get("id", index + 1)).strip()
        if not agent_id or agent_id in ids:
            raise RuntimeError(f"{label}.id must be non-empty and unique.")
        ids.add(agent_id)
        try:
            radius = float(item["radius"])
            if "speed" in item and "max_speed" in item:
                speed = float(item["speed"])
                legacy_speed = float(item["max_speed"])
                if not math.isclose(speed, legacy_speed, rel_tol=1e-9, abs_tol=1e-12):
                    raise RuntimeError(f"{label}.speed and legacy max_speed disagree.")
            elif "speed" in item:
                speed = float(item["speed"])
            else:
                speed = float(item["max_speed"])
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(f"{label} requires numeric radius and speed.") from error
        if not math.isfinite(radius) or radius <= 0 or not math.isfinite(speed) or speed <= 0:
            raise RuntimeError(f"{label}.radius and speed must be finite and positive.")
        locomotion_style = str(item.get("locomotion_style", "walk"))
        if locomotion_style not in SUPPORTED_LOCOMOTION_STYLES:
            raise RuntimeError(
                f"{label}.locomotion_style must be one of "
                f"{sorted(SUPPORTED_LOCOMOTION_STYLES)}, got {locomotion_style!r}."
            )
        agents.append(
            AgentSpec(
                id=agent_id,
                radius=radius,
                start=_point(item.get("start"), f"{label}.start"),
                goal=_point(item.get("goal"), f"{label}.goal"),
                speed=speed,
                locomotion_style=locomotion_style,
            )
        )

    def number(name: str, default: float, *, positive: bool = False) -> float:
        try:
            value = float(data.get(name, default))
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"{name} must be numeric.") from error
        if not math.isfinite(value) or (value <= 0 if positive else value < 0):
            qualifier = "positive" if positive else "non-negative"
            raise RuntimeError(f"{name} must be finite and {qualifier}.")
        return value

    try:
        max_cells = int(data.get("max_cells", DEFAULT_MAX_CELLS))
        angular_samples = int(data.get("angular_samples", 24))
    except (TypeError, ValueError) as error:
        raise RuntimeError("max_cells and angular_samples must be integers.") from error
    if max_cells <= 0 or angular_samples < 8:
        raise RuntimeError("max_cells must be positive and angular_samples must be at least 8.")

    planning_mode = str(data.get("planning_mode", "single_agent_static")).strip().lower()
    if planning_mode not in {"single_agent_static", "fixed_speed_rvo"}:
        raise RuntimeError("planning_mode must be 'single_agent_static' or 'fixed_speed_rvo'.")

    settings = Settings(
        planning_mode=planning_mode,
        # Leave room for the generated MB root to track a rounded path without
        # immediately entering the obstacle margin.
        clearance=number("clearance", 0.12),
        person_clearance=number("person_clearance", 0.08),
        g1_minimum_radius=number("g1_minimum_radius", 0.25, positive=True),
        motionbricks_safety_padding=number("motionbricks_safety_padding", 0.08),
        clearance_preference_weight=number("clearance_preference_weight", 0.75),
        resolution=number("resolution", 0.25, positive=True),
        time_step=number("time_step", 0.1, positive=True),
        neighbor_distance=number("neighbor_distance", 5.0, positive=True),
        time_horizon=number("time_horizon", 5.0, positive=True),
        waypoint_tolerance=number("waypoint_tolerance", 0.0),
        goal_tolerance=number("goal_tolerance", 0.0),
        max_simulation_time=number("max_simulation_time", 600.0, positive=True),
        deadlock_timeout=number("deadlock_timeout", 15.0, positive=True),
        snap_distance=number("snap_distance", 0.0),
        max_cells=max_cells,
        angular_samples=angular_samples,
    )
    if settings.neighbor_distance <= max(planning_radius(agent, settings) for agent in agents) * 2:
        raise RuntimeError(
            "neighbor_distance is too small; it must exceed two times the largest planning radius."
        )
    mesh_path = data.get("mesh_path")
    usdcat = data.get("usdcat")
    return usd_path, agents, settings, str(mesh_path) if mesh_path else None, str(usdcat) if usdcat else None


def planning_radius(spec: AgentSpec, settings: Settings) -> float:
    """Radius used by the planner after adding MotionBricks tracking margin.

    ``AgentSpec.radius`` remains the real/display body radius.  The extra
    ``motionbricks_safety_padding`` is only used during route planning and
    pairwise collision checks so MotionBricks can deviate slightly from the
    planned root path without immediately consuming all safety clearance.
    """
    return max(spec.radius, settings.g1_minimum_radius) + settings.motionbricks_safety_padding


def static_planning_radius(spec: AgentSpec, settings: Settings) -> float:
    """Radius used for static floor/obstacle erosion."""
    return planning_radius(spec, settings) + settings.clearance


def required_pair_distance(first: AgentSpec, second: AgentSpec, settings: Settings) -> float:
    """Minimum centre distance between two agents during planning."""
    return planning_radius(first, settings) + planning_radius(second, settings) + settings.person_clearance


def simplify_global_path(
    points: tuple[Point, ...], valid: np.ndarray, origin: np.ndarray, resolution: float
) -> tuple[Point, ...]:
    """Replace grid staircases with the farthest visible waypoint sequence."""
    if len(points) <= 2:
        return points
    simplified = [points[0]]
    start = 0
    while start < len(points) - 1:
        end = len(points) - 1
        while end > start + 1 and not segment_is_clear(valid, points[start], points[end], origin, resolution):
            end -= 1
        simplified.append(points[end])
        start = end
    return tuple(simplified)


def clearance_preferred_astar(
    valid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    preference_weight: float,
) -> list[tuple[int, int]]:
    """Find a short route that prefers the centre of available free space."""

    try:
        from scipy.ndimage import distance_transform_edt

        clearance_cells = distance_transform_edt(valid).astype(np.float64)
    except ImportError:
        clearance_cells = np.ones(valid.shape, dtype=np.float64)
    queue: list[tuple[float, float, int, tuple[int, int]]] = []
    sequence = 0
    heapq.heappush(queue, (math.dist(start, goal), 0.0, sequence, start))
    previous: dict[tuple[int, int], tuple[int, int]] = {}
    costs: dict[tuple[int, int], float] = {start: 0.0}
    closed: set[tuple[int, int]] = set()
    moves = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1),
    )
    while queue:
        _estimate, cost, _sequence, current = heapq.heappop(queue)
        if current in closed:
            continue
        closed.add(current)
        if current == goal:
            route = [current]
            while route[-1] != start:
                route.append(previous[route[-1]])
            return list(reversed(route))
        for dy, dx in moves:
            candidate = (current[0] + dy, current[1] + dx)
            if not move_is_walkable(valid, current, candidate):
                continue
            step = math.hypot(dx, dy)
            clearance = max(float(clearance_cells[candidate]), 1.0)
            # The penalty vanishes toward the corridor centre and never turns
            # this into a pure maximum-clearance detour.
            penalty = float(preference_weight) / (clearance * clearance)
            next_cost = cost + step + penalty
            if next_cost + EPSILON >= costs.get(candidate, math.inf):
                continue
            costs[candidate] = next_cost
            previous[candidate] = current
            sequence += 1
            heuristic = math.dist(candidate, goal)
            heapq.heappush(queue, (next_cost + heuristic, next_cost, sequence, candidate))
    raise RuntimeError("No static route connects this person's start and goal.")


def time_to_collision(relative_position: np.ndarray, relative_velocity: np.ndarray, radius: float) -> float:
    """First future time two linearly moving discs touch, or infinity."""
    c = float(np.dot(relative_position, relative_position)) - radius * radius
    if c <= 0:
        return 0.0
    a = float(np.dot(relative_velocity, relative_velocity))
    if a <= EPSILON:
        return math.inf
    b = 2.0 * float(np.dot(relative_position, relative_velocity))
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0:
        return math.inf
    first = (-b - math.sqrt(discriminant)) / (2.0 * a)
    return first if first >= 0 else math.inf


def predicted_minimum_distance(relative_position: np.ndarray, relative_velocity: np.ndarray, horizon: float) -> float:
    speed_squared = float(np.dot(relative_velocity, relative_velocity))
    if speed_squared <= EPSILON:
        closest_time = 0.0
    else:
        closest_time = min(horizon, max(0.0, -float(np.dot(relative_position, relative_velocity)) / speed_squared))
    return float(np.linalg.norm(relative_position + relative_velocity * closest_time))


def preferred_velocity(state: AgentState, settings: Settings) -> np.ndarray:
    if state.arrived:
        return np.zeros(2, dtype=float)
    position = state.position
    while state.waypoint_index < len(state.global_path) - 1:
        waypoint = np.asarray(state.global_path[state.waypoint_index], dtype=float)
        tolerance = max(
            settings.waypoint_tolerance,
            settings.resolution * 0.75,
            state.spec.speed * settings.time_step,
        )
        if float(np.linalg.norm(waypoint - position)) > tolerance:
            break
        state.waypoint_index += 1
    target = np.asarray(state.global_path[state.waypoint_index], dtype=float)
    delta = target - position
    distance = float(np.linalg.norm(delta))
    if distance <= EPSILON:
        return np.zeros(2, dtype=float)
    return delta / distance * state.spec.speed


def velocity_candidates(preferred: np.ndarray, current: np.ndarray, speed: float, angular_samples: int) -> list[np.ndarray]:
    """Return headings on a circle of exactly ``speed``; never return a wait."""
    base_angle = math.atan2(float(preferred[1]), float(preferred[0])) if np.linalg.norm(preferred) > EPSILON else 0.0
    candidates: list[np.ndarray] = [preferred.copy()]
    current_speed = float(np.linalg.norm(current))
    if current_speed > EPSILON:
        candidates.append(current / current_speed * speed)
    for angle_index in range(angular_samples):
        angle = base_angle + 2.0 * math.pi * angle_index / angular_samples
        direction = np.asarray((math.cos(angle), math.sin(angle)), dtype=float)
        candidates.append(direction * speed)
    unique: list[np.ndarray] = []
    seen: set[tuple[int, int]] = set()
    for velocity in candidates:
        magnitude = float(np.linalg.norm(velocity))
        if magnitude <= EPSILON:
            continue
        velocity = velocity / magnitude * speed
        key = (round(float(velocity[0]) * 1_000_000), round(float(velocity[1]) * 1_000_000))
        if key not in seen:
            seen.add(key)
            unique.append(velocity)
    return unique


def motion_endpoint(state: AgentState, motion: Motion, elapsed: float | None = None) -> np.ndarray:
    duration = motion.duration if elapsed is None else min(max(0.0, elapsed), motion.duration)
    return state.position + motion.velocity * duration


def motion_candidates(
    state: AgentState,
    preferred: np.ndarray,
    settings: Settings,
) -> list[Motion]:
    motions: list[Motion] = []
    goal_delta = np.asarray(state.actual_goal, dtype=float) - state.position
    goal_distance = float(np.linalg.norm(goal_delta))
    full_step_distance = state.spec.speed * settings.time_step
    if EPSILON < goal_distance <= full_step_distance + EPSILON:
        motions.append(
            Motion(
                velocity=goal_delta / goal_distance * state.spec.speed,
                duration=goal_distance / state.spec.speed,
                arrives=True,
            )
        )
    for velocity in velocity_candidates(preferred, state.velocity, state.spec.speed, settings.angular_samples):
        motions.append(Motion(velocity=velocity, duration=settings.time_step))
    return motions


def candidate_score(
    agent_index: int,
    candidate: Motion,
    preferred: np.ndarray,
    states: list[AgentState],
    preferred_velocities: list[np.ndarray],
    settings: Settings,
    priority_rank: dict[int, int] | None = None,
) -> float:
    state = states[agent_index]
    velocity = candidate.velocity
    score = float(np.dot(velocity - preferred, velocity - preferred))
    if float(np.linalg.norm(state.velocity)) > EPSILON:
        score += 0.12 * float(np.dot(velocity - state.velocity, velocity - state.velocity))
    if candidate.arrives:
        score -= state.spec.speed * state.spec.speed
    for other_index, other in enumerate(states):
        if other_index == agent_index:
            continue
        relative_position = other.position - state.position
        distance = float(np.linalg.norm(relative_position))
        if distance > settings.neighbor_distance:
            continue
        avoidance_weight = 1.0
        if priority_rank is not None:
            if priority_rank[agent_index] < priority_rank[other_index]:
                avoidance_weight = 0.05
            else:
                avoidance_weight = 1.5
        required = required_pair_distance(state.spec, other.spec, settings)
        relative_velocity = preferred_velocities[other_index] - velocity
        closest = predicted_minimum_distance(relative_position, relative_velocity, settings.time_horizon)
        if closest < required * 1.5:
            score += avoidance_weight * 8.0 * ((required * 1.5 - closest) / max(required, EPSILON)) ** 2
        collision_time = time_to_collision(relative_position, relative_velocity, required)
        if collision_time < settings.time_horizon:
            score += avoidance_weight * 12.0 * (settings.time_horizon - collision_time) / settings.time_horizon
            # A deterministic keep-right preference breaks symmetric head-on ties.
            cross = float(preferred[0] * velocity[1] - preferred[1] * velocity[0])
            if cross > 0:
                score += 0.03 * cross / max(state.spec.speed**2, EPSILON)
    return score


def motion_is_statically_safe(state: AgentState, motion: Motion, origin: np.ndarray, settings: Settings) -> bool:
    start = (float(state.position[0]), float(state.position[1]))
    end_vector = motion_endpoint(state, motion)
    end = (float(end_vector[0]), float(end_vector[1]))
    return segment_is_clear(state.valid, start, end, origin, settings.resolution)


def pair_motion_is_safe(
    first: AgentState,
    first_motion: Motion,
    second: AgentState,
    second_motion: Motion,
    settings: Settings,
) -> bool:
    split_times = sorted({0.0, first_motion.duration, second_motion.duration, settings.time_step})
    distance = math.inf
    for start_time, end_time in zip(split_times, split_times[1:]):
        first_start = motion_endpoint(first, first_motion, start_time)
        first_end = motion_endpoint(first, first_motion, end_time)
        second_start = motion_endpoint(second, second_motion, start_time)
        second_end = motion_endpoint(second, second_motion, end_time)
        distance = min(
            distance,
            minimum_swept_point_distance(
                tuple(first_start),
                tuple(first_end),
                tuple(second_start),
                tuple(second_end),
            ),
        )
    required = required_pair_distance(first.spec, second.spec, settings)
    return distance + 1e-7 >= required


def choose_velocities(
    states: list[AgentState],
    origin: np.ndarray,
    settings: Settings,
    simulation_step: int,
    priority_order: list[int] | None = None,
) -> tuple[list[Motion] | None, list[np.ndarray]]:
    # Keep right-of-way stable across frames. Rotating it every simulation step
    # makes reciprocal agents reverse their decisions and can create a livelock.
    del simulation_step
    priority = priority_order if priority_order is not None else list(range(len(states)))
    rank = {agent_index: order for order, agent_index in enumerate(priority)}
    preferred = [preferred_velocity(state, settings) for state in states]
    ranked: list[list[Motion]] = []
    for index, state in enumerate(states):
        if state.arrived:
            ranked.append([Motion(np.zeros(2, dtype=float), 0.0)])
            continue
        candidates = [
            candidate
            for candidate in motion_candidates(state, preferred[index], settings)
            if motion_is_statically_safe(state, candidate, origin, settings)
        ]
        if not candidates:
            return None, preferred
        candidates.sort(
            key=lambda candidate: candidate_score(
                index,
                candidate,
                preferred[index],
                states,
                preferred,
                settings,
                rank,
            )
        )
        ranked.append(candidates)

    selected = [candidates[0] for candidates in ranked]

    def compatible(agent_index: int, candidate: Motion) -> bool:
        return all(
            other_index == agent_index
            or pair_motion_is_safe(states[agent_index], candidate, states[other_index], selected[other_index], settings)
            for other_index in range(len(states))
        )

    for _ in range(max(1, len(states) * len(states) * 2)):
        conflict: tuple[int, int] | None = None
        for first in range(len(states)):
            for second in range(first + 1, len(states)):
                if not pair_motion_is_safe(states[first], selected[first], states[second], selected[second], settings):
                    conflict = (first, second)
                    break
            if conflict:
                break
        if conflict is None:
            return selected, preferred
        first, second = conflict
        changed = False
        for agent_index in sorted(conflict, key=lambda item: rank[item], reverse=True):
            for candidate in ranked[agent_index]:
                if candidate is selected[agent_index]:
                    continue
                if compatible(agent_index, candidate):
                    selected[agent_index] = candidate
                    changed = True
                    break
            if changed:
                break
        if not changed:
            return None, preferred
    return None, preferred


def validate_endpoint_separation(states: list[AgentState], settings: Settings) -> None:
    for first in range(len(states)):
        for second in range(first + 1, len(states)):
            required = required_pair_distance(states[first].spec, states[second].spec, settings)
            if math.dist(states[first].actual_start, states[second].actual_start) + EPSILON < required:
                raise RuntimeError(f"Start positions of {states[first].spec.id} and {states[second].spec.id} overlap.")
            if math.dist(states[first].actual_goal, states[second].actual_goal) + EPSILON < required:
                raise RuntimeError(
                    f"Goal positions of {states[first].spec.id} and {states[second].spec.id} overlap; "
                    "arrived agents remain at their goals."
                )


def build_states(
    specs: list[AgentSpec], settings: Settings, walkable: np.ndarray, origin: np.ndarray
) -> list[AgentState]:
    states: list[AgentState] = []
    valid_cache: dict[float, np.ndarray] = {}
    for spec in specs:
        effective_radius = static_planning_radius(spec, settings)
        cache_key = round(effective_radius, 12)
        if cache_key not in valid_cache:
            valid_cache[cache_key] = erode_for_circle(walkable, effective_radius, settings.resolution)
        valid = valid_cache[cache_key]
        try:
            start_cell = nearest_valid(
                valid,
                world_to_cell(spec.start, origin, settings.resolution, valid.shape),
                settings.snap_distance,
                settings.resolution,
            )
            goal_cell = nearest_valid(
                valid,
                world_to_cell(spec.goal, origin, settings.resolution, valid.shape),
                settings.snap_distance,
                settings.resolution,
            )
            if settings.planning_mode == "single_agent_static":
                cells = tuple(
                    clearance_preferred_astar(
                        valid,
                        start_cell,
                        goal_cell,
                        preference_weight=settings.clearance_preference_weight,
                    )
                )
            else:
                cells = tuple(space_time_astar(valid, start_cell, goal_cell, frozenset()))
        except RuntimeError as error:
            raise RuntimeError(
                f"Agent {spec.id} cannot connect start {spec.start} to goal {spec.goal} "
                f"with radius {spec.radius}, clearance {settings.clearance} "
                f"and motionbricks_safety_padding {settings.motionbricks_safety_padding}: {error}"
            ) from error
        raw_points = tuple(cell_to_world(cell, origin, settings.resolution) for cell in cells)
        global_path = simplify_global_path(raw_points, valid, origin, settings.resolution)
        actual_start, actual_goal = raw_points[0], raw_points[-1]
        states.append(
            AgentState(
                spec=spec,
                valid=valid,
                actual_start=actual_start,
                actual_goal=actual_goal,
                global_path=global_path,
                position=np.asarray(actual_start, dtype=float),
                velocity=np.zeros(2, dtype=float),
                waypoint_index=min(1, len(global_path) - 1),
                arrived=math.dist(actual_start, actual_goal) <= max(settings.goal_tolerance, settings.resolution * 0.35),
            )
        )
    validate_endpoint_separation(states, settings)
    return states


def trajectory_record(
    time_seconds: float,
    state: AgentState,
    preferred: np.ndarray,
    action: str,
    motion: Motion | None = None,
) -> dict[str, Any]:
    velocity = motion.velocity if motion is not None else state.velocity
    return {
        "time_seconds": time_seconds,
        "position": [float(state.position[0]), float(state.position[1])],
        "velocity": [float(velocity[0]), float(velocity[1])],
        "speed": float(np.linalg.norm(velocity)),
        "motion_duration_seconds": motion.duration if motion is not None else 0.0,
        "preferred_velocity": [float(preferred[0]), float(preferred[1])],
        "action": action,
    }


def simulate_independent(
    states: list[AgentState], settings: Settings
) -> tuple[list[list[dict[str, Any]]], str, int]:
    """Sample each static A* route independently at the requested constant speed.

    These trajectories are navigation intentions, not a claim of multi-agent
    safety.  Dynamic coordination is intentionally deferred until the actual
    MotionBricks root states are available.
    """

    trajectories: list[list[dict[str, Any]]] = []
    maximum_steps = 0
    for state in states:
        points = np.asarray(state.global_path, dtype=np.float64)
        if len(points) == 1:
            state.position = points[0].copy()
            state.arrived = True
            state.arrival_time = 0.0
            trajectories.append([trajectory_record(0.0, state, np.zeros(2), "arrived")])
            continue

        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        arc_lengths = np.concatenate([[0.0], np.cumsum(segment_lengths)])
        total_length = float(arc_lengths[-1])
        duration = total_length / state.spec.speed
        regular_times = np.arange(0.0, duration, settings.time_step, dtype=np.float64)
        # Include every polyline corner time. Otherwise one validation sample
        # can cut across a corner and its straight chord appears slower than
        # the actual constant-speed travel along the route.
        corner_times = arc_lengths / state.spec.speed
        times = np.unique(np.concatenate([regular_times, corner_times, [duration]]))
        records: list[dict[str, Any]] = []
        for sample_index, time_seconds in enumerate(times):
            distance = min(float(time_seconds) * state.spec.speed, total_length)
            segment_index = min(
                int(np.searchsorted(arc_lengths, distance, side="right") - 1),
                len(segment_lengths) - 1,
            )
            segment_index = max(segment_index, 0)
            length = float(segment_lengths[segment_index])
            fraction = 0.0 if length <= EPSILON else (distance - arc_lengths[segment_index]) / length
            position = points[segment_index] + (points[segment_index + 1] - points[segment_index]) * fraction
            direction = points[segment_index + 1] - points[segment_index]
            direction_norm = float(np.linalg.norm(direction))
            velocity = (
                np.zeros(2, dtype=np.float64)
                if direction_norm <= EPSILON
                else direction / direction_norm * state.spec.speed
            )
            state.position = position.copy()
            state.velocity = velocity.copy()
            arrives = sample_index == len(times) - 1
            motion_duration = (
                0.0 if sample_index == 0 else float(time_seconds - times[sample_index - 1])
            )
            records.append(
                trajectory_record(
                    float(time_seconds),
                    state,
                    velocity,
                    "arrived" if arrives else ("start" if sample_index == 0 else "move"),
                    Motion(velocity=velocity, duration=motion_duration, arrives=arrives),
                )
            )
        state.position = np.asarray(state.actual_goal, dtype=np.float64)
        state.velocity = np.zeros(2, dtype=np.float64)
        state.arrived = True
        state.arrival_time = duration
        trajectories.append(records)
        maximum_steps = max(maximum_steps, max(0, len(records) - 1))
    return trajectories, "all_static_routes_sampled", maximum_steps


def simulate(
    states: list[AgentState], origin: np.ndarray, settings: Settings
) -> tuple[list[list[dict[str, Any]]], str, int]:
    trajectories: list[list[dict[str, Any]]] = [
        [trajectory_record(0.0, state, np.zeros(2, dtype=float), "arrived" if state.arrived else "start")]
        for state in states
    ]
    for state in states:
        if state.arrived:
            state.arrival_time = 0.0
    max_steps = int(math.ceil(settings.max_simulation_time / settings.time_step))
    deadlock_steps = max(1, int(math.ceil(settings.deadlock_timeout / settings.time_step)))
    priority_order = list(range(len(states)))
    goal_distances = [math.dist(tuple(state.position), state.actual_goal) for state in states]
    best_goal_distances = goal_distances.copy()
    last_progress_steps = [0 for _ in states]
    progress_epsilon = max(1e-3, settings.resolution * 0.25)
    next_coordination_step = deadlock_steps

    for simulation_step in range(max_steps):
        if all(state.arrived for state in states):
            return trajectories, "all_agents_arrived", simulation_step
        selected, preferred = choose_velocities(
            states,
            origin,
            settings,
            simulation_step,
            priority_order,
        )
        if selected is None:
            return trajectories, "no_constant_speed_motion_available", simulation_step
        step_start = simulation_step * settings.time_step
        for index, state in enumerate(states):
            if state.arrived:
                continue
            motion = selected[index]
            state.velocity = motion.velocity
            state.position = motion_endpoint(state, motion)
            goal_distance = float(np.linalg.norm(np.asarray(state.actual_goal) - state.position))
            goal_distances[index] = goal_distance
            if goal_distance <= best_goal_distances[index] - progress_epsilon:
                best_goal_distances[index] = goal_distance
                last_progress_steps[index] = simulation_step + 1
            deviation = float(np.linalg.norm(motion.velocity - preferred[index]))
            if motion.arrives:
                state.position = np.asarray(state.actual_goal, dtype=float)
                state.arrived = True
                state.arrival_time = step_start + motion.duration
                action = "arrived"
            elif deviation > max(0.05, 0.1 * state.spec.speed):
                action = "avoid"
                state.avoidance_steps += 1
            else:
                action = "move"
            record_time = step_start + motion.duration
            trajectories[index].append(trajectory_record(record_time, state, preferred[index], action, motion))
            if state.arrived:
                state.velocity = np.zeros(2, dtype=float)

        current_step = simulation_step + 1
        stalled = [
            index
            for index, state in enumerate(states)
            if not state.arrived and current_step - last_progress_steps[index] >= deadlock_steps
        ]
        if stalled and current_step >= next_coordination_step:
            # Promote a different stalled agent and hold that decision for a
            # complete timeout window. This breaks spatial loops without the
            # frame-to-frame priority oscillation that caused the old jitter.
            current_leader = next((index for index in priority_order if not states[index].arrived), None)
            stalled_by_age = sorted(
                stalled,
                key=lambda index: (current_step - last_progress_steps[index], -index),
                reverse=True,
            )
            promoted = stalled_by_age[0]
            if promoted == current_leader and len(stalled_by_age) > 1:
                promoted = stalled_by_age[1]
            priority_order = [promoted] + [index for index in priority_order if index != promoted]
            states[promoted].coordination_events += 1
            for index in stalled:
                last_progress_steps[index] = current_step
                best_goal_distances[index] = goal_distances[index]
            next_coordination_step = current_step + deadlock_steps
    return trajectories, "maximum_simulation_time_reached", max_steps


def trajectory_position_at(trajectory: list[dict[str, Any]], time_seconds: float) -> tuple[float, float]:
    times = [float(record["time_seconds"]) for record in trajectory]
    upper = bisect.bisect_right(times, time_seconds)
    if upper <= 0:
        return tuple(float(value) for value in trajectory[0]["position"])
    if upper >= len(trajectory):
        return tuple(float(value) for value in trajectory[-1]["position"])
    first = trajectory[upper - 1]
    second = trajectory[upper]
    start_time = float(first["time_seconds"])
    end_time = float(second["time_seconds"])
    fraction = (time_seconds - start_time) / max(end_time - start_time, EPSILON)
    return tuple(
        float(first["position"][axis])
        + (float(second["position"][axis]) - float(first["position"][axis])) * fraction
        for axis in range(2)
    )


def validate_trajectories(
    states: list[AgentState], trajectories: list[list[dict[str, Any]]], origin: np.ndarray, settings: Settings
) -> dict[str, Any]:
    static_safe = True
    constant_speed_safe = True
    for state, trajectory in zip(states, trajectories):
        for first, second in zip(trajectory, trajectory[1:]):
            start = tuple(float(value) for value in first["position"])
            end = tuple(float(value) for value in second["position"])
            static_safe &= segment_is_clear(state.valid, start, end, origin, settings.resolution)
            elapsed = float(second["time_seconds"]) - float(first["time_seconds"])
            segment_speed = math.dist(start, end) / max(elapsed, EPSILON)
            constant_speed_safe &= elapsed > EPSILON and math.isclose(
                segment_speed,
                state.spec.speed,
                rel_tol=1e-7,
                abs_tol=1e-7,
            )
            constant_speed_safe &= math.isclose(
                float(second["speed"]),
                state.spec.speed,
                rel_tol=1e-7,
                abs_tol=1e-7,
            )

    pair_results: list[dict[str, Any]] = []
    all_people_safe = True
    minimum_overall = math.inf
    for first_index in range(len(states)):
        for second_index in range(first_index + 1, len(states)):
            minimum = math.inf
            first_path, second_path = trajectories[first_index], trajectories[second_index]
            event_times = sorted(
                {float(record["time_seconds"]) for record in first_path}
                | {float(record["time_seconds"]) for record in second_path}
            )
            for start_time, end_time in zip(event_times, event_times[1:]):
                minimum = min(
                    minimum,
                    minimum_swept_point_distance(
                        trajectory_position_at(first_path, start_time),
                        trajectory_position_at(first_path, end_time),
                        trajectory_position_at(second_path, start_time),
                        trajectory_position_at(second_path, end_time),
                    ),
                )
            if not math.isfinite(minimum):
                minimum = math.dist(tuple(first_path[0]["position"]), tuple(second_path[0]["position"]))
            required = required_pair_distance(states[first_index].spec, states[second_index].spec, settings)
            safe = minimum + 1e-7 >= required
            all_people_safe &= safe
            minimum_overall = min(minimum_overall, minimum)
            pair_results.append(
                {
                    "agents": [states[first_index].spec.id, states[second_index].spec.id],
                    "minimum_center_distance": minimum,
                    "required_center_distance": required,
                    "collision_free": safe,
                }
            )
    if not pair_results:
        minimum_overall = None
    return {
        "collision_free": bool(static_safe and constant_speed_safe and all_people_safe),
        "static_collision_free": bool(static_safe),
        "constant_speed_respected": bool(constant_speed_safe),
        "speed_limits_respected": bool(constant_speed_safe),
        "agent_collision_free": bool(all_people_safe),
        "minimum_agent_distance": minimum_overall,
        "pairs": pair_results,
    }


def save_debug_map(output: Path, walkable: np.ndarray) -> Path | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    image = np.zeros((*walkable.shape, 3), dtype=np.uint8)
    image[:] = (40, 46, 52)
    image[walkable] = (242, 245, 244)
    path = output / "debug_map.png"
    Image.fromarray(image[::-1], mode="RGB").save(path)
    return path


def make_result(
    usd_path: Path,
    floor: Any,
    states: list[AgentState],
    trajectories: list[list[dict[str, Any]]],
    termination_reason: str,
    simulation_steps: int,
    validation: dict[str, Any],
    walkable: np.ndarray,
    origin: np.ndarray,
    settings: Settings,
) -> dict[str, Any]:
    agents: list[dict[str, Any]] = []
    unarrived_agents: list[dict[str, Any]] = []
    for state, trajectory in zip(states, trajectories):
        speeds = [float(record["speed"]) for record in trajectory]
        moving_speeds = [speed for speed in speeds if speed > 1e-7]
        actual_points = [tuple(record["position"]) for record in trajectory]
        final_position = actual_points[-1]
        final_distance_to_goal = math.dist(final_position, state.actual_goal)
        global_path_length = trajectory_length(state.global_path)
        actual_path_length = trajectory_length(actual_points)
        if not state.arrived:
            unarrived_agents.append(
                {
                    "id": state.spec.id,
                    "final_position": list(final_position),
                    "actual_goal": list(state.actual_goal),
                    "distance_to_goal": final_distance_to_goal,
                    "avoidance_steps": state.avoidance_steps,
                    "coordination_events": state.coordination_events,
                }
            )
        agents.append(
            {
                "id": state.spec.id,
                "radius": state.spec.radius,
                "locomotion_style": state.spec.locomotion_style,
                "planning_radius": planning_radius(state.spec, settings),
                "speed": state.spec.speed,
                "requested_start": list(state.spec.start),
                "requested_goal": list(state.spec.goal),
                "actual_start": list(state.actual_start),
                "actual_goal": list(state.actual_goal),
                "global_path": [list(point) for point in state.global_path],
                "global_path_length": global_path_length,
                "trajectory": trajectory,
                "arrived": state.arrived,
                "arrival_time_seconds": state.arrival_time,
                "final_position": list(final_position),
                "final_distance_to_goal": final_distance_to_goal,
                "path_length": actual_path_length,
                "extra_path_length": actual_path_length - global_path_length,
                "path_stretch_ratio": actual_path_length / max(global_path_length, EPSILON),
                "avoidance_steps": state.avoidance_steps,
                "coordination_events": state.coordination_events,
                "waiting_steps": 0,
                "average_moving_speed": sum(moving_speeds) / len(moving_speeds) if moving_speeds else 0.0,
                "maximum_actual_speed": max(speeds, default=0.0),
                "minimum_moving_speed": min(moving_speeds, default=0.0),
            }
        )
    total_time = max(float(trajectory[-1]["time_seconds"]) for trajectory in trajectories)
    planner_stage_safe = bool(
        validation["static_collision_free"] and validation["constant_speed_respected"]
    )
    success = all(state.arrived for state in states) and (
        planner_stage_safe
        if settings.planning_mode == "single_agent_static"
        else validation["collision_free"]
    )
    total_global_path_length = sum(agent["global_path_length"] for agent in agents)
    total_path_length = sum(agent["path_length"] for agent in agents)
    return {
        "success": success,
        "planner": (
            "global-a-star-single-agent-static"
            if settings.planning_mode == "single_agent_static"
            else "global-a-star-plus-fixed-speed-direction-only-rvo"
        ),
        "planning_mode": settings.planning_mode,
        "local_avoidance": (
            "delegated-to-downstream-motionbricks-predictive-controller"
            if settings.planning_mode == "single_agent_static"
            else "deterministic fixed-speed sampled reciprocal velocity obstacle approximation"
        ),
        "motion_model": "fixed-speed-direction-only",
        "intermediate_waiting_allowed": False,
        "official_rvo2_binding": False,
        "termination_reason": termination_reason,
        "usd_file": str(usd_path.resolve()),
        "floor_meshes": floor.source_meshes,
        "up_axis": floor.up_axis,
        "coordinate_axes": list(floor.horizontal_axes),
        "agent_count": len(states),
        "clearance": settings.clearance,
        "person_clearance": settings.person_clearance,
        "g1_minimum_radius": settings.g1_minimum_radius,
        "motionbricks_safety_padding": settings.motionbricks_safety_padding,
        "clearance_preference_weight": settings.clearance_preference_weight,
        "resolution": settings.resolution,
        "time_step_seconds": settings.time_step,
        "total_time_seconds": total_time,
        "simulation_steps": simulation_steps,
        "neighbor_distance": settings.neighbor_distance,
        "time_horizon": settings.time_horizon,
        "coordination_strategy": (
            "downstream-actual-motionbricks-state-prediction"
            if settings.planning_mode == "single_agent_static"
            else "stable-priority-direction-only-with-progress-based-livelock-recovery"
        ),
        "grid_origin": {"u": float(origin[0]), "v": float(origin[1])},
        "grid_size": {"width": int(walkable.shape[1]), "height": int(walkable.shape[0])},
        "total_global_path_length": total_global_path_length,
        "total_path_length": total_path_length,
        "path_stretch_ratio": total_path_length / max(total_global_path_length, EPSILON),
        "unarrived_agents": unarrived_agents,
        "validation": validation,
        "planner_stage_safe": planner_stage_safe,
        "static_map": {
            "encoding": "row-major-1-walkable-0-blocked",
            "origin_xy": [float(origin[0]), float(origin[1])],
            "resolution": float(settings.resolution),
            "width": int(walkable.shape[1]),
            "height": int(walkable.shape[0]),
            "walkable_rows": [
                "".join("1" if value else "0" for value in row)
                for row in walkable
            ],
        },
        "agents": agents,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan multiple circular agents using global paths and RVO-style local avoidance.")
    parser.add_argument("--scenario", required=True, type=Path, help="JSON file containing the USD path, agents, and settings.")
    parser.add_argument("--output", type=Path, default=Path("multi_output"), help="Output folder for paths.json and debug_map.png.")
    return parser.parse_args()


def plan_scenario(scenario_path: Path, output: Path) -> dict[str, Any]:
    """Run one scenario and write its machine-readable and map outputs."""
    planning_started = time.perf_counter()
    usd_path, specs, settings, mesh_path, usdcat = load_scenario(scenario_path)
    floor = load_floor(usd_path, mesh_path, usdcat)
    padding = settings.resolution
    walkable, origin = rasterize(floor.triangles, settings.resolution, padding, settings.max_cells)
    states = build_states(specs, settings, walkable, origin)
    if settings.planning_mode == "single_agent_static":
        trajectories, termination_reason, simulation_steps = simulate_independent(states, settings)
    else:
        trajectories, termination_reason, simulation_steps = simulate(states, origin, settings)
    validation = validate_trajectories(states, trajectories, origin, settings)
    result = make_result(
        usd_path,
        floor,
        states,
        trajectories,
        termination_reason,
        simulation_steps,
        validation,
        walkable,
        origin,
        settings,
    )
    result["planning_runtime_seconds"] = time.perf_counter() - planning_started
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "paths.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    save_debug_map(output, walkable)
    return result


def main() -> int:
    args = parse_args()
    result = plan_scenario(args.scenario, args.output)
    json_path = args.output / "paths.json"
    map_path = args.output / "debug_map.png"
    print(f"Success: {result['success']}")
    print(f"Termination: {result['termination_reason']}")
    print(f"Agents: {result['agent_count']}, simulated time: {result['total_time_seconds']:.2f} s")
    print(f"Continuous collision validation: {result['validation']['collision_free']}")
    if result["unarrived_agents"]:
        print("Unarrived agents:")
        for agent in result["unarrived_agents"]:
            print(
                f"  {agent['id']}: distance_to_goal={agent['distance_to_goal']:.3f}, "
                f"final_position=({agent['final_position'][0]:.3f}, {agent['final_position'][1]:.3f})"
            )
    print(f"Paths: {json_path}")
    if map_path.is_file():
        print(f"Debug map: {map_path}")
    return 0 if result["success"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
