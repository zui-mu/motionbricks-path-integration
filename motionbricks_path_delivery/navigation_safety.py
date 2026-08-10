"""Safety filtering for MotionBricks navigation controls.

This module does not modify MotionBricks poses or model outputs.  It filters
short-horizon navigation intentions before they are sent to the official
generator.  Static safety comes from the same walkable grid used by the path
planner; dynamic safety uses predicted disc occupancy for all active agents.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


EPSILON = 1e-8


def _unit(vector: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64).reshape(2)
    norm = float(np.linalg.norm(value))
    if norm > EPSILON:
        return value / norm
    if fallback is None:
        return np.asarray([1.0, 0.0], dtype=np.float64)
    fallback_value = np.asarray(fallback, dtype=np.float64).reshape(2)
    fallback_norm = float(np.linalg.norm(fallback_value))
    if fallback_norm > EPSILON:
        return fallback_value / fallback_norm
    return np.asarray([1.0, 0.0], dtype=np.float64)


def _rotate(vector: np.ndarray, angle_radians: float) -> np.ndarray:
    cosine = math.cos(float(angle_radians))
    sine = math.sin(float(angle_radians))
    x, y = np.asarray(vector, dtype=np.float64).reshape(2)
    return np.asarray([cosine * x - sine * y, sine * x + cosine * y], dtype=np.float64)


@dataclass(frozen=True)
class NavigationIntent:
    """One agent's nominal short-horizon control before safety filtering."""

    agent_id: str
    position_xy: np.ndarray
    # Measured root velocity from the already generated MotionBricks frames.
    # This is deliberately not the requested target velocity: the difference
    # between the two is what lets the predictor account for locomotion lag.
    velocity_xy: np.ndarray
    movement_direction: np.ndarray
    facing_direction: np.ndarray
    target_position: np.ndarray
    target_speed: float
    body_radius: float
    is_stationary_obstacle: bool = False
    locomotion_style: str = "walk"


@dataclass(frozen=True)
class SafetyDecision:
    """A filtered control and the reason for any intervention."""

    intent: NavigationIntent
    speed_scale: float = 1.0
    heading_offset_degrees: float = 0.0
    static_clearance_meters: float | None = None
    dynamic_clearance_meters: float | None = None
    reason: str = "nominal"


@dataclass(frozen=True)
class StaticSafetyMap:
    """World-aligned walkable grid exported by the path planner."""

    walkable: np.ndarray
    origin_xy: np.ndarray
    resolution: float
    clearance_meters: np.ndarray

    @classmethod
    def from_paths_document(cls, document: Mapping) -> "StaticSafetyMap | None":
        payload = document.get("static_map") if isinstance(document, Mapping) else None
        if not isinstance(payload, Mapping):
            return None
        rows = payload.get("walkable_rows")
        if not isinstance(rows, list) or not rows:
            return None
        width = int(payload.get("width", len(str(rows[0]))))
        if width <= 0 or any(not isinstance(row, str) or len(row) != width for row in rows):
            raise ValueError("static_map.walkable_rows has inconsistent row widths")
        walkable = np.asarray([[character == "1" for character in row] for row in rows], dtype=np.bool_)
        origin = payload.get("origin_xy")
        if not isinstance(origin, (list, tuple)) or len(origin) != 2:
            raise ValueError("static_map.origin_xy must contain two numbers")
        resolution = float(payload.get("resolution", 0.0))
        if resolution <= 0.0:
            raise ValueError("static_map.resolution must be positive")
        clearance = _distance_to_blocked(walkable, resolution)
        return cls(
            walkable=walkable,
            origin_xy=np.asarray(origin, dtype=np.float64),
            resolution=resolution,
            clearance_meters=clearance,
        )

    @classmethod
    def from_paths_json(cls, path: Path | str) -> "StaticSafetyMap | None":
        with Path(path).open("r", encoding="utf-8-sig") as handle:
            return cls.from_paths_document(json.load(handle))

    def _fractional_cell(self, world_xy: np.ndarray) -> tuple[float, float]:
        point = np.asarray(world_xy, dtype=np.float64).reshape(2)
        column = (point[0] - self.origin_xy[0]) / self.resolution - 0.5
        row = (point[1] - self.origin_xy[1]) / self.resolution - 0.5
        return float(row), float(column)

    def clearance_at(self, world_xy: np.ndarray) -> float:
        """Bilinearly sample distance to the nearest blocked cell or map edge."""

        row, column = self._fractional_cell(world_xy)
        height, width = self.walkable.shape
        if row < 0.0 or column < 0.0 or row > height - 1 or column > width - 1:
            return 0.0
        row0 = int(math.floor(row))
        col0 = int(math.floor(column))
        row1 = min(row0 + 1, height - 1)
        col1 = min(col0 + 1, width - 1)
        fy = row - row0
        fx = column - col0
        top = self.clearance_meters[row0, col0] * (1.0 - fx) + self.clearance_meters[row0, col1] * fx
        bottom = self.clearance_meters[row1, col0] * (1.0 - fx) + self.clearance_meters[row1, col1] * fx
        return float(top * (1.0 - fy) + bottom * fy)

    def segment_min_clearance(
        self,
        start_xy: np.ndarray,
        end_xy: np.ndarray,
        *,
        sample_spacing: float | None = None,
    ) -> float:
        start = np.asarray(start_xy, dtype=np.float64).reshape(2)
        end = np.asarray(end_xy, dtype=np.float64).reshape(2)
        distance = float(np.linalg.norm(end - start))
        spacing = max(float(sample_spacing or self.resolution * 0.4), self.resolution * 0.2)
        count = max(2, int(math.ceil(distance / spacing)) + 1)
        samples = start[None, :] + np.linspace(0.0, 1.0, count)[:, None] * (end - start)[None, :]
        return min(self.clearance_at(sample) for sample in samples)

    def points_min_clearance(self, points_xy: np.ndarray) -> float:
        points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
        if len(points) == 0:
            return 0.0
        return min(self.clearance_at(point) for point in points)

    def clearance_gradient(self, world_xy: np.ndarray) -> np.ndarray:
        """Estimate the direction toward locally safer free space."""

        point = np.asarray(world_xy, dtype=np.float64).reshape(2)
        step = max(self.resolution * 0.35, 0.02)
        dx = self.clearance_at(point + np.asarray([step, 0.0])) - self.clearance_at(
            point - np.asarray([step, 0.0])
        )
        dy = self.clearance_at(point + np.asarray([0.0, step])) - self.clearance_at(
            point - np.asarray([0.0, step])
        )
        return np.asarray([dx, dy], dtype=np.float64) / (2.0 * step)


def _distance_to_blocked(walkable: np.ndarray, resolution: float) -> np.ndarray:
    """Return conservative cell-centre clearance with the map exterior blocked."""

    padded = np.pad(np.asarray(walkable, dtype=np.bool_), 1, mode="constant", constant_values=False)
    try:
        from scipy.ndimage import distance_transform_edt

        distances = distance_transform_edt(padded).astype(np.float64) * float(resolution)
    except ImportError:
        open_cells = np.argwhere(padded)
        blocked_cells = np.argwhere(~padded)
        distances = np.zeros(padded.shape, dtype=np.float64)
        for cell in open_cells:
            delta = blocked_cells - cell[None, :]
            distances[tuple(cell)] = math.sqrt(float(np.min(np.sum(delta * delta, axis=1)))) * resolution
    # A grid cell covers area. Subtract half its diagonal so clearance is not
    # overstated at a floor edge or hole boundary.
    distances = np.maximum(distances - float(resolution) * math.sqrt(2.0) * 0.5, 0.0)
    return distances[1:-1, 1:-1]


class PredictiveSafetyFilter:
    """Select minimally changed controls that satisfy static/dynamic margins.

    This class is deliberately independent of MotionBricks.  A caller can use
    it at every controller update while keeping one continuous official model
    session per agent.
    """

    def __init__(
        self,
        *,
        static_map: StaticSafetyMap | None,
        static_extra_clearance: float = 0.08,
        dynamic_extra_clearance: float = 0.08,
        prediction_horizon_seconds: float = 1.2,
        response_time_seconds: float = 0.35,
        prediction_step_seconds: float = 0.05,
        minimum_moving_speed_scale: float = 0.30,
        heading_samples_degrees: Iterable[float] = (
            0.0,
            -10.0,
            10.0,
            -20.0,
            20.0,
            -32.0,
            32.0,
            -46.0,
            46.0,
            -62.0,
            62.0,
        ),
        speed_scales: Iterable[float] = (1.0, 0.85, 0.70, 0.55, 0.40, 0.30),
        maximum_heading_change_degrees: float = 10.0,
        emergency_heading_change_degrees: float = 20.0,
        emergency_clearance_band: float = 0.04,
    ) -> None:
        self.static_map = static_map
        self.static_extra_clearance = max(float(static_extra_clearance), 0.0)
        self.dynamic_extra_clearance = max(float(dynamic_extra_clearance), 0.0)
        self.prediction_horizon_seconds = max(float(prediction_horizon_seconds), 0.1)
        self.response_time_seconds = max(float(response_time_seconds), 0.02)
        self.prediction_step_seconds = max(float(prediction_step_seconds), 0.01)
        self.minimum_moving_speed_scale = float(np.clip(minimum_moving_speed_scale, 0.05, 1.0))
        self.heading_samples_degrees = tuple(float(value) for value in heading_samples_degrees)
        self.speed_scales = tuple(
            sorted({float(np.clip(value, self.minimum_moving_speed_scale, 1.0)) for value in speed_scales}, reverse=True)
        )
        self.maximum_heading_change_degrees = max(float(maximum_heading_change_degrees), 0.5)
        self.emergency_heading_change_degrees = max(
            float(emergency_heading_change_degrees),
            self.maximum_heading_change_degrees,
        )
        self.emergency_clearance_band = max(float(emergency_clearance_band), 0.0)
        self._previous: dict[str, SafetyDecision] = {}

    def filter(
        self,
        intents: Mapping[str, NavigationIntent],
        *,
        world_origins: Mapping[str, np.ndarray] | None = None,
        priority_order: Iterable[str] | None = None,
    ) -> dict[str, SafetyDecision]:
        """Filter all agents together using deterministic stable priority."""

        if not intents:
            return {}
        origins = world_origins or {}
        ordered = list(priority_order or intents.keys())
        ordered.extend(agent_id for agent_id in intents if agent_id not in ordered)
        accepted: dict[str, SafetyDecision] = {}
        for agent_id in ordered:
            if agent_id not in intents:
                continue
            accepted[agent_id] = self._choose(
                intents[agent_id],
                accepted,
                intents,
                world_origin=np.asarray(origins.get(agent_id, np.zeros(2)), dtype=np.float64),
                other_origins=origins,
            )
        self._previous = accepted.copy()
        return accepted

    def _choose(
        self,
        intent: NavigationIntent,
        accepted: Mapping[str, SafetyDecision],
        all_intents: Mapping[str, NavigationIntent],
        *,
        world_origin: np.ndarray,
        other_origins: Mapping[str, np.ndarray],
    ) -> SafetyDecision:
        movement = _unit(intent.movement_direction, intent.facing_direction)
        current_world = np.asarray(intent.position_xy, dtype=np.float64) + world_origin
        current_static_clearance = (
            self.static_map.clearance_at(current_world)
            if self.static_map is not None
            else None
        )
        required_static_clearance = float(intent.body_radius) + self.static_extra_clearance
        static_gradient = np.zeros(2, dtype=np.float64)
        approach_speed = 0.0
        anticipation_clearance = required_static_clearance
        if self.static_map is not None and current_static_clearance is not None:
            static_gradient = self.static_map.clearance_gradient(current_world)
            gradient_norm = float(np.linalg.norm(static_gradient))
            if gradient_norm > EPSILON:
                approach_speed = max(
                    0.0,
                    -float(np.dot(np.asarray(intent.velocity_xy, dtype=np.float64), static_gradient / gradient_norm)),
                )
                anticipation_clearance += min(
                    approach_speed * self.response_time_seconds * 1.25,
                    0.18,
                )
        best: tuple[float, SafetyDecision] | None = None
        best_effort: tuple[tuple[float, float, float], SafetyDecision] | None = None

        heading_samples = list(self.heading_samples_degrees)
        previous = self._previous.get(intent.agent_id)
        if previous is not None:
            heading_samples.append(previous.heading_offset_degrees)
        if self.static_map is not None and current_static_clearance is not None:
            anticipation_band = required_static_clearance + max(
                float(intent.target_speed) * self.response_time_seconds,
                self.static_map.resolution * 0.5,
            )
            if current_static_clearance < anticipation_band:
                gradient = static_gradient
                if float(np.linalg.norm(gradient)) > EPSILON:
                    safer = _unit(gradient, movement)
                    cross = float(movement[0] * safer[1] - movement[1] * safer[0])
                    dot = float(np.clip(np.dot(movement, safer), -1.0, 1.0))
                    gradient_offset = math.degrees(math.atan2(cross, dot))
                    gradient_offset = float(np.clip(gradient_offset, -72.0, 72.0))
                    heading_samples.extend(
                        [gradient_offset, gradient_offset * 0.70, gradient_offset * 0.40]
                    )
        previous_heading = previous.heading_offset_degrees if previous is not None else 0.0
        heading_change_limit = self.maximum_heading_change_degrees
        if (
            current_static_clearance is not None
            and current_static_clearance
            < required_static_clearance + self.emergency_clearance_band
        ):
            heading_change_limit = self.emergency_heading_change_degrees
        heading_samples = tuple(
            dict.fromkeys(
                round(
                    previous_heading
                    + float(
                        np.clip(
                            value - previous_heading,
                            -heading_change_limit,
                            heading_change_limit,
                        )
                    ),
                    4,
                )
                for value in heading_samples
            )
        )

        for speed_scale in self.speed_scales:
            if (
                current_static_clearance is not None
                and current_static_clearance + 1e-6 < required_static_clearance
                and speed_scale > 0.55
            ):
                continue
            for heading_degrees in heading_samples:
                direction = _rotate(movement, math.radians(heading_degrees))
                speed = max(float(intent.target_speed), 0.0) * speed_scale
                command_velocity = direction * speed
                predicted_points = _predict_response_positions(
                    current_world,
                    np.asarray(intent.velocity_xy, dtype=np.float64),
                    command_velocity,
                    self.prediction_horizon_seconds,
                    response_time_seconds=self.response_time_seconds,
                    step_seconds=self.prediction_step_seconds,
                )
                future_world = predicted_points[-1]

                static_clearance = None
                static_recovery = False
                required_static = required_static_clearance
                if self.static_map is not None:
                    static_clearance = self.static_map.points_min_clearance(predicted_points)
                    future_clearance = self.static_map.clearance_at(future_world)
                    filtered_preview = replace(
                        intent,
                        velocity_xy=command_velocity.astype(np.float32),
                        movement_direction=direction.astype(np.float32),
                        facing_direction=direction.astype(np.float32),
                        target_position=future_world.astype(np.float32),
                        target_speed=float(speed),
                    )
                    preview = SafetyDecision(
                        intent=filtered_preview,
                        speed_scale=float(speed_scale),
                        heading_offset_degrees=float(heading_degrees),
                        static_clearance_meters=float(static_clearance),
                        reason="best_effort_static",
                    )
                    continuity_penalty = 0.0
                    if previous is not None:
                        continuity_penalty = (
                            0.006
                            * abs(float(heading_degrees) - previous.heading_offset_degrees)
                        )
                        if (
                            abs(previous.heading_offset_degrees) >= 8.0
                            and abs(heading_degrees) >= 8.0
                            and np.sign(previous.heading_offset_degrees)
                            != np.sign(heading_degrees)
                        ):
                            continuity_penalty += 0.12
                    effort_quality = (
                        float(static_clearance)
                        + 0.30 * float(future_clearance)
                        - continuity_penalty
                        - 0.001 * abs(float(heading_degrees)),
                        float(future_clearance),
                        -abs(float(heading_degrees)),
                    )
                    if best_effort is None or effort_quality > best_effort[0]:
                        best_effort = (effort_quality, preview)
                    if current_static_clearance is not None and current_static_clearance + 1e-6 < required_static:
                        # Once the generated root has already entered the margin,
                        # including the current point in a hard segment minimum
                        # would reject every possible recovery. Require monotonic
                        # movement back toward safer space instead.
                        if future_clearance <= current_static_clearance + 0.005:
                            continue
                        static_recovery = True
                    elif static_clearance + 1e-6 < required_static:
                        continue
                    elif (
                        current_static_clearance < required_static + 0.10
                        and static_clearance < current_static_clearance - 0.005
                    ):
                        # Inside the anticipation band, do not spend the last
                        # available clearance on a nominal command. This also
                        # covers a path turn whose acceleration is not visible
                        # yet in the measured root velocity.
                        continue
                    elif (
                        approach_speed > 0.02
                        and current_static_clearance < anticipation_clearance
                        and future_clearance < current_static_clearance + 0.005
                    ):
                        # Start steering while there is still room for the
                        # generated gait to respond. Waiting until the disc is
                        # already inside the base margin produces late, sharp
                        # turns because MotionBricks has non-zero root momentum.
                        continue

                dynamic_clearance = float("inf")
                safe = True
                for other_id, other in all_intents.items():
                    if other_id == intent.agent_id:
                        continue
                    # Stable priority: already accepted agents keep right of
                    # way. Lower-priority agents are filtered when their turn
                    # is reached, so the leader does not react to followers.
                    if other_id not in accepted:
                        continue
                    other_origin = np.asarray(other_origins.get(other_id, np.zeros(2)), dtype=np.float64)
                    other_start = np.asarray(other.position_xy, dtype=np.float64) + other_origin
                    other_decision = accepted[other_id]
                    other_command_velocity = np.asarray(other_decision.intent.velocity_xy, dtype=np.float64)
                    minimum = _minimum_response_separation(
                        current_world,
                        np.asarray(intent.velocity_xy, dtype=np.float64),
                        command_velocity,
                        other_start,
                        np.asarray(other.velocity_xy, dtype=np.float64),
                        other_command_velocity,
                        self.prediction_horizon_seconds,
                        response_time_seconds=self.response_time_seconds,
                        step_seconds=self.prediction_step_seconds,
                    )
                    dynamic_clearance = min(dynamic_clearance, minimum)
                    required = float(intent.body_radius) + float(other.body_radius) + self.dynamic_extra_clearance
                    if minimum + 1e-6 < required:
                        safe = False
                        break
                if not safe:
                    continue

                heading_cost = abs(heading_degrees) / 45.0
                slowdown_cost = 1.0 - speed_scale
                continuity_cost = 0.0
                if previous is not None:
                    continuity_cost = 0.35 * abs(speed_scale - previous.speed_scale)
                    continuity_cost += 0.15 * abs(
                        heading_degrees - previous.heading_offset_degrees
                    ) / 45.0
                recovery_reward = 0.0
                if static_recovery and self.static_map is not None:
                    recovery_reward = 2.0 * max(
                        0.0,
                        self.static_map.clearance_at(future_world) - float(current_static_clearance),
                    )
                score = slowdown_cost + 0.55 * heading_cost + continuity_cost - recovery_reward
                filtered = replace(
                    intent,
                    velocity_xy=(command_velocity.astype(np.float32)),
                    movement_direction=direction.astype(np.float32),
                    facing_direction=direction.astype(np.float32),
                    target_position=(
                        np.asarray(intent.position_xy, dtype=np.float64)
                        + command_velocity * self.prediction_horizon_seconds
                    ).astype(np.float32),
                    target_speed=float(speed),
                )
                reason = (
                    "static_recovery"
                    if static_recovery
                    else (
                        "nominal"
                        if speed_scale >= 0.999 and abs(heading_degrees) < 1e-6
                        else (
                            "anticipatory_static"
                            if approach_speed > 0.02 and current_static_clearance < anticipation_clearance
                            else "predictive_safety"
                        )
                    )
                )
                decision = SafetyDecision(
                    intent=filtered,
                    speed_scale=float(speed_scale),
                    heading_offset_degrees=float(heading_degrees),
                    static_clearance_meters=static_clearance,
                    dynamic_clearance_meters=(None if math.isinf(dynamic_clearance) else dynamic_clearance),
                    reason=reason,
                )
                if best is None or score < best[0]:
                    best = (score, decision)
        if best is not None:
            return best[1]

        if best_effort is not None:
            return best_effort[1]

        # No sampled movement is safe. Keep the heading stable and request a
        # controlled minimum-speed yield. The caller may transition to official
        # idle only after remaining unsafe for several control cycles.
        fallback_scale = self.minimum_moving_speed_scale
        fallback_velocity = movement * max(float(intent.target_speed), 0.0) * fallback_scale
        fallback = replace(
            intent,
            velocity_xy=fallback_velocity.astype(np.float32),
            movement_direction=movement.astype(np.float32),
            facing_direction=movement.astype(np.float32),
            target_position=(
                np.asarray(intent.position_xy, dtype=np.float64)
                + fallback_velocity * self.prediction_horizon_seconds
            ).astype(np.float32),
            target_speed=float(np.linalg.norm(fallback_velocity)),
        )
        return SafetyDecision(intent=fallback, speed_scale=fallback_scale, reason="no_safe_sample")


def _minimum_linear_separation(
    first_position: np.ndarray,
    first_velocity: np.ndarray,
    second_position: np.ndarray,
    second_velocity: np.ndarray,
    horizon_seconds: float,
) -> float:
    relative_position = np.asarray(first_position, dtype=np.float64) - np.asarray(second_position, dtype=np.float64)
    relative_velocity = np.asarray(first_velocity, dtype=np.float64) - np.asarray(second_velocity, dtype=np.float64)
    denominator = float(np.dot(relative_velocity, relative_velocity))
    if denominator <= EPSILON:
        time_value = 0.0
    else:
        time_value = float(
            np.clip(-np.dot(relative_position, relative_velocity) / denominator, 0.0, horizon_seconds)
        )
    return float(np.linalg.norm(relative_position + relative_velocity * time_value))


def _predict_response_positions(
    start_position: np.ndarray,
    current_velocity: np.ndarray,
    command_velocity: np.ndarray,
    horizon_seconds: float,
    *,
    response_time_seconds: float,
    step_seconds: float,
) -> np.ndarray:
    """Predict a first-order locomotion response instead of instant steering."""

    horizon = max(float(horizon_seconds), 0.0)
    count = max(2, int(math.ceil(horizon / max(float(step_seconds), 0.01))) + 1)
    times = np.linspace(0.0, horizon, count, dtype=np.float64)
    tau = max(float(response_time_seconds), 0.02)
    start = np.asarray(start_position, dtype=np.float64).reshape(1, 2)
    current = np.asarray(current_velocity, dtype=np.float64).reshape(1, 2)
    command = np.asarray(command_velocity, dtype=np.float64).reshape(1, 2)
    response_integral = tau * (1.0 - np.exp(-times / tau))
    displacement = command * times[:, None] + (current - command) * response_integral[:, None]
    return start + displacement


def _minimum_response_separation(
    first_position: np.ndarray,
    first_current_velocity: np.ndarray,
    first_command_velocity: np.ndarray,
    second_position: np.ndarray,
    second_current_velocity: np.ndarray,
    second_command_velocity: np.ndarray,
    horizon_seconds: float,
    *,
    response_time_seconds: float,
    step_seconds: float,
) -> float:
    first = _predict_response_positions(
        first_position,
        first_current_velocity,
        first_command_velocity,
        horizon_seconds,
        response_time_seconds=response_time_seconds,
        step_seconds=step_seconds,
    )
    second = _predict_response_positions(
        second_position,
        second_current_velocity,
        second_command_velocity,
        horizon_seconds,
        response_time_seconds=response_time_seconds,
        step_seconds=step_seconds,
    )
    return float(np.min(np.linalg.norm(first - second, axis=1)))
