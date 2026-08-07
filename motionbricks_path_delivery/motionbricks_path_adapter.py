"""Parse path-planner JSON and sample one agent's trajectory for MotionBricks.

This module contains no model code. It only translates the path planner's
Z-up XY trajectory into deterministic, time-sampled controls.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def motion_compatible_time_scale(
    trajectories: Iterable["PathTrajectory"],
    *,
    requested_scale: float,
    path_scale: float,
    max_walk_speed: float,
    policy: str = "time-scale",
) -> tuple[float, float]:
    """Return one scene-wide clock scale compatible with the walk gait.

    A single scale is deliberately shared by every agent. Scaling only the
    fastest agent would alter the relative planner schedule and invalidate the
    collision timing encoded in ``paths.json``.
    """

    requested_scale = float(requested_scale)
    path_scale = abs(float(path_scale))
    max_walk_speed = float(max_walk_speed)
    if requested_scale <= 0.0:
        raise ValueError("requested motion time scale must be positive")
    if path_scale <= 0.0:
        raise ValueError("path scale must be positive")
    if max_walk_speed <= 0.0:
        raise ValueError("max walk speed must be positive")
    if policy not in {"time-scale", "reject"}:
        raise ValueError("speed policy must be 'time-scale' or 'reject'")

    raw_max_speed = max(
        (float(np.max(item.speeds)) for item in trajectories if len(item.speeds)),
        default=0.0,
    ) * path_scale
    required_scale = raw_max_speed / max_walk_speed
    if policy == "reject" and requested_scale + 1e-8 < required_scale:
        effective_speed = raw_max_speed / requested_scale
        raise ValueError(
            f"planner requests {effective_speed:.3f} m/s after the requested time scale, "
            f"above --max-walk-speed {max_walk_speed:.3f} m/s"
        )
    return max(requested_scale, required_scale), raw_max_speed


@dataclass(frozen=True)
class PathTrajectory:
    agent_id: str
    times: np.ndarray
    positions_xy: np.ndarray
    velocities_xy: np.ndarray
    speeds: np.ndarray
    actions: tuple[str, ...]
    source_up_axis: str
    source_coordinate_axes: tuple[str, str]
    source_time_step: float | None
    source_usd_file: str | None
    arrival_time: float

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    @property
    def origin_xy(self) -> np.ndarray:
        return self.positions_xy[0].copy()

    def with_time_scale(self, scale: float) -> "PathTrajectory":
        """Return the same geometric route played back slower or faster.

        ``scale`` multiplies the planner clock.  A value of 2.0 keeps every
        waypoint in the same place and preserves every agent's relative timing,
        but asks the downstream motion model to walk at half the original
        speed.  This is useful when the path planner's fixed speed is faster
        than a natural MotionBricks G1 gait can reliably realize.
        """
        scale = float(scale)
        if scale <= 0.0:
            raise ValueError("time scale must be positive")
        return PathTrajectory(
            agent_id=self.agent_id,
            times=self.times.astype(np.float64) * scale,
            positions_xy=self.positions_xy.copy(),
            velocities_xy=self.velocities_xy.astype(np.float64) / scale,
            speeds=self.speeds.astype(np.float64) / scale,
            actions=self.actions,
            source_up_axis=self.source_up_axis,
            source_coordinate_axes=self.source_coordinate_axes,
            source_time_step=(
                None
                if self.source_time_step is None
                else float(self.source_time_step) * scale
            ),
            source_usd_file=self.source_usd_file,
            arrival_time=float(self.arrival_time) * scale,
        )
    def make_continuous_control_plan(
        self,
        *,
        fps: float,
        position_smoothing_seconds: float,
        speed_smoothing_seconds: float,
        turn_slowdown_degrees: float,
        turn_slowdown_min_factor: float,
        safety_aware_smoothing: bool = True,
        max_smoothing_deviation_meters: float = 0.14,
        turn_preserve_degrees: float = 18.0,
        turn_preserve_radius_meters: float = 0.85,
    ) -> "PathTrajectory":
        """Resample the full route into a smooth control trajectory.

        MotionBricks consumes short-horizon direction, speed, and target
        controls. This keeps that official interface, but derives those
        controls from the whole planner path instead of abrupt local chunks.
        """
        if fps <= 0:
            raise ValueError("fps must be positive")
        sample_count = int(math.floor(self.duration * fps)) + 1
        query = np.arange(sample_count, dtype=np.float64) / float(fps)
        if query[-1] < self.duration:
            query = np.append(query, self.duration)

        raw = self.sample(query, path_scale=1.0, local_origin=False)
        raw_positions = raw["positions_xy"].astype(np.float64)
        positions = _smooth_array(raw_positions, fps, position_smoothing_seconds)
        if safety_aware_smoothing:
            positions = _safety_aware_smooth_positions(
                raw_positions,
                positions,
                max_deviation_meters=max_smoothing_deviation_meters,
                turn_preserve_degrees=turn_preserve_degrees,
                turn_preserve_radius_meters=turn_preserve_radius_meters,
            )
        positions[0] = self.positions_xy[0]
        positions[-1] = self.positions_xy[-1]
        velocities = np.gradient(positions, query, axis=0, edge_order=1)
        speeds_from_position = np.linalg.norm(velocities, axis=1)
        source_speeds = _smooth_array(raw["speeds"].astype(np.float64), fps, speed_smoothing_seconds)
        speeds = np.minimum(source_speeds, speeds_from_position)

        slowdown = _turn_slowdown_factors(
            velocities,
            turn_slowdown_degrees=turn_slowdown_degrees,
            min_factor=turn_slowdown_min_factor,
        )
        speeds *= slowdown
        velocities = _directions_from_velocity(velocities) * speeds[:, None]

        return PathTrajectory(
            agent_id=self.agent_id,
            times=query,
            positions_xy=positions,
            velocities_xy=velocities,
            speeds=speeds,
            actions=tuple("move" for _ in query),
            source_up_axis=self.source_up_axis,
            source_coordinate_axes=self.source_coordinate_axes,
            source_time_step=1.0 / float(fps),
            source_usd_file=self.source_usd_file,
            arrival_time=min(max(self.arrival_time, float(query[0])), float(query[-1])),
        )

    def sample(
        self,
        sample_times: np.ndarray | Iterable[float],
        *,
        path_scale: float = 1.0,
        local_origin: bool = True,
    ) -> dict[str, np.ndarray]:
        """Linearly resample the trajectory at arbitrary times.

        Positions and velocities are returned in the planner's XY axes. When
        ``local_origin`` is true, the first point becomes (0, 0). This is the
        numerically stable coordinate system used for MotionBricks inference.
        """
        query = np.asarray(list(sample_times), dtype=np.float64)
        if query.ndim != 1:
            raise ValueError("sample_times must be a one-dimensional sequence")
        query = np.clip(query, self.times[0], self.times[-1])

        positions = np.column_stack(
            [np.interp(query, self.times, self.positions_xy[:, axis]) for axis in range(2)]
        )
        velocities = np.column_stack(
            [np.interp(query, self.times, self.velocities_xy[:, axis]) for axis in range(2)]
        )
        speeds = np.interp(query, self.times, self.speeds)

        if local_origin:
            positions = positions - self.origin_xy[None, :]
        positions *= float(path_scale)
        velocities *= float(path_scale)
        speeds *= abs(float(path_scale))

        return {
            "times": query.astype(np.float32),
            "positions_xy": positions.astype(np.float32),
            "velocities_xy": velocities.astype(np.float32),
            "speeds": speeds.astype(np.float32),
        }

    def segment_breakpoints(
        self,
        *,
        max_segment_length: float,
        turn_split_degrees: float,
        path_scale: float = 1.0,
    ) -> np.ndarray:
        """Return planner sample indices that split the route into local targets.

        The indices always include the first and final points.  Splits are added
        when a segment grows too long or when the planned route turns sharply.
        """
        if max_segment_length <= 0:
            return np.asarray([0, len(self.times) - 1], dtype=np.int32)

        positions = (self.positions_xy - self.origin_xy[None, :]) * float(path_scale)
        max_length = float(max_segment_length)
        cos_turn = math.cos(math.radians(max(float(turn_split_degrees), 0.0)))
        breakpoints = [0]
        distance_since_split = 0.0

        for index in range(1, len(positions)):
            step = positions[index] - positions[index - 1]
            step_length = float(np.linalg.norm(step))
            distance_since_split += step_length

            should_split = distance_since_split >= max_length
            if 0 < index < len(positions) - 1 and turn_split_degrees < 180.0:
                previous_step = positions[index] - positions[index - 1]
                next_step = positions[index + 1] - positions[index]
                previous_norm = float(np.linalg.norm(previous_step))
                next_norm = float(np.linalg.norm(next_step))
                if previous_norm > 1e-6 and next_norm > 1e-6:
                    turn_cos = float(np.dot(previous_step, next_step) / (previous_norm * next_norm))
                    if turn_cos <= cos_turn:
                        should_split = True

            if should_split and index != breakpoints[-1]:
                breakpoints.append(index)
                distance_since_split = 0.0

        final_index = len(self.times) - 1
        if breakpoints[-1] != final_index:
            breakpoints.append(final_index)
        return np.asarray(breakpoints, dtype=np.int32)

    def segment_for_time(
        self,
        sim_time: float,
        breakpoints: np.ndarray,
    ) -> tuple[int, float]:
        """Return the active segment number and its end time for a simulation time."""
        if len(breakpoints) < 2:
            return 0, float(self.times[-1])
        clamped = min(max(float(sim_time), float(self.times[0])), float(self.times[-1]))
        segment_number = 0
        for index in range(1, len(breakpoints)):
            end_time = float(self.times[int(breakpoints[index])])
            segment_number = index - 1
            if clamped <= end_time:
                return segment_number, end_time
        return len(breakpoints) - 2, float(self.times[int(breakpoints[-1])])


def _as_xy(value: Any, field_name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError(f"{field_name} must be an array with at least two numbers")
    return float(value[0]), float(value[1])


def _finite(value: float, field_name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{field_name} contains a non-finite number")
    return value


def _smooth_array(values: np.ndarray, fps: float, seconds: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if seconds <= 0:
        return values.copy()
    window = max(1, int(round(float(seconds) * float(fps))))
    if window <= 1:
        return values.copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    kernel = np.ones(window, dtype=np.float64) / float(window)
    if values.ndim == 1:
        padded = np.pad(values, (pad, pad), mode="edge")
        return np.convolve(padded, kernel, mode="valid")
    smoothed = np.empty_like(values, dtype=np.float64)
    for axis in range(values.shape[1]):
        padded = np.pad(values[:, axis], (pad, pad), mode="edge")
        smoothed[:, axis] = np.convolve(padded, kernel, mode="valid")
    return smoothed


def _arc_lengths_for_positions(positions: np.ndarray) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.float64)
    if len(positions) <= 1:
        return np.zeros(len(positions), dtype=np.float64)
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)]).astype(np.float64)


def _direction_between(
    positions: np.ndarray,
    start_index: int,
    end_index: int,
    fallback: np.ndarray,
) -> np.ndarray:
    if start_index == end_index:
        return fallback
    vector = positions[end_index] - positions[start_index]
    norm = float(np.linalg.norm(vector))
    if norm > 1e-6:
        return vector / norm
    return fallback


def _windowed_turn_angles_for_positions(
    positions: np.ndarray,
    arc_lengths: np.ndarray,
    *,
    window_meters: float,
) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.float64)
    angles = np.zeros(len(positions), dtype=np.float64)
    if len(positions) <= 2:
        return angles
    fallback = np.asarray([1.0, 0.0], dtype=np.float64)
    for index in range(1, len(positions) - 1):
        before_index = int(
            np.searchsorted(
                arc_lengths,
                arc_lengths[index] - max(float(window_meters), 0.05),
                side="right",
            )
            - 1
        )
        after_index = int(
            np.searchsorted(
                arc_lengths,
                arc_lengths[index] + max(float(window_meters), 0.05),
                side="left",
            )
        )
        before_index = max(0, min(before_index, index - 1))
        after_index = min(len(positions) - 1, max(after_index, index + 1))
        before = _direction_between(positions, before_index, index, fallback)
        after = _direction_between(positions, index, after_index, before)
        dot = float(np.clip(np.dot(before, after), -1.0, 1.0))
        angles[index] = abs(math.degrees(math.acos(dot)))
        fallback = after
    return angles


def _turn_preserve_weights(
    raw_positions: np.ndarray,
    *,
    turn_preserve_degrees: float,
    turn_preserve_radius_meters: float,
) -> np.ndarray:
    """Return 0..1 weights that keep smoothed paths close near bends.

    MotionBricks naturally rounds sharp corners.  If the control path is also
    strongly smoothed, a bend near furniture can be cut twice: once by this
    adapter and then again by the model.  These weights make smoothing
    obstacle-conservative without changing the upstream planner: around
    high-curvature points, keep the control path close to the original
    time-sampled route; away from corners, allow ordinary smoothing.
    """
    raw_positions = np.asarray(raw_positions, dtype=np.float64)
    weights = np.zeros(len(raw_positions), dtype=np.float64)
    if len(raw_positions) <= 2:
        return weights
    arc_lengths = _arc_lengths_for_positions(raw_positions)
    total_length = float(arc_lengths[-1])
    if total_length <= 1e-6:
        return weights
    threshold = max(float(turn_preserve_degrees), 1.0)
    radius = max(float(turn_preserve_radius_meters), 0.05)
    angles = _windowed_turn_angles_for_positions(
        raw_positions,
        arc_lengths,
        window_meters=max(0.35, min(0.75, radius * 0.65)),
    )
    candidates: list[int] = []
    for index in range(1, len(raw_positions) - 1):
        if angles[index] < threshold:
            continue
        if angles[index] < angles[index - 1] or angles[index] < angles[index + 1]:
            continue
        candidates.append(index)

    # Keep only well-separated strongest turns so a noisy local-avoidance
    # trajectory does not make the entire route unsmoothed.
    selected: list[int] = []
    for index in sorted(candidates, key=lambda item: angles[item], reverse=True):
        if all(abs(arc_lengths[index] - arc_lengths[other]) >= radius * 0.75 for other in selected):
            selected.append(index)
    for index in selected:
        distance = np.abs(arc_lengths - arc_lengths[index])
        local = np.clip(1.0 - distance / radius, 0.0, 1.0)
        strength = float(np.clip((angles[index] - threshold) / max(90.0 - threshold, 1.0), 0.0, 1.0))
        # Even moderate turns keep some of the raw route; very sharp turns are
        # anchored strongly.  Smoothstep avoids visible kinks at the radius edge.
        local = local * local * (3.0 - 2.0 * local)
        weights = np.maximum(weights, local * (0.55 + 0.45 * strength))
    return np.clip(weights, 0.0, 1.0)


def _limit_smoothing_deviation(
    raw_positions: np.ndarray,
    positions: np.ndarray,
    *,
    max_deviation_meters: float,
) -> np.ndarray:
    max_deviation = float(max_deviation_meters)
    if max_deviation <= 0.0:
        return positions
    delta = positions - raw_positions
    distances = np.linalg.norm(delta, axis=1)
    limited = positions.copy()
    mask = distances > max_deviation
    if np.any(mask):
        limited[mask] = raw_positions[mask] + delta[mask] * (
            max_deviation / (distances[mask][:, None] + 1e-8)
        )
    return limited


def _safety_aware_smooth_positions(
    raw_positions: np.ndarray,
    smoothed_positions: np.ndarray,
    *,
    max_deviation_meters: float,
    turn_preserve_degrees: float,
    turn_preserve_radius_meters: float,
) -> np.ndarray:
    raw_positions = np.asarray(raw_positions, dtype=np.float64)
    smoothed_positions = np.asarray(smoothed_positions, dtype=np.float64)
    weights = _turn_preserve_weights(
        raw_positions,
        turn_preserve_degrees=turn_preserve_degrees,
        turn_preserve_radius_meters=turn_preserve_radius_meters,
    )
    blended = smoothed_positions * (1.0 - weights[:, None]) + raw_positions * weights[:, None]
    return _limit_smoothing_deviation(
        raw_positions,
        blended,
        max_deviation_meters=max_deviation_meters,
    )


def _directions_from_velocity(velocities: np.ndarray) -> np.ndarray:
    directions = np.zeros_like(velocities, dtype=np.float64)
    last = np.asarray([1.0, 0.0], dtype=np.float64)
    for index, velocity in enumerate(velocities):
        norm = float(np.linalg.norm(velocity))
        if norm > 1e-6:
            last = velocity / norm
        directions[index] = last
    return directions


def _turn_slowdown_factors(
    velocities: np.ndarray,
    *,
    turn_slowdown_degrees: float,
    min_factor: float,
) -> np.ndarray:
    min_factor = min(max(float(min_factor), 0.05), 1.0)
    threshold = max(float(turn_slowdown_degrees), 1e-3)
    directions = _directions_from_velocity(velocities)
    angles = np.unwrap(np.arctan2(directions[:, 1], directions[:, 0]))
    per_frame_turn = np.abs(np.gradient(angles)) * 180.0 / math.pi
    pressure = np.clip(per_frame_turn / threshold, 0.0, 1.0)
    return 1.0 - pressure * (1.0 - min_factor)


def _select_agent(document: Any, agent: str | int | None) -> tuple[dict[str, Any], dict[str, Any]]:
    if isinstance(document, dict) and isinstance(document.get("agents"), list):
        agents = document["agents"]
        if not agents:
            raise ValueError("paths.json contains an empty agents array")
        if agent is None:
            return agents[0], document
        if isinstance(agent, int) or str(agent).isdigit():
            index = int(agent)
            if index < 0 or index >= len(agents):
                raise ValueError(f"agent index {index} is outside 0..{len(agents) - 1}")
            return agents[index], document
        wanted = str(agent)
        for item in agents:
            if str(item.get("id")) == wanted:
                return item, document
        raise ValueError(f"agent id {wanted!r} was not found")

    if isinstance(document, dict) and isinstance(document.get("trajectory"), list):
        return document, document

    raise ValueError("expected an object with agents[] or trajectory[]")


def load_path_trajectory(path: str | Path, agent: str | int | None = None) -> PathTrajectory:
    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="utf-8-sig") as handle:
        document = json.load(handle)

    agent_data, root = _select_agent(document, agent)
    records = agent_data.get("trajectory")
    if not isinstance(records, list) or len(records) < 2:
        raise ValueError("selected agent must contain at least two trajectory records")

    times: list[float] = []
    positions: list[tuple[float, float]] = []
    velocities: list[tuple[float, float]] = []
    speeds: list[float] = []
    actions: list[str] = []

    fallback_dt = root.get("time_step_seconds") if isinstance(root, dict) else None
    fallback_dt = float(fallback_dt) if fallback_dt is not None else 1.0 / 30.0

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"trajectory[{index}] is not an object")
        time_value = record.get("time_seconds", index * fallback_dt)
        position = _as_xy(record.get("position"), f"trajectory[{index}].position")
        velocity_value = record.get("velocity")
        velocity = _as_xy(velocity_value, f"trajectory[{index}].velocity") if velocity_value is not None else (0.0, 0.0)
        speed_value = record.get("speed")
        speed = float(speed_value) if speed_value is not None else math.hypot(*velocity)

        times.append(_finite(time_value, f"trajectory[{index}].time_seconds"))
        positions.append(tuple(_finite(v, f"trajectory[{index}].position") for v in position))
        velocities.append(tuple(_finite(v, f"trajectory[{index}].velocity") for v in velocity))
        speeds.append(_finite(speed, f"trajectory[{index}].speed"))
        actions.append(str(record.get("action", "move")))

    time_array = np.asarray(times, dtype=np.float64)
    if np.any(np.diff(time_array) < 0):
        raise ValueError("trajectory times must be in non-decreasing order")

    # Keep the final record for duplicate timestamps so interpolation remains well-defined.
    reverse_unique = np.unique(time_array[::-1], return_index=True)[1]
    keep = np.sort(len(time_array) - 1 - reverse_unique)
    time_array = time_array[keep]
    position_array = np.asarray(positions, dtype=np.float64)[keep]
    velocity_array = np.asarray(velocities, dtype=np.float64)[keep]
    speed_array = np.asarray(speeds, dtype=np.float64)[keep]
    action_tuple = tuple(actions[i] for i in keep)

    if len(time_array) < 2 or time_array[-1] <= time_array[0]:
        raise ValueError("trajectory must span a positive amount of time")

    # If velocities were omitted or all zero while positions move, derive them safely.
    if np.linalg.norm(velocity_array, axis=1).max(initial=0.0) < 1e-8 and np.ptp(position_array, axis=0).max() > 1e-8:
        velocity_array = np.gradient(position_array, time_array, axis=0, edge_order=1)
        speed_array = np.linalg.norm(velocity_array, axis=1)

    arrival = agent_data.get("arrival_time_seconds", time_array[-1])
    arrival = min(max(float(arrival), float(time_array[0])), float(time_array[-1]))

    axes = root.get("coordinate_axes", ["X", "Y"]) if isinstance(root, dict) else ["X", "Y"]
    if not isinstance(axes, list) or len(axes) < 2:
        axes = ["X", "Y"]

    return PathTrajectory(
        agent_id=str(agent_data.get("id", agent if agent is not None else "0")),
        times=time_array,
        positions_xy=position_array,
        velocities_xy=velocity_array,
        speeds=speed_array,
        actions=action_tuple,
        source_up_axis=str(root.get("up_axis", "Z")) if isinstance(root, dict) else "Z",
        source_coordinate_axes=(str(axes[0]), str(axes[1])),
        source_time_step=float(root["time_step_seconds"]) if isinstance(root, dict) and root.get("time_step_seconds") is not None else None,
        source_usd_file=str(root["usd_file"]) if isinstance(root, dict) and root.get("usd_file") else None,
        arrival_time=arrival,
    )


def unit_direction(vector_xy: np.ndarray, fallback_xy: np.ndarray | None = None) -> np.ndarray:
    vector = np.asarray(vector_xy, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm > 1e-6:
        return vector / norm
    if fallback_xy is not None:
        fallback = np.asarray(fallback_xy, dtype=np.float32)
        fallback_norm = float(np.linalg.norm(fallback))
        if fallback_norm > 1e-6:
            return fallback / fallback_norm
    return np.asarray([1.0, 0.0], dtype=np.float32)
