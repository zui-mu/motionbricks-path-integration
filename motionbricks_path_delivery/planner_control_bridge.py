"""Closed-loop path control for the external MotionBricks adapter.

The official MotionBricks agent is deliberately left untouched.  This module
turns a precomputed planner trajectory into a short-horizon control signal
using the *actual* generated root position as feedback.  It is intentionally
model-agnostic so the same controller can later be fed by a live replanner.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from motionbricks_path_adapter import PathTrajectory, unit_direction


@dataclass(frozen=True)
class ClosedLoopControl:
    desired_position: np.ndarray
    target_position: np.ndarray
    desired_velocity: np.ndarray
    desired_speed: float
    movement_direction: np.ndarray
    facing_direction: np.ndarray
    nearest_index: int
    progress_time: float
    cross_track_error: float
    curvature_degrees: float
    constraint_index: int
    constraint_position: np.ndarray
    constraint_distance: float
    schedule_error_seconds: float
    speed_schedule_factor: float
    state: str
    arrived: bool


class ClosedLoopPathController:
    """Project the generated root onto a smooth path and control locally.

    ``trajectory`` is expected to be the smoothed, FPS-sampled trajectory
    returned by :meth:`PathTrajectory.make_continuous_control_plan`.
    Positions exposed by this class are local to the first planner point and
    scaled to meters, matching the qpos frame used by the official agent.
    """

    def __init__(
        self,
        trajectory: PathTrajectory,
        *,
        path_scale: float = 1.0,
        lookahead_seconds: float = 1.5,
        min_lookahead_meters: float = 0.35,
        max_lookahead_meters: float = 1.50,
        position_gain: float = 0.45,
        max_position_gain: float = 1.25,
        arrival_tolerance_meters: float = 0.20,
        stop_after_seconds: float = 0.60,
        turn_slowdown_degrees: float = 18.0,
        turn_slowdown_min_factor: float = 0.65,
        use_curvature_constraints: bool = True,
        constraint_turn_degrees: float = 22.0,
        constraint_min_spacing_meters: float = 0.70,
        constraint_capture_radius_meters: float = 0.28,
        constraint_lookahead_meters: float = 2.20,
        constraint_slowdown_radius_meters: float = 0.85,
        constraint_speed_factor: float = 1.0,
        constraint_target_blend: float = 0.72,
        speed_schedule_correction: float = 0.0,
        speed_schedule_min_factor: float = 0.75,
        speed_schedule_max_factor: float = 1.25,
    ) -> None:
        if path_scale <= 0:
            raise ValueError("path_scale must be positive")
        if lookahead_seconds <= 0:
            raise ValueError("lookahead_seconds must be positive")
        self.trajectory = trajectory
        self.path_scale = float(path_scale)
        self.lookahead_seconds = float(lookahead_seconds)
        self.min_lookahead_meters = max(float(min_lookahead_meters), 0.05)
        self.max_lookahead_meters = max(
            self.min_lookahead_meters, float(max_lookahead_meters)
        )
        self.position_gain = max(float(position_gain), 0.0)
        self.max_position_gain = max(float(max_position_gain), self.position_gain)
        self.arrival_tolerance_meters = max(float(arrival_tolerance_meters), 0.02)
        self.stop_after_seconds = max(float(stop_after_seconds), 0.0)
        self.turn_slowdown_degrees = max(float(turn_slowdown_degrees), 1.0)
        self.turn_slowdown_min_factor = min(
            max(float(turn_slowdown_min_factor), 0.05), 1.0
        )
        self.use_curvature_constraints = bool(use_curvature_constraints)
        self.constraint_turn_degrees = max(float(constraint_turn_degrees), 1.0)
        self.constraint_min_spacing_meters = max(float(constraint_min_spacing_meters), 0.10)
        self.constraint_capture_radius_meters = max(float(constraint_capture_radius_meters), 0.05)
        self.constraint_lookahead_meters = max(float(constraint_lookahead_meters), 0.20)
        self.constraint_slowdown_radius_meters = max(float(constraint_slowdown_radius_meters), 0.10)
        self.constraint_speed_factor = min(max(float(constraint_speed_factor), 0.05), 1.0)
        self.constraint_target_blend = min(max(float(constraint_target_blend), 0.0), 1.0)
        self.speed_schedule_correction = max(float(speed_schedule_correction), 0.0)
        self.speed_schedule_min_factor = min(max(float(speed_schedule_min_factor), 0.05), 1.0)
        self.speed_schedule_max_factor = max(float(speed_schedule_max_factor), 1.0)
        self._positions = (
            trajectory.positions_xy - trajectory.origin_xy[None, :]
        ).astype(np.float64) * self.path_scale
        self._velocities = trajectory.velocities_xy.astype(np.float64) * self.path_scale
        self._speeds = trajectory.speeds.astype(np.float64) * abs(self.path_scale)
        self._times = trajectory.times.astype(np.float64)
        self._arc_lengths = self._compute_arc_lengths()
        self._constraint_indices, self._constraint_angles = self._detect_constraint_indices()
        self._constraint_cursor = 0
        self._cursor = 0
        self._last_progress_time = float(self._times[0])

    @property
    def cursor(self) -> int:
        return int(self._cursor)

    @property
    def goal_position(self) -> np.ndarray:
        return self._positions[-1].astype(np.float32, copy=True)

    @property
    def constraint_indices(self) -> np.ndarray:
        return self._constraint_indices.astype(np.int32, copy=True)

    @property
    def constraint_positions(self) -> np.ndarray:
        return self._positions[self._constraint_indices].astype(np.float32, copy=True)

    @property
    def constraint_angles(self) -> np.ndarray:
        return self._constraint_angles.astype(np.float32, copy=True)

    def _compute_arc_lengths(self) -> np.ndarray:
        if len(self._positions) <= 1:
            return np.zeros(len(self._positions), dtype=np.float64)
        steps = np.linalg.norm(np.diff(self._positions, axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(steps)]).astype(np.float64)

    def _search_indices(self) -> np.ndarray:
        # Searching a local window prevents the nearest point from jumping
        # backwards when a route folds back near itself.
        radius = max(30, int(round(self.lookahead_seconds * 3.0 * 30.0)))
        start = max(0, self._cursor - radius)
        end = min(len(self._positions), self._cursor + radius + 1)
        return np.arange(start, end, dtype=np.int32)

    def _project(self, actual_xy: np.ndarray) -> tuple[int, float]:
        actual = np.asarray(actual_xy, dtype=np.float64).reshape(2)
        candidates = self._search_indices()
        distances = np.linalg.norm(self._positions[candidates] - actual[None, :], axis=1)
        candidate = int(candidates[int(np.argmin(distances))])
        # Never move the progress cursor backwards.  A small backward
        # projection is still allowed geometrically through the cross-track
        # error, but control progress remains monotonic.
        self._cursor = max(self._cursor, candidate)
        self._cursor = min(self._cursor, len(self._positions) - 1)
        progress_time = float(self._times[self._cursor])
        self._last_progress_time = max(self._last_progress_time, progress_time)
        return self._cursor, self._last_progress_time

    def _direction_at(self, index: int) -> np.ndarray:
        velocity = self._velocities[index]
        if np.linalg.norm(velocity) > 1e-6:
            return velocity / np.linalg.norm(velocity)
        if index + 1 < len(self._positions):
            return unit_direction(self._positions[index + 1] - self._positions[index])
        if index > 0:
            return unit_direction(self._positions[index] - self._positions[index - 1])
        return np.asarray([1.0, 0.0], dtype=np.float64)

    def _curvature_degrees(self, index: int) -> float:
        if index <= 0 or index >= len(self._positions) - 1:
            return 0.0
        before = self._direction_at(index - 1)
        after = self._direction_at(index + 1)
        dot = float(np.clip(np.dot(before, after), -1.0, 1.0))
        return abs(math.degrees(math.acos(dot)))

    def _index_at_arc_offset(self, index: int, offset: float) -> int:
        target = self._arc_lengths[index] + float(offset)
        return int(np.searchsorted(self._arc_lengths, target, side="left").clip(0, len(self._arc_lengths) - 1))

    def _windowed_turn_degrees(self, index: int, window_meters: float = 0.45) -> float:
        if index <= 0 or index >= len(self._positions) - 1:
            return 0.0
        before_index = int(np.searchsorted(self._arc_lengths, self._arc_lengths[index] - window_meters, side="right") - 1)
        after_index = int(np.searchsorted(self._arc_lengths, self._arc_lengths[index] + window_meters, side="left"))
        before_index = max(0, min(before_index, index - 1))
        after_index = min(len(self._positions) - 1, max(after_index, index + 1))
        before = unit_direction(self._positions[index] - self._positions[before_index], self._direction_at(index))
        after = unit_direction(self._positions[after_index] - self._positions[index], self._direction_at(index))
        dot = float(np.clip(np.dot(before, after), -1.0, 1.0))
        return abs(math.degrees(math.acos(dot)))

    def _detect_constraint_indices(self) -> tuple[np.ndarray, np.ndarray]:
        """Find soft path keypoints from curvature after smoothing.

        These are not hard segment cuts.  They are short-horizon constraints:
        when the generated root approaches a bend, the controller aims the
        official MotionBricks target at that bend. By default they do not
        slow the character down; obstacle avoidance has already been handled
        by the upstream path planner.
        """
        final_index = len(self._positions) - 1
        if final_index <= 1 or not self.use_curvature_constraints:
            return np.asarray([final_index], dtype=np.int32), np.asarray([0.0], dtype=np.float32)

        angles = np.asarray(
            [self._windowed_turn_degrees(index) for index in range(len(self._positions))],
            dtype=np.float64,
        )
        candidates: list[int] = []
        for index in range(1, final_index):
            if angles[index] < self.constraint_turn_degrees:
                continue
            if angles[index] < angles[index - 1] or angles[index] < angles[index + 1]:
                continue
            # Ignore near-duplicate points on very short routes.
            if self._arc_lengths[index] < self.constraint_min_spacing_meters * 0.5:
                continue
            if self._arc_lengths[final_index] - self._arc_lengths[index] < self.constraint_min_spacing_meters * 0.5:
                continue
            candidates.append(index)

        selected: list[int] = []
        for index in sorted(candidates, key=lambda item: angles[item], reverse=True):
            if all(
                abs(self._arc_lengths[index] - self._arc_lengths[existing])
                >= self.constraint_min_spacing_meters
                for existing in selected
            ):
                selected.append(index)
        selected.sort()
        if not selected or selected[-1] != final_index:
            selected.append(final_index)

        return (
            np.asarray(selected, dtype=np.int32),
            angles[np.asarray(selected, dtype=np.int32)].astype(np.float32),
        )

    def _active_constraint(self, actual: np.ndarray, nearest_index: int) -> tuple[int, np.ndarray, float, float, bool]:
        while self._constraint_cursor < len(self._constraint_indices) - 1:
            candidate_index = int(self._constraint_indices[self._constraint_cursor])
            candidate_position = self._positions[candidate_index]
            passed = nearest_index >= candidate_index
            captured = float(np.linalg.norm(candidate_position - actual)) <= self.constraint_capture_radius_meters
            if passed or captured:
                self._constraint_cursor += 1
            else:
                break

        constraint_index = int(self._constraint_indices[self._constraint_cursor])
        constraint_position = self._positions[constraint_index]
        distance_to_constraint = float(np.linalg.norm(constraint_position - actual))
        arc_distance = float(max(0.0, self._arc_lengths[constraint_index] - self._arc_lengths[nearest_index]))
        is_curvature_constraint = constraint_index != len(self._positions) - 1
        return constraint_index, constraint_position, distance_to_constraint, arc_distance, is_curvature_constraint

    def plan(
        self,
        actual_xy: np.ndarray,
        sim_time: float,
        *,
        post_idle_seconds: float = 0.0,
    ) -> ClosedLoopControl:
        actual = np.asarray(actual_xy, dtype=np.float64).reshape(2)
        nearest_index, progress_time = self._project(actual)
        desired_position = self._positions[nearest_index]
        goal = self._positions[-1]
        goal_distance = float(np.linalg.norm(goal - actual))
        cross_track = float(np.linalg.norm(desired_position - actual))

        curvature = self._curvature_degrees(nearest_index)
        schedule_error = float(sim_time) - float(progress_time)
        (
            constraint_index,
            constraint_position,
            constraint_distance,
            constraint_arc_distance,
            is_curvature_constraint,
        ) = self._active_constraint(actual, nearest_index)
        curvature_pressure = min(
            curvature / self.turn_slowdown_degrees, 1.0
        )
        turn_factor = 1.0 - curvature_pressure * (
            1.0 - self.turn_slowdown_min_factor
        )

        base_speed = float(self._speeds[nearest_index])
        if base_speed <= 1e-5 and nearest_index < len(self._speeds) - 1:
            base_speed = float(np.linalg.norm(self._velocities[nearest_index]))

        # The lookahead is distance-based, but capped so a long straight path
        # does not make a turn target too far away.
        lookahead_distance = float(
            np.clip(
                max(self.min_lookahead_meters, base_speed * self.lookahead_seconds),
                self.min_lookahead_meters,
                self.max_lookahead_meters,
            )
        )
        future_index = nearest_index
        accumulated = 0.0
        while future_index < len(self._positions) - 1 and accumulated < lookahead_distance:
            step = self._positions[future_index + 1] - self._positions[future_index]
            accumulated += float(np.linalg.norm(step))
            future_index += 1
        target_position = self._positions[future_index].copy()

        constraint_is_relevant = (
            self.use_curvature_constraints
            and is_curvature_constraint
            and constraint_arc_distance <= self.constraint_lookahead_meters
        )
        if constraint_is_relevant:
            # Keep the bend inside the lookahead target without staring at one
            # sharp point for several seconds. A full point target made the
            # generated root alternate around the corner and produced visible
            # in-place turns. Blending it with the ordinary forward lookahead
            # rotates movement/facing continuously while the static safety
            # filter still rejects an unsafe corner cut.
            capture_pressure = float(
                np.clip(
                    1.0 - constraint_distance / self.constraint_lookahead_meters,
                    0.0,
                    1.0,
                )
            )
            blend = min(
                0.92,
                self.constraint_target_blend + 0.20 * capture_pressure,
            )
            target_position = (
                constraint_position * blend + target_position * (1.0 - blend)
            )

        tangent = self._direction_at(nearest_index)
        to_target = unit_direction(target_position - actual, tangent)
        correction_weight = min(
            self.max_position_gain,
            self.position_gain * (1.0 + cross_track / max(self.arrival_tolerance_meters, 0.05)),
        )
        movement = unit_direction(
            tangent + correction_weight * (to_target - tangent),
            to_target,
        ).astype(np.float64)
        facing = unit_direction(
            0.45 * tangent + 0.55 * to_target,
            movement,
        ).astype(np.float64)

        # Euclidean goal capture is sufficient. Requiring the nearest sampled
        # path index to also be one of the final two samples creates a terminal
        # dead zone when a loop or a closely parallel segment projects the root
        # to an earlier index even though it is already inside the goal radius.
        near_goal = goal_distance <= self.arrival_tolerance_meters
        after_route = float(sim_time) >= float(self.trajectory.arrival_time)
        arrived = near_goal and (
            not after_route
            or float(sim_time)
            >= float(self.trajectory.arrival_time) + self.stop_after_seconds
        )
        if arrived:
            speed = 0.0
            schedule_factor = 1.0
            state = "ARRIVE"
        elif after_route and goal_distance <= self.arrival_tolerance_meters:
            speed = 0.0
            schedule_factor = 1.0
            state = "IDLE"
        else:
            # Large cross-track error is corrected by direction first; speed
            # is reduced only moderately to avoid the visible stop/go pattern.
            lateral_factor = 1.0 / (1.0 + 0.35 * max(cross_track - self.arrival_tolerance_meters, 0.0))
            constraint_factor = 1.0
            if constraint_is_relevant and constraint_distance <= self.constraint_slowdown_radius_meters:
                blend = np.clip(
                    constraint_distance / self.constraint_slowdown_radius_meters,
                    0.0,
                    1.0,
                )
                constraint_factor = self.constraint_speed_factor + (1.0 - self.constraint_speed_factor) * float(blend)
            schedule_factor = 1.0
            if self.speed_schedule_correction > 0.0:
                # Positive schedule_error means the generated root has made
                # less path progress than the planner clock expects.  Correct
                # only through target_vel, with tight bounds, so MotionBricks
                # remains responsible for the actual gait.
                schedule_factor = float(
                    np.clip(
                        1.0 + self.speed_schedule_correction * schedule_error,
                        self.speed_schedule_min_factor,
                        self.speed_schedule_max_factor,
                    )
                )
            speed = max(0.0, base_speed * turn_factor * lateral_factor * constraint_factor * schedule_factor)
            if nearest_index == 0 and speed > 0.05:
                state = "START"
            elif constraint_is_relevant:
                state = "KEYPOINT"
            elif curvature >= self.turn_slowdown_degrees:
                state = "TURN"
            elif speed <= 0.05:
                state = "WAIT"
            else:
                state = "WALK"

        return ClosedLoopControl(
            desired_position=desired_position.astype(np.float32),
            target_position=target_position.astype(np.float32),
            desired_velocity=(facing * speed).astype(np.float32),
            desired_speed=float(speed),
            movement_direction=movement.astype(np.float32),
            facing_direction=facing.astype(np.float32),
            nearest_index=int(nearest_index),
            progress_time=float(progress_time),
            cross_track_error=float(cross_track),
            curvature_degrees=float(curvature),
            constraint_index=int(constraint_index),
            constraint_position=constraint_position.astype(np.float32),
            constraint_distance=float(constraint_distance),
            schedule_error_seconds=float(schedule_error),
            speed_schedule_factor=float(schedule_factor if "schedule_factor" in locals() else 1.0),
            state=state,
            arrived=bool(arrived),
        )
