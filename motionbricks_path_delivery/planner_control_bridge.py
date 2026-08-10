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
    terminal_predicted_stop_distance: float
    terminal_remaining_distance: float
    terminal_lateral_error: float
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
        position_gain: float = 0.35,
        max_position_gain: float = 0.75,
        use_path_correction: bool = True,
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
        terminal_deceleration_distance_meters: float = 0.90,
        terminal_capture_speed_mps: float = 0.32,
        terminal_min_approach_speed_mps: float = 0.18,
        terminal_max_settle_seconds: float = 1.20,
        terminal_idle_base_distance_meters: float = 0.10,
        terminal_idle_speed_seconds: float = 0.45,
        terminal_max_cross_track_meters: float = 0.35,
        terminal_monitor_distance_meters: float = 1.50,
        terminal_slow_speed_mps: float = 0.55,
        terminal_release_tolerance_meters: float = 0.05,
        terminal_min_heading_alignment: float = 0.35,
        route_recovery_distance_meters: float = 0.75,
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
        self.use_path_correction = bool(use_path_correction)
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
        self.terminal_deceleration_distance_meters = max(
            float(terminal_deceleration_distance_meters),
            self.arrival_tolerance_meters + 0.10,
        )
        self.terminal_capture_speed_mps = max(float(terminal_capture_speed_mps), 0.02)
        self.terminal_min_approach_speed_mps = max(float(terminal_min_approach_speed_mps), 0.05)
        self.terminal_max_settle_seconds = max(float(terminal_max_settle_seconds), 0.10)
        self.terminal_idle_base_distance_meters = max(
            float(terminal_idle_base_distance_meters), 0.0
        )
        self.terminal_idle_speed_seconds = max(float(terminal_idle_speed_seconds), 0.0)
        self.terminal_max_cross_track_meters = max(
            float(terminal_max_cross_track_meters),
            self.arrival_tolerance_meters,
        )
        self.terminal_monitor_distance_meters = max(
            float(terminal_monitor_distance_meters),
            self.terminal_deceleration_distance_meters,
        )
        self.terminal_slow_speed_mps = max(float(terminal_slow_speed_mps), 0.05)
        self.terminal_release_tolerance_meters = max(
            float(terminal_release_tolerance_meters), 0.02
        )
        self.terminal_min_heading_alignment = float(
            np.clip(terminal_min_heading_alignment, -1.0, 1.0)
        )
        self.route_recovery_distance_meters = max(
            float(route_recovery_distance_meters), 0.05
        )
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
        self._terminal_latched = False
        self._terminal_heading: np.ndarray | None = None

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

    @property
    def terminal_latched(self) -> bool:
        return bool(self._terminal_latched)

    def _compute_arc_lengths(self) -> np.ndarray:
        if len(self._positions) <= 1:
            return np.zeros(len(self._positions), dtype=np.float64)
        steps = np.linalg.norm(np.diff(self._positions, axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(steps)]).astype(np.float64)

    def _distance_to_path(self, actual_xy: np.ndarray) -> float:
        """Return the geometric distance from a root to the route polyline."""

        actual = np.asarray(actual_xy, dtype=np.float64).reshape(2)
        if len(self._positions) <= 1:
            return float(np.linalg.norm(actual - self._positions[0]))
        starts = self._positions[:-1]
        segments = self._positions[1:] - starts
        lengths_squared = np.einsum("ij,ij->i", segments, segments)
        offsets = actual[None, :] - starts
        fractions = np.divide(
            np.einsum("ij,ij->i", offsets, segments),
            lengths_squared,
            out=np.zeros_like(lengths_squared),
            where=lengths_squared > 1e-10,
        )
        closest = starts + segments * np.clip(fractions, 0.0, 1.0)[:, None]
        return float(np.min(np.linalg.norm(closest - actual[None, :], axis=1)))

    def _search_indices(self) -> np.ndarray:
        # Searching a local window prevents the nearest point from jumping
        # backwards when a route folds back near itself.
        radius = max(30, int(round(self.lookahead_seconds * 3.0 * 30.0)))
        start = max(0, self._cursor - radius)
        end = min(len(self._positions), self._cursor + radius + 1)
        return np.arange(start, end, dtype=np.int32)

    def _project(
        self,
        actual_xy: np.ndarray,
        *,
        maximum_advance_meters: float | None = None,
    ) -> tuple[int, float]:
        actual = np.asarray(actual_xy, dtype=np.float64).reshape(2)
        candidates = self._search_indices()
        distances = np.linalg.norm(self._positions[candidates] - actual[None, :], axis=1)
        candidate = int(candidates[int(np.argmin(distances))])
        # Never move the progress cursor backwards or jump across a nearby
        # parallel/crossing branch. A generated root may be physically close
        # to a later route segment while still travelling on the current one;
        # accepting that nearest sample would abruptly rewrite virtual WASD
        # direction and is the source of large red-line detours.
        maximum_index = len(self._positions) - 1
        if maximum_advance_meters is not None:
            maximum_index = self._index_at_arc_offset(
                self._cursor,
                max(float(maximum_advance_meters), 0.01),
            )
        candidate = min(candidate, maximum_index)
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

    def _forward_index(self, start_index: int, distance: float) -> int:
        """Return the path sample approximately ``distance`` metres ahead."""

        index = int(np.clip(start_index, 0, len(self._positions) - 1))
        remaining = max(float(distance), 0.0)
        while index < len(self._positions) - 1 and remaining > 0.0:
            remaining -= float(
                np.linalg.norm(self._positions[index + 1] - self._positions[index])
            )
            index += 1
        return index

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
        actual_speed_mps: float | None = None,
        actual_velocity_xy: np.ndarray | None = None,
        command_latency_seconds: float = 0.0,
    ) -> ClosedLoopControl:
        actual = np.asarray(actual_xy, dtype=np.float64).reshape(2)
        actual_speed = max(float(actual_speed_mps or 0.0), 0.0)
        progress_advance_limit = max(0.12, actual_speed * 0.12 + 0.08)
        nearest_index, progress_time = self._project(
            actual,
            maximum_advance_meters=progress_advance_limit,
        )
        desired_position = self._positions[nearest_index]
        goal = self._positions[-1]
        goal_distance = float(np.linalg.norm(goal - actual))
        cross_track = float(np.linalg.norm(desired_position - actual))
        terminal_cross_track = self._distance_to_path(actual)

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
        future_index = self._forward_index(nearest_index, lookahead_distance)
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
        # When the generated root is outside the centreline, looking less far
        # ahead produces an earlier, still-WASD-like rejoin direction. It does
        # not send a point target to MotionBricks or modify the generated root.
        if self.use_path_correction and cross_track > self.arrival_tolerance_meters:
            recovery_distance = float(
                np.clip(
                    lookahead_distance
                    / (1.0 + cross_track / self.route_recovery_distance_meters),
                    self.min_lookahead_meters,
                    lookahead_distance,
                )
            )
            target_position = self._positions[
                self._forward_index(nearest_index, recovery_distance)
            ].copy()
        to_target = unit_direction(target_position - actual, tangent)
        if self.use_path_correction:
            correction_weight = min(
                self.max_position_gain,
                self.position_gain * (1.0 + cross_track / max(self.arrival_tolerance_meters, 0.05)),
            )
            movement = unit_direction(
                tangent + correction_weight * (to_target - tangent),
                to_target,
            ).astype(np.float64)
        else:
            # Pure WASD translation: the smoothed static route tangent is the
            # virtual key direction. Generated root drift is observed but does
            # not create a new steering command.
            movement = tangent.copy()
        facing = movement.copy()

        terminal_heading = self._direction_at(len(self._positions) - 1).astype(np.float64)
        remaining_vector = goal - actual
        terminal_lateral_error = float(
            abs(terminal_heading[0] * remaining_vector[1] - terminal_heading[1] * remaining_vector[0])
        )
        measured_velocity = (
            np.zeros(2, dtype=np.float64)
            if actual_velocity_xy is None
            else np.asarray(actual_velocity_xy, dtype=np.float64).reshape(2)
        )
        measured_speed = float(np.linalg.norm(measured_velocity))
        travel_heading = unit_direction(
            measured_velocity if measured_speed >= 0.08 else terminal_heading,
            terminal_heading,
        ).astype(np.float64)
        remaining_along_motion = float(np.dot(remaining_vector, travel_heading))
        heading_alignment = float(np.dot(travel_heading, terminal_heading))
        # ``ARRIVE`` is committed immediately by the realtime runner, even in
        # the middle of a MotionBricks control block.  Therefore the natural
        # stop estimate should describe only the residual motion after
        # releasing W.  Counting the remaining control-block latency here made
        # low-speed agents release too early and stop short of the goal.
        predicted_stop_distance = (
            self.terminal_idle_base_distance_meters
            + actual_speed * self.terminal_idle_speed_seconds
        )
        terminal_zone = (
            goal_distance <= self.terminal_monitor_distance_meters
            and terminal_cross_track <= self.terminal_max_cross_track_meters
        )
        release_for_natural_stop = (
            terminal_zone
            # Release W when the measured root motion after the immediate
            # idle command is already enough to coast into the goal.
            # A fixed speed gate made fast-but-close agents keep chasing the
            # goal, overshoot, and then visibly fold back.
            and terminal_lateral_error <= self.terminal_max_cross_track_meters
            and goal_distance
            <= predicted_stop_distance + self.terminal_release_tolerance_meters
            and (
                heading_alignment >= self.terminal_min_heading_alignment
                or goal_distance <= self.arrival_tolerance_meters
            )
            and remaining_along_motion
            <= predicted_stop_distance + self.terminal_release_tolerance_meters
        )
        if release_for_natural_stop and not self._terminal_latched:
            self._terminal_latched = True
            # Official keyboard idle keeps the movement hint aligned with the
            # recent qvel, not with a precise goal vector.  Capturing the
            # current travel heading makes ARRIVE behave like releasing W:
            # preserve momentum/facing context and let MotionBricks settle.
            self._terminal_heading = travel_heading.copy()

        if self._terminal_latched:
            speed = 0.0
            schedule_factor = 1.0
            state = "ARRIVE"
            arrived = True
            target_position = goal.copy()
            # Keep the release-time travel direction in the control dictionary.
            # Idle itself suppresses root translation, so this represents
            # releasing W while preserving the current momentum context.
            movement = (
                self._terminal_heading.copy()
                if self._terminal_heading is not None
                else self._direction_at(len(self._positions) - 1)
            )
            facing = (
                self._terminal_heading.copy()
                if self._terminal_heading is not None
                else self._direction_at(len(self._positions) - 1)
            )
        elif terminal_zone:
            # Slow down in a natural gait, then re-evaluate actual root speed
            # and stopping distance every frame before the final release.
            speed = min(base_speed, self.terminal_slow_speed_mps)
            schedule_factor = 1.0
            state = "TERMINAL_SLOW"
            arrived = False
            target_position = goal.copy()
            movement = terminal_heading.copy()
            facing = movement.copy()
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
            if goal_distance <= self.terminal_deceleration_distance_meters:
                brake_range = max(
                    self.terminal_deceleration_distance_meters - self.arrival_tolerance_meters,
                    0.10,
                )
                phase = float(
                    np.clip(
                        (goal_distance - self.arrival_tolerance_meters) / brake_range,
                        0.0,
                        1.0,
                    )
                )
                phase = phase * phase * (3.0 - 2.0 * phase)
                speed = min(
                    speed,
                    self.terminal_min_approach_speed_mps
                    + (base_speed - self.terminal_min_approach_speed_mps) * phase,
                )
                state = "DECELERATING"
            elif nearest_index == 0 and speed > 0.05:
                state = "START"
            elif constraint_is_relevant:
                state = "KEYPOINT"
            elif curvature >= self.turn_slowdown_degrees:
                state = "TURN"
            elif speed <= 0.05:
                state = "WAIT"
            else:
                state = "WALK"
            arrived = False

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
            terminal_predicted_stop_distance=float(predicted_stop_distance),
            terminal_remaining_distance=float(remaining_along_motion),
            terminal_lateral_error=float(terminal_lateral_error),
            state=state,
            arrived=bool(arrived),
        )
