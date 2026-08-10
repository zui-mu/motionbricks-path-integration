"""Deterministic speed-only multi-agent supervision for game-style ticks.

The supervisor never edits MotionBricks poses or root output. It reads the
latest generated root state and scales the next navigation command before it
is sent to the official model. Stable conflict-zone reservations prevent two
agents from simultaneously steering around each other or swapping priority.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Iterable, Mapping

import numpy as np

from navigation_safety import NavigationIntent, StaticSafetyMap


@dataclass(frozen=True)
class TickSafetyDecision:
    speed_scale: float
    target_speed: float
    reason: str
    yielding_to: str | None
    predicted_clearance_meters: float | None
    required_clearance_meters: float | None
    # Animation-facing state.  The supervisor may inspect continuous speeds
    # internally, but the runner maps this to a small number of stable MB
    # commands instead of asking the gait model to crawl at arbitrary speeds.
    motion_state: str = "WALK"
    # A small, temporary heading change used only when yielding would otherwise
    # turn into an idle wait.  The runner rotates the WASD-like directions by
    # this amount; it never edits a generated MotionBricks root trajectory.
    heading_offset_degrees: float = 0.0
    locomotion_style: str = "walk"


def _unit(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64).reshape(2)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-8:
        return np.asarray([1.0, 0.0], dtype=np.float64)
    return value / norm


def _rotate(vector: np.ndarray, degrees: float) -> np.ndarray:
    angle = math.radians(float(degrees))
    cosine = math.cos(angle)
    sine = math.sin(angle)
    x, y = _unit(vector)
    return np.asarray([cosine * x - sine * y, sine * x + cosine * y], dtype=np.float64)


def _response_positions(
    position: np.ndarray,
    current_velocity: np.ndarray,
    command_velocity: np.ndarray,
    *,
    horizon_seconds: float,
    response_time_seconds: float,
    step_seconds: float,
) -> np.ndarray:
    count = max(2, int(math.ceil(horizon_seconds / step_seconds)) + 1)
    times = np.linspace(0.0, horizon_seconds, count, dtype=np.float64)
    tau = max(float(response_time_seconds), 0.02)
    response_integral = tau * (1.0 - np.exp(-times / tau))
    start = np.asarray(position, dtype=np.float64).reshape(1, 2)
    current = np.asarray(current_velocity, dtype=np.float64).reshape(1, 2)
    command = np.asarray(command_velocity, dtype=np.float64).reshape(1, 2)
    displacement = command * times[:, None] + (current - command) * response_integral[:, None]
    return start + displacement


class MultiAgentTickSupervisor:
    """Reserve conflict zones, preferring yielding over small safe turns."""

    def __init__(
        self,
        *,
        tick_seconds: float = 1.0 / 30.0,
        prediction_horizon_seconds: float = 1.8,
        response_time_seconds: float = 0.35,
        prediction_step_seconds: float = 0.05,
        extra_clearance_meters: float = 0.08,
        speed_scales: Iterable[float] = (1.0, 0.72, 0.0),
        minimum_moving_speed: float = 0.32,
        acceleration_per_second: float = 0.70,
        deceleration_per_second: float = 1.80,
        release_margin_meters: float = 0.12,
        release_ticks: int = 4,
        static_map: StaticSafetyMap | None = None,
        static_extra_clearance_meters: float = 0.0,
        light_turn_enabled: bool = True,
        light_turn_angles_degrees: Iterable[float] = (
            2.0, -2.0, 4.0, -4.0, 6.0, -6.0, 8.0, -8.0,
            10.0, -10.0, 12.0, -12.0, 15.0, -15.0, 18.0, -18.0,
        ),
        light_turn_extra_clearance_meters: float = 0.04,
        light_turn_hard_extra_clearance_meters: float = 0.01,
        light_turn_trend_window_seconds: float = 0.35,
        light_turn_min_trend_gain_meters: float = 0.015,
        light_turn_max_lateral_deviation_meters: float = 0.45,
        light_turn_hold_ticks: int = 8,
        stationary_obstacle_horizon_seconds: float = 2.8,
    ) -> None:
        self.tick_seconds = max(float(tick_seconds), 1e-3)
        self.prediction_horizon_seconds = max(float(prediction_horizon_seconds), 0.2)
        self.response_time_seconds = max(float(response_time_seconds), 0.02)
        self.prediction_step_seconds = max(float(prediction_step_seconds), 0.01)
        self.extra_clearance_meters = max(float(extra_clearance_meters), 0.0)
        values = {float(np.clip(value, 0.0, 1.0)) for value in speed_scales}
        values.update({0.0, 1.0})
        self.speed_scales = tuple(sorted(values, reverse=True))
        self.minimum_moving_speed = max(float(minimum_moving_speed), 0.05)
        self.acceleration_per_second = max(float(acceleration_per_second), 0.05)
        self.deceleration_per_second = max(float(deceleration_per_second), 0.05)
        self.release_margin_meters = max(float(release_margin_meters), 0.0)
        self.release_ticks = max(int(release_ticks), 1)
        self.static_map = static_map
        self.static_extra_clearance_meters = max(float(static_extra_clearance_meters), 0.0)
        self.light_turn_enabled = bool(light_turn_enabled)
        self.light_turn_angles_degrees = tuple(
            float(value)
            for value in light_turn_angles_degrees
            if 1e-4 < abs(float(value)) <= 45.0
        )
        self.light_turn_extra_clearance_meters = max(
            float(light_turn_extra_clearance_meters), 0.0
        )
        self.light_turn_hard_extra_clearance_meters = max(
            float(light_turn_hard_extra_clearance_meters), 0.0
        )
        self.light_turn_trend_window_seconds = max(
            float(light_turn_trend_window_seconds), self.prediction_step_seconds
        )
        self.light_turn_min_trend_gain_meters = max(
            float(light_turn_min_trend_gain_meters), 0.0
        )
        self.light_turn_max_lateral_deviation_meters = max(
            float(light_turn_max_lateral_deviation_meters), 0.05
        )
        self.light_turn_hold_ticks = max(int(light_turn_hold_ticks), 1)
        self.stationary_obstacle_horizon_seconds = max(
            float(stationary_obstacle_horizon_seconds),
            self.prediction_horizon_seconds,
        )
        self._applied_scales: dict[str, float] = {}
        self._yield_targets: dict[str, float] = {}
        self._yielding_to: dict[str, str | None] = {}
        self._clear_ticks: dict[str, int] = {}
        self._pair_leaders: dict[tuple[str, str], str] = {}
        self._pair_clear_ticks: dict[tuple[str, str], int] = {}
        self._light_turn_offsets: dict[str, float] = {}
        self._light_turn_ticks: dict[str, int] = {}

    def _pair_prediction(
        self,
        first: NavigationIntent,
        second: NavigationIntent,
    ) -> tuple[float, np.ndarray]:
        horizon = (
            self.stationary_obstacle_horizon_seconds
            if first.is_stationary_obstacle or second.is_stationary_obstacle
            else self.prediction_horizon_seconds
        )
        first_command = _unit(first.movement_direction) * float(first.target_speed)
        second_command = _unit(second.movement_direction) * float(second.target_speed)
        first_positions = _response_positions(
            first.position_xy,
            first.velocity_xy,
            first_command,
            horizon_seconds=horizon,
            response_time_seconds=self.response_time_seconds,
            step_seconds=self.prediction_step_seconds,
        )
        second_positions = _response_positions(
            second.position_xy,
            second.velocity_xy,
            second_command,
            horizon_seconds=horizon,
            response_time_seconds=self.response_time_seconds,
            step_seconds=self.prediction_step_seconds,
        )
        distances = np.linalg.norm(first_positions - second_positions, axis=1)
        closest_index = int(np.argmin(distances))
        conflict_point = (first_positions[closest_index] + second_positions[closest_index]) * 0.5
        return float(distances[closest_index]), conflict_point

    def _reservation_order(
        self,
        intents: Mapping[str, NavigationIntent],
        base_order: list[str],
    ) -> list[str]:
        base_rank = {agent_id: index for index, agent_id in enumerate(base_order)}
        active_ids = [agent_id for agent_id in base_order if agent_id in intents]
        for first_index, first_id in enumerate(active_ids):
            for second_id in active_ids[first_index + 1 :]:
                first = intents[first_id]
                second = intents[second_id]
                key = tuple(sorted((first_id, second_id)))
                minimum, conflict_point = self._pair_prediction(first, second)
                required = (
                    float(first.body_radius)
                    + float(second.body_radius)
                    + self.extra_clearance_meters
                )
                if minimum + 1e-6 < required:
                    self._pair_clear_ticks[key] = 0
                    if key not in self._pair_leaders:
                        first_distance = float(
                            np.linalg.norm(np.asarray(first.position_xy) - conflict_point)
                        )
                        second_distance = float(
                            np.linalg.norm(np.asarray(second.position_xy) - conflict_point)
                        )
                        if first.is_stationary_obstacle != second.is_stationary_obstacle:
                            leader = first_id if first.is_stationary_obstacle else second_id
                        elif abs(first_distance - second_distance) <= 1e-4:
                            leader = min(
                                (first_id, second_id),
                                key=lambda item: base_rank[item],
                            )
                        else:
                            leader = first_id if first_distance < second_distance else second_id
                        self._pair_leaders[key] = leader
                elif key in self._pair_leaders:
                    current_distance = float(
                        np.linalg.norm(
                            np.asarray(first.position_xy) - np.asarray(second.position_xy)
                        )
                    )
                    if current_distance >= required + self.release_margin_meters:
                        clear_ticks = self._pair_clear_ticks.get(key, 0) + 1
                        self._pair_clear_ticks[key] = clear_ticks
                        if clear_ticks >= self.release_ticks:
                            del self._pair_leaders[key]
                            del self._pair_clear_ticks[key]
                    else:
                        self._pair_clear_ticks[key] = 0

        wins = {agent_id: 0 for agent_id in active_ids}
        losses = {agent_id: 0 for agent_id in active_ids}
        for pair, leader in self._pair_leaders.items():
            if pair[0] not in intents or pair[1] not in intents:
                continue
            follower = pair[1] if leader == pair[0] else pair[0]
            wins[leader] += 1
            losses[follower] += 1
        return sorted(
            active_ids,
            key=lambda agent_id: (
                losses[agent_id] - wins[agent_id],
                base_rank[agent_id],
            ),
        )

    def _minimum_separation(
        self,
        first: NavigationIntent,
        first_command: np.ndarray,
        second: NavigationIntent,
        second_command: np.ndarray,
        *,
        horizon_seconds: float | None = None,
    ) -> float:
        horizon = float(horizon_seconds or self.prediction_horizon_seconds)
        first_positions = _response_positions(
            first.position_xy,
            first.velocity_xy,
            first_command,
            horizon_seconds=horizon,
            response_time_seconds=self.response_time_seconds,
            step_seconds=self.prediction_step_seconds,
        )
        second_positions = _response_positions(
            second.position_xy,
            second.velocity_xy,
            second_command,
            horizon_seconds=horizon,
            response_time_seconds=self.response_time_seconds,
            step_seconds=self.prediction_step_seconds,
        )
        return float(np.min(np.linalg.norm(first_positions - second_positions, axis=1)))

    def _safe_scale(
        self,
        agent_id: str,
        intent: NavigationIntent,
        accepted: Mapping[str, tuple[NavigationIntent, np.ndarray]],
    ) -> tuple[float, str | None, float | None, float | None]:
        if not accepted or float(intent.target_speed) <= 1e-6:
            return 1.0, None, None, None
        direction = _unit(intent.movement_direction)
        best_clearance: float | None = None
        best_required: float | None = None
        blocker: str | None = None
        for scale in self.speed_scales:
            command = direction * float(intent.target_speed) * scale
            safe = True
            minimum_for_scale = float("inf")
            required_for_scale = 0.0
            blocking_for_scale: str | None = None
            for other_id, (other, other_command) in accepted.items():
                horizon = (
                    self.stationary_obstacle_horizon_seconds
                    if other.is_stationary_obstacle or intent.is_stationary_obstacle
                    else self.prediction_horizon_seconds
                )
                minimum = self._minimum_separation(
                    intent,
                    command,
                    other,
                    other_command,
                    horizon_seconds=horizon,
                )
                required = (
                    float(intent.body_radius)
                    + float(other.body_radius)
                    + self.extra_clearance_meters
                )
                if minimum < minimum_for_scale:
                    minimum_for_scale = minimum
                    required_for_scale = required
                    blocking_for_scale = other_id
                if minimum + 1e-6 < required:
                    safe = False
            if best_clearance is None or minimum_for_scale > best_clearance:
                best_clearance = minimum_for_scale
                best_required = required_for_scale
                blocker = blocking_for_scale
            if safe:
                return scale, (blocking_for_scale if scale < 0.999 else None), minimum_for_scale, required_for_scale
        return 0.0, blocker, best_clearance, best_required

    def _light_turn_candidate(
        self,
        intent: NavigationIntent,
        direction: np.ndarray,
        accepted: Mapping[str, tuple[NavigationIntent, np.ndarray]],
    ) -> tuple[bool, str | None, float | None, float | None, float]:
        """Check a candidate heading against collision, trend, and static limits.

        The normal dynamic clearance is a comfort margin.  A candidate is only
        rejected immediately when it violates the hard body-overlap margin, or
        when a currently tight gap is still closing after the turn has had time
        to take effect.  This permits a small transient clearance dip while
        still rejecting turns that genuinely head into another person.
        """

        command = _unit(direction) * float(intent.target_speed)
        best_clearance: float | None = None
        best_required: float | None = None
        blocker: str | None = None
        for other_id, (other, other_command) in accepted.items():
            horizon = (
                self.stationary_obstacle_horizon_seconds
                if other.is_stationary_obstacle or intent.is_stationary_obstacle
                else self.prediction_horizon_seconds
            )
            first_positions = _response_positions(
                intent.position_xy,
                intent.velocity_xy,
                command,
                horizon_seconds=horizon,
                response_time_seconds=self.response_time_seconds,
                step_seconds=self.prediction_step_seconds,
            )
            second_positions = _response_positions(
                other.position_xy,
                other.velocity_xy,
                other_command,
                horizon_seconds=horizon,
                response_time_seconds=self.response_time_seconds,
                step_seconds=self.prediction_step_seconds,
            )
            distances = np.linalg.norm(first_positions - second_positions, axis=1)
            minimum = float(np.min(distances))
            hard_required = (
                float(intent.body_radius)
                + float(other.body_radius)
                + self.light_turn_hard_extra_clearance_meters
            )
            comfort_required = (
                float(intent.body_radius)
                + float(other.body_radius)
                + self.extra_clearance_meters
                + self.light_turn_extra_clearance_meters
            )
            trend_index = min(
                len(distances) - 1,
                max(
                    1,
                    int(math.ceil(
                        self.light_turn_trend_window_seconds
                        / self.prediction_step_seconds
                    )),
                ),
            )
            current_distance = float(distances[0])
            trend_gain = float(distances[trend_index] - current_distance)
            future_min = float(np.min(distances[trend_index:]))
            future_min_after_current = (
                float(np.min(distances[1:])) if len(distances) > 1 else current_distance
            )
            if best_clearance is None or minimum < best_clearance:
                best_clearance = minimum
                best_required = comfort_required
                blocker = other_id
            if minimum + 1e-6 < hard_required:
                if current_distance + 1e-6 >= hard_required:
                    return False, blocker, best_clearance, best_required, 0.0
                # If the characters are already inside the hard body margin,
                # rejecting every candidate freezes the lower-priority agent in
                # place.  Permit only escape turns that quickly increase the
                # separation and do not make the immediate overlap worse.
                if (
                    trend_gain < self.light_turn_min_trend_gain_meters
                    or future_min_after_current < current_distance - 0.02
                ):
                    return False, blocker, best_clearance, best_required, 0.0

            # If the current gap is inside the comfort margin, require the
            # turn to show a clear positive trend after MotionBrick's response
            # delay.  We intentionally do not require every future sample to
            # exceed the comfort margin.
            if current_distance < comfort_required:
                if (
                    trend_gain < self.light_turn_min_trend_gain_meters
                    and future_min < comfort_required
                ):
                    return False, blocker, best_clearance, best_required, 0.0

        positions = _response_positions(
            intent.position_xy,
            intent.velocity_xy,
            command,
            horizon_seconds=self.prediction_horizon_seconds,
            response_time_seconds=self.response_time_seconds,
            step_seconds=self.prediction_step_seconds,
        )
        nominal = _unit(intent.movement_direction)
        lateral_axis = np.asarray([-nominal[1], nominal[0]], dtype=np.float64)
        displacement = positions - positions[0]
        lateral_deviation = float(np.max(np.abs(displacement @ lateral_axis)))
        if lateral_deviation > self.light_turn_max_lateral_deviation_meters + 1e-6:
            return False, blocker, best_clearance, best_required, lateral_deviation

        if self.static_map is not None:
            required_static = float(intent.body_radius) + self.static_extra_clearance_meters
            static_clearance = self.static_map.points_min_clearance(positions)
            if static_clearance + 1e-6 < required_static:
                return False, blocker, best_clearance, best_required, lateral_deviation
        return True, blocker, best_clearance, best_required, lateral_deviation

    def _try_light_turn(
        self,
        agent_id: str,
        intent: NavigationIntent,
        accepted: Mapping[str, tuple[NavigationIntent, np.ndarray]],
        *,
        hold_only: bool,
    ) -> tuple[NavigationIntent, float, str | None, float | None, float | None] | None:
        # A sidestep is only safe when we can also inspect the static corridor.
        # Without the exported map, retain the original speed-only behavior.
        if (
            not self.light_turn_enabled
            or self.static_map is None
            or float(intent.target_speed) <= 1e-6
        ):
            return None
        previous = self._light_turn_offsets.get(agent_id)
        candidates: list[float] = []
        if previous is not None and self._light_turn_ticks.get(agent_id, 0) > 0:
            candidates.append(previous)
        if not hold_only:
            candidates.extend(self.light_turn_angles_degrees)
        if not candidates:
            return None

        valid: list[tuple[tuple[float, float, float], NavigationIntent, float, str | None, float | None, float | None]] = []
        for offset in dict.fromkeys(candidates):
            direction = _rotate(intent.movement_direction, offset)
            safe, blocker, clearance, required, lateral_deviation = self._light_turn_candidate(
                intent,
                direction,
                accepted,
            )
            if not safe:
                continue
            endpoint = np.asarray(intent.position_xy, dtype=np.float64) + direction * float(intent.target_speed) * self.prediction_horizon_seconds
            goal_distance = float(np.linalg.norm(np.asarray(intent.target_position) - endpoint))
            # A retained turn wins while its short hold is active.  Otherwise
            # prefer the smallest turn, then the candidate that stays closer to
            # the path look-ahead target and leaves more dynamic clearance.
            opposite_turn = (
                previous is not None
                and abs(previous) > 1e-4
                and float(offset) * float(previous) < 0.0
            )
            # Keep the current side during the hold interval and strongly
            # discourage an immediate left/right reversal.  Among the
            # remaining candidates, the smallest angle wins first; path and
            # goal alignment break ties, with clearance as the final tie-break.
            score = (
                0.0 if previous is not None and abs(offset - previous) < 1e-4 else (1.0 if opposite_turn else 0.0),
                abs(offset),
                goal_distance + lateral_deviation * 0.50,
                -(clearance if clearance is not None else float("inf")),
            )
            turned = replace(
                intent,
                movement_direction=direction.astype(np.float32),
                facing_direction=direction.astype(np.float32),
            )
            valid.append((score, turned, float(offset), blocker, clearance, required))
        if not valid:
            return None
        _, turned, offset, blocker, clearance, required = min(valid, key=lambda item: item[0])
        self._light_turn_offsets[agent_id] = offset
        if not hold_only:
            self._light_turn_ticks[agent_id] = self.light_turn_hold_ticks
        return turned, offset, blocker, clearance, required

    def step(
        self,
        intents: Mapping[str, NavigationIntent],
        *,
        priority_order: Iterable[str] | None = None,
    ) -> dict[str, TickSafetyDecision]:
        base_order = list(priority_order or intents.keys())
        base_order.extend(agent_id for agent_id in intents if agent_id not in base_order)
        ordered = self._reservation_order(intents, base_order)
        accepted: dict[str, tuple[NavigationIntent, np.ndarray]] = {}
        result: dict[str, TickSafetyDecision] = {}

        for agent_id in ordered:
            intent = intents.get(agent_id)
            if intent is None:
                continue
            wanted, blocker, clearance, required = self._safe_scale(agent_id, intent, accepted)
            effective_intent = intent
            heading_offset = 0.0
            light_turn_active = False
            locomotion_style = str(getattr(intent, "locomotion_style", "walk"))
            blocker_is_stationary = (
                blocker is not None
                and blocker in accepted
                and accepted[blocker][0].is_stationary_obstacle
            )

            # Keep an already chosen sidestep only while the ordinary straight
            # command is still blocked.  Once the future prediction says the
            # route is clear, immediately return to the static-path direction
            # instead of dragging a stale heading offset through empty space.
            should_hold_turn = (
                self._light_turn_ticks.get(agent_id, 0) > 0
                and wanted < 0.999
                and blocker_is_stationary
            )
            held_turn = (
                self._try_light_turn(
                    agent_id,
                    intent,
                    accepted,
                    hold_only=True,
                )
                if should_hold_turn
                else None
            )
            if held_turn is not None:
                effective_intent, heading_offset, blocker, clearance, required = held_turn
                wanted = 1.0
                light_turn_active = True
                self._light_turn_ticks[agent_id] -= 1
            elif blocker_is_stationary:
                # Moving-person conflicts are resolved by priority yielding, regardless
                # of whether the follower is walking or using walk_stealth.  Parked
                # people are different: they will not clear the path, so a small
                # statically-safe sidestep is the natural response.
                light_turn = self._try_light_turn(
                    agent_id,
                    intent,
                    accepted,
                    hold_only=False,
                )
                if light_turn is not None:
                    effective_intent, heading_offset, blocker, clearance, required = light_turn
                    wanted = 1.0
                    light_turn_active = True
                    self._light_turn_ticks[agent_id] -= 1
                else:
                    self._light_turn_offsets.pop(agent_id, None)
                    self._light_turn_ticks.pop(agent_id, None)
            else:
                self._light_turn_offsets.pop(agent_id, None)
                self._light_turn_ticks.pop(agent_id, None)
            previous_target = self._yield_targets.get(agent_id, 1.0)
            previous_blocker = self._yielding_to.get(agent_id)

            safely_released = (
                wanted >= 0.999
                and (
                    clearance is None
                    or required is None
                    or clearance >= required + self.release_margin_meters
                )
            )
            if previous_target < 0.999 and safely_released:
                clear_ticks = self._clear_ticks.get(agent_id, 0) + 1
                self._clear_ticks[agent_id] = clear_ticks
                if clear_ticks < self.release_ticks and not light_turn_active:
                    wanted = previous_target
                    blocker = previous_blocker
            else:
                self._clear_ticks[agent_id] = 0

            self._yield_targets[agent_id] = wanted
            self._yielding_to[agent_id] = blocker if wanted < 0.999 else None
            if light_turn_active:
                applied = 1.0
            else:
                previous_applied = self._applied_scales.get(agent_id, 1.0)
                if wanted < previous_applied:
                    applied = max(
                        wanted,
                        previous_applied - self.deceleration_per_second * self.tick_seconds,
                    )
                else:
                    applied = min(
                        wanted,
                        previous_applied + self.acceleration_per_second * self.tick_seconds,
                    )
            self._applied_scales[agent_id] = float(applied)

            command = _unit(effective_intent.movement_direction) * float(effective_intent.target_speed) * applied
            accepted[agent_id] = (effective_intent, command)
            effective_speed = float(effective_intent.target_speed) * float(applied)
            if float(effective_intent.target_speed) <= 1e-6:
                reason = "stationary"
                motion_state = "WAIT"
                reported_speed = 0.0
            elif applied < 0.999 and effective_speed < self.minimum_moving_speed:
                # A humanoid should wait for a clear gap rather than receive
                # a stream of sub-gait-speed locomotion requests.
                reason = "yield_wait"
                motion_state = "WAIT"
                reported_speed = 0.0
            elif applied >= 0.999:
                reason = "yield_light_turn" if light_turn_active else "nominal"
                motion_state = "WALK"
                reported_speed = effective_speed
            else:
                reason = "yield_slowdown"
                motion_state = "SLOW"
                reported_speed = effective_speed
            result[agent_id] = TickSafetyDecision(
                speed_scale=float(applied),
                target_speed=reported_speed,
                reason=reason,
                yielding_to=(blocker if applied < 0.999 else None),
                predicted_clearance_meters=clearance,
                required_clearance_meters=required,
                motion_state=motion_state,
                heading_offset_degrees=float(heading_offset),
                locomotion_style=locomotion_style,
            )

        return result
