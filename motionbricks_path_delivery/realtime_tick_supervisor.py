"""Deterministic speed-only multi-agent supervision for game-style ticks.

The supervisor never edits MotionBricks poses or root output. It reads the
latest generated root state and scales the next navigation command before it
is sent to the official model. Stable conflict-zone reservations prevent two
agents from simultaneously steering around each other or swapping priority.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping

import numpy as np

from navigation_safety import NavigationIntent


@dataclass(frozen=True)
class TickSafetyDecision:
    speed_scale: float
    target_speed: float
    reason: str
    yielding_to: str | None
    predicted_clearance_meters: float | None
    required_clearance_meters: float | None


def _unit(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64).reshape(2)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-8:
        return np.asarray([1.0, 0.0], dtype=np.float64)
    return value / norm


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
    """Reserve conflict zones and change yielding speed, never heading."""

    def __init__(
        self,
        *,
        tick_seconds: float = 1.0 / 30.0,
        prediction_horizon_seconds: float = 1.8,
        response_time_seconds: float = 0.35,
        prediction_step_seconds: float = 0.05,
        extra_clearance_meters: float = 0.08,
        speed_scales: Iterable[float] = (1.0, 0.85, 0.70, 0.55, 0.40, 0.25, 0.0),
        acceleration_per_second: float = 0.70,
        deceleration_per_second: float = 1.80,
        release_margin_meters: float = 0.12,
        release_ticks: int = 12,
    ) -> None:
        self.tick_seconds = max(float(tick_seconds), 1e-3)
        self.prediction_horizon_seconds = max(float(prediction_horizon_seconds), 0.2)
        self.response_time_seconds = max(float(response_time_seconds), 0.02)
        self.prediction_step_seconds = max(float(prediction_step_seconds), 0.01)
        self.extra_clearance_meters = max(float(extra_clearance_meters), 0.0)
        values = {float(np.clip(value, 0.0, 1.0)) for value in speed_scales}
        values.update({0.0, 1.0})
        self.speed_scales = tuple(sorted(values, reverse=True))
        self.acceleration_per_second = max(float(acceleration_per_second), 0.05)
        self.deceleration_per_second = max(float(deceleration_per_second), 0.05)
        self.release_margin_meters = max(float(release_margin_meters), 0.0)
        self.release_ticks = max(int(release_ticks), 1)
        self._applied_scales: dict[str, float] = {}
        self._yield_targets: dict[str, float] = {}
        self._yielding_to: dict[str, str | None] = {}
        self._clear_ticks: dict[str, int] = {}
        self._pair_leaders: dict[tuple[str, str], str] = {}
        self._pair_clear_ticks: dict[tuple[str, str], int] = {}

    def _pair_prediction(
        self,
        first: NavigationIntent,
        second: NavigationIntent,
    ) -> tuple[float, np.ndarray]:
        first_command = _unit(first.movement_direction) * float(first.target_speed)
        second_command = _unit(second.movement_direction) * float(second.target_speed)
        first_positions = _response_positions(
            first.position_xy,
            first.velocity_xy,
            first_command,
            horizon_seconds=self.prediction_horizon_seconds,
            response_time_seconds=self.response_time_seconds,
            step_seconds=self.prediction_step_seconds,
        )
        second_positions = _response_positions(
            second.position_xy,
            second.velocity_xy,
            second_command,
            horizon_seconds=self.prediction_horizon_seconds,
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
                        if abs(first_distance - second_distance) <= 1e-4:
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
    ) -> float:
        first_positions = _response_positions(
            first.position_xy,
            first.velocity_xy,
            first_command,
            horizon_seconds=self.prediction_horizon_seconds,
            response_time_seconds=self.response_time_seconds,
            step_seconds=self.prediction_step_seconds,
        )
        second_positions = _response_positions(
            second.position_xy,
            second.velocity_xy,
            second_command,
            horizon_seconds=self.prediction_horizon_seconds,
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
                minimum = self._minimum_separation(intent, command, other, other_command)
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
                if clear_ticks < self.release_ticks:
                    wanted = previous_target
                    blocker = previous_blocker
            else:
                self._clear_ticks[agent_id] = 0

            self._yield_targets[agent_id] = wanted
            self._yielding_to[agent_id] = blocker if wanted < 0.999 else None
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

            command = _unit(intent.movement_direction) * float(intent.target_speed) * applied
            accepted[agent_id] = (intent, command)
            if float(intent.target_speed) <= 1e-6:
                reason = "stationary"
            elif applied >= 0.999:
                reason = "nominal"
            elif wanted <= 1e-6:
                reason = "yield_stop"
            else:
                reason = "yield_slowdown"
            result[agent_id] = TickSafetyDecision(
                speed_scale=float(applied),
                target_speed=float(intent.target_speed) * float(applied),
                reason=reason,
                yielding_to=(blocker if applied < 0.999 else None),
                predicted_clearance_meters=clearance,
                required_clearance_meters=required,
            )

        return result
