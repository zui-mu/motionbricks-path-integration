"""Continuous speed schedules for predictive multi-agent MotionBricks control."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class NavigationSchedule:
    times: np.ndarray
    speed_scales: np.ndarray

    @classmethod
    def identity(cls) -> "NavigationSchedule":
        return cls(
            times=np.asarray([0.0, 1.0], dtype=np.float64),
            speed_scales=np.ones(2, dtype=np.float64),
        )

    @classmethod
    def load(cls, path: Path | str | None, agent_id: str) -> "NavigationSchedule":
        if path is None:
            return cls.identity()
        with Path(path).open("r", encoding="utf-8-sig") as handle:
            document = json.load(handle)
        agents = document.get("agents") if isinstance(document, dict) else None
        record = agents.get(agent_id) if isinstance(agents, dict) else None
        if not isinstance(record, dict):
            return cls.identity()
        times = np.asarray(record.get("times", []), dtype=np.float64)
        scales = np.asarray(record.get("speed_scales", []), dtype=np.float64)
        if times.ndim != 1 or scales.ndim != 1 or len(times) != len(scales) or len(times) < 2:
            raise ValueError(f"invalid navigation schedule for {agent_id}")
        if np.any(np.diff(times) <= 0.0):
            raise ValueError(f"navigation schedule times must be strictly increasing for {agent_id}")
        return cls(times=times, speed_scales=np.clip(scales, 0.05, 1.25))

    def scale_at(self, scene_time: float) -> float:
        return float(np.interp(float(scene_time), self.times, self.speed_scales))

    def control_time_at(self, scene_time: float) -> float:
        """Integrate speed scale so path time slows with a yielding agent."""

        query = float(max(scene_time, 0.0))
        if query <= self.times[0]:
            return query * float(self.speed_scales[0])
        clipped_times = self.times[self.times < query]
        samples = np.concatenate([clipped_times, [query]])
        if samples[0] > 0.0:
            samples = np.concatenate([[0.0], samples])
        scales = np.asarray([self.scale_at(value) for value in samples], dtype=np.float64)
        return float(np.trapezoid(scales, samples))

    def scene_time_for_control_time(self, control_time: float) -> float:
        target = max(float(control_time), 0.0)
        low = 0.0
        minimum_scale = max(float(np.min(self.speed_scales)), 0.05)
        high = max(float(self.times[-1]), target / minimum_scale + 1.0)
        for _ in range(48):
            middle = 0.5 * (low + high)
            if self.control_time_at(middle) < target:
                low = middle
            else:
                high = middle
        return high
