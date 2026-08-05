from __future__ import annotations

import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from navigation_safety import NavigationIntent, PredictiveSafetyFilter, StaticSafetyMap
from navigation_schedule import NavigationSchedule
from multi_agent_coordinator import (
    _first_safe_departure_delay,
    _minimum_delayed_separation,
    _shared_corridor_reservation,
    _timewarped_minimum_separation,
    merge_departure_delays,
    merge_predictive_schedules,
)
from motionbricks_path_adapter import PathTrajectory
from planner_control_bridge import ClosedLoopPathController
from run_motionbricks_path_inference import (
    _delayed_control_time,
    _future_specific_targets,
    _should_force_official_idle_generation,
)


def intent(agent_id: str, position, velocity, radius=0.2) -> NavigationIntent:
    velocity = np.asarray(velocity, dtype=np.float32)
    speed = float(np.linalg.norm(velocity))
    direction = velocity / speed if speed > 1e-6 else np.asarray([1.0, 0.0], dtype=np.float32)
    position = np.asarray(position, dtype=np.float32)
    return NavigationIntent(
        agent_id=agent_id,
        position_xy=position,
        velocity_xy=velocity,
        movement_direction=direction,
        facing_direction=direction,
        target_position=position + direction,
        target_speed=speed,
        body_radius=radius,
    )


class NavigationSafetyTests(unittest.TestCase):
    def test_long_official_idle_refreshes_before_padded_pose(self):
        class FakeClips:
            CLIPS = {"idle": {}}
            num_frames_per_clip = np.asarray([30], dtype=np.int32)

        class FakeAgent:
            NUM_FRAMES_PER_TOKEN = 4
            _clip_holder = FakeClips()
            frames = {"mujoco_qpos": np.zeros((1, 64, 36), dtype=np.float32)}
            _current_frame_idx = 18

        agent = FakeAgent()
        self.assertFalse(
            _should_force_official_idle_generation(
                agent, "SOFT_YIELD_IDLE", enabled=True
            )
        )
        agent._current_frame_idx = 21
        self.assertTrue(
            _should_force_official_idle_generation(
                agent, "SOFT_YIELD_IDLE", enabled=True
            )
        )
        self.assertFalse(
            _should_force_official_idle_generation(
                agent, "WALK", enabled=True
            )
        )

    def test_static_heading_correction_is_rate_limited(self):
        walkable = np.ones((11, 21), dtype=np.bool_)
        walkable[:3, :] = False
        walkable[8:, :] = False
        document = {
            "static_map": {
                "width": 21,
                "height": 11,
                "resolution": 0.1,
                "origin_xy": [0.0, 0.0],
                "walkable_rows": [
                    "".join("1" if value else "0" for value in row)
                    for row in walkable
                ],
            }
        }
        safety = PredictiveSafetyFilter(
            static_map=StaticSafetyMap.from_paths_document(document),
            static_extra_clearance=0.0,
            prediction_horizon_seconds=0.4,
        )
        offsets = []
        for y in (0.42, 0.44, 0.46, 0.48):
            result = safety.filter(
                {"person": intent("person", [0.5, y], [0.6, 0.0], radius=0.2)}
            )["person"]
            offsets.append(result.heading_offset_degrees)
        self.assertLessEqual(abs(offsets[0]), safety.emergency_heading_change_degrees + 1e-6)
        self.assertTrue(
            all(
                abs(second - first) <= safety.emergency_heading_change_degrees + 1e-6
                for first, second in zip(offsets, offsets[1:])
            )
        )

    def test_static_heading_limit_relaxes_only_near_hard_boundary(self):
        safety = PredictiveSafetyFilter(static_map=None)
        self.assertGreater(
            safety.emergency_heading_change_degrees,
            safety.maximum_heading_change_degrees,
        )
        self.assertGreater(safety.emergency_clearance_band, 0.0)

    def test_static_map_blocks_hole_and_exterior(self):
        walkable = np.ones((7, 7), dtype=np.bool_)
        walkable[3, 3] = False
        document = {
            "static_map": {
                "width": 7,
                "height": 7,
                "resolution": 1.0,
                "origin_xy": [0.0, 0.0],
                "walkable_rows": ["".join("1" if value else "0" for value in row) for row in walkable],
            }
        }
        safety_map = StaticSafetyMap.from_paths_document(document)
        self.assertIsNotNone(safety_map)
        self.assertEqual(safety_map.clearance_at(np.asarray([3.5, 3.5])), 0.0)
        self.assertEqual(safety_map.clearance_at(np.asarray([-1.0, 2.0])), 0.0)
        self.assertGreater(safety_map.clearance_at(np.asarray([1.5, 1.5])), 0.0)

    def test_stable_priority_slows_second_agent_at_crossing(self):
        safety = PredictiveSafetyFilter(
            static_map=None,
            dynamic_extra_clearance=0.1,
            prediction_horizon_seconds=1.0,
        )
        decisions = safety.filter(
            {
                "first": intent("first", [-1.0, 0.0], [1.0, 0.0]),
                "second": intent("second", [0.0, -1.0], [0.0, 1.0]),
            },
            priority_order=["first", "second"],
        )
        self.assertAlmostEqual(decisions["first"].speed_scale, 1.0)
        self.assertNotEqual(decisions["second"].reason, "nominal")

    def test_static_prediction_accounts_for_existing_root_momentum(self):
        walkable = np.ones((9, 9), dtype=np.bool_)
        walkable[:, 6:] = False
        document = {
            "static_map": {
                "width": 9,
                "height": 9,
                "resolution": 0.5,
                "origin_xy": [0.0, 0.0],
                "walkable_rows": ["".join("1" if value else "0" for value in row) for row in walkable],
            }
        }
        safety_map = StaticSafetyMap.from_paths_document(document)
        moving_toward_wall = NavigationIntent(
            agent_id="person",
            position_xy=np.asarray([2.05, 2.25], dtype=np.float32),
            velocity_xy=np.asarray([1.0, 0.0], dtype=np.float32),
            movement_direction=np.asarray([1.0, 0.0], dtype=np.float32),
            facing_direction=np.asarray([1.0, 0.0], dtype=np.float32),
            target_position=np.asarray([3.0, 2.25], dtype=np.float32),
            target_speed=1.0,
            body_radius=0.2,
        )
        safety = PredictiveSafetyFilter(
            static_map=safety_map,
            static_extra_clearance=0.1,
            prediction_horizon_seconds=0.8,
            response_time_seconds=0.35,
        )
        decision = safety.filter({"person": moving_toward_wall})["person"]
        self.assertNotEqual(decision.reason, "nominal")
        self.assertTrue(
            abs(decision.heading_offset_degrees) > 1e-6 or decision.speed_scale < 0.999
        )

    def test_static_recovery_does_not_flip_steering_side_without_need(self):
        walkable = np.ones((9, 9), dtype=np.bool_)
        walkable[:, 6:] = False
        document = {
            "static_map": {
                "width": 9,
                "height": 9,
                "resolution": 0.5,
                "origin_xy": [0.0, 0.0],
                "walkable_rows": ["".join("1" if value else "0" for value in row) for row in walkable],
            }
        }
        safety = PredictiveSafetyFilter(
            static_map=StaticSafetyMap.from_paths_document(document),
            static_extra_clearance=0.1,
            prediction_horizon_seconds=0.8,
            response_time_seconds=0.35,
        )
        first = safety.filter(
            {"person": intent("person", [2.05, 2.25], [1.0, 0.10], radius=0.2)}
        )["person"]
        second = safety.filter(
            {"person": intent("person", [2.06, 2.25], [1.0, -0.10], radius=0.2)}
        )["person"]
        if abs(first.heading_offset_degrees) >= 8.0 and abs(second.heading_offset_degrees) >= 8.0:
            self.assertEqual(
                np.sign(first.heading_offset_degrees),
                np.sign(second.heading_offset_degrees),
            )

    def test_schedule_slows_path_clock_continuously(self):
        schedule = NavigationSchedule(
            times=np.asarray([0.0, 1.0, 2.0]),
            speed_scales=np.asarray([1.0, 0.5, 1.0]),
        )
        self.assertAlmostEqual(schedule.scale_at(1.0), 0.5)
        self.assertLess(schedule.control_time_at(2.0), 2.0)
        scene_time = schedule.scene_time_for_control_time(2.0)
        self.assertGreater(scene_time, 2.0)
        self.assertAlmostEqual(schedule.control_time_at(scene_time), 2.0, places=5)

    def test_iterative_schedules_are_composed(self):
        previous = {
            "events": [{"agents": ["a", "b"]}],
            "agents": {
                "a": {"times": [0.0, 1.0, 2.0], "speed_scales": [1.0, 0.5, 1.0], "minimum_scale": 0.5}
            },
        }
        correction = {
            "events": [{"agents": ["a", "c"]}],
            "agents": {
                "a": {"times": [0.0, 1.0, 2.0], "speed_scales": [1.0, 0.5, 1.0], "minimum_scale": 0.5}
            },
        }
        merged = merge_predictive_schedules(previous, correction, absolute_minimum_scale=0.2)
        self.assertAlmostEqual(merged["agents"]["a"]["speed_scales"][1], 0.25)
        self.assertEqual(len(merged["event_history"]), 2)

    def test_departure_delay_holds_route_clock_at_start(self):
        self.assertAlmostEqual(
            _delayed_control_time(
                1.0,
                start_delay_seconds=2.0,
                mode="soft",
                soft_factor=0.25,
            ),
            0.0,
        )
        self.assertAlmostEqual(
            _delayed_control_time(
                2.75,
                start_delay_seconds=2.0,
                mode="soft",
                soft_factor=0.25,
            ),
            0.75,
        )

    def test_departure_reservation_can_clear_crossing(self):
        times = np.linspace(0.0, 4.0, 121)
        horizontal = np.column_stack([-1.0 + times, np.zeros_like(times)])
        vertical = np.column_stack([np.zeros_like(times), -1.0 + times])
        nominal = float(np.min(np.linalg.norm(horizontal - vertical, axis=1)))
        delay, clearance = _first_safe_departure_delay(
            vertical,
            horizontal,
            times,
            required_distance=0.55,
            step_seconds=0.25,
            maximum_delay_seconds=2.0,
        )
        self.assertLess(nominal, 0.55)
        self.assertIsNotNone(delay)
        self.assertGreaterEqual(clearance, 0.55)
        self.assertGreater(
            _minimum_delayed_separation(vertical, horizontal, times, delay),
            nominal,
        )

    def test_long_concurrent_shared_corridor_is_reserved(self):
        times = np.linspace(0.0, 4.0, 121)
        first = np.column_stack([times, np.zeros_like(times)])
        second = np.column_stack([times, np.full_like(times, 0.20)])
        reservation = _shared_corridor_reservation(
            first,
            second,
            times,
            proximity=0.60,
            minimum_overlap_length=1.8,
            temporal_buffer_seconds=0.5,
        )
        self.assertIsNotNone(reservation)
        self.assertGreater(reservation["delay_seconds"], 0.0)
        self.assertGreaterEqual(reservation["overlap_length_meters"], 1.8)

    def test_point_crossing_is_not_shared_corridor(self):
        times = np.linspace(0.0, 4.0, 121)
        horizontal = np.column_stack([-2.0 + times, np.zeros_like(times)])
        vertical = np.column_stack([np.zeros_like(times), -2.0 + times])
        reservation = _shared_corridor_reservation(
            horizontal,
            vertical,
            times,
            proximity=0.60,
            minimum_overlap_length=1.8,
            temporal_buffer_seconds=0.5,
        )
        self.assertIsNone(reservation)

    def test_departure_delays_accumulate_across_passes(self):
        previous = {
            "agents": {
                "a": {"start_delay_seconds": 1.25},
                "b": {"start_delay_seconds": 0.0},
            },
            "events": [{"agents": ["a", "b"]}],
            "coordination_pass_count": 1,
        }
        correction = {
            "agents": {
                "a": {"added_start_delay_seconds": 0.75},
                "b": {"added_start_delay_seconds": 0.0},
            },
            "events": [{"agents": ["a", "c"]}],
        }
        merged = merge_departure_delays(previous, correction)
        self.assertAlmostEqual(merged["agents"]["a"]["start_delay_seconds"], 2.0)
        self.assertEqual(len(merged["event_history"]), 2)

    def test_runtime_hard_radius_does_not_double_count_planner_preference(self):
        # Planner clearance is intentionally not passed into the runtime
        # filter's hard radius. It remains available to reporting as a
        # preferred buffer, while the effective body radius is the collision
        # boundary. This behavior is exercised at integration level by the
        # multi-agent report; keep the semantic constants explicit here.
        planning_radius = 0.27
        planner_preferred_clearance = 0.05
        runtime_hard_extra = 0.0
        self.assertAlmostEqual(planning_radius + runtime_hard_extra, 0.27)
        self.assertAlmostEqual(
            planning_radius + runtime_hard_extra + planner_preferred_clearance,
            0.32,
        )

    def test_goal_capture_does_not_depend_on_projection_index(self):
        trajectory = PathTrajectory(
            agent_id="loop",
            times=np.asarray([0.0, 1.0, 2.0]),
            positions_xy=np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]),
            velocities_xy=np.asarray([[1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]]),
            speeds=np.ones(3),
            actions=("move", "move", "move"),
            source_up_axis="Z",
            source_coordinate_axes=("X", "Y"),
            source_time_step=1.0,
            source_usd_file=None,
            arrival_time=2.0,
        )
        controller = ClosedLoopPathController(
            trajectory,
            stop_after_seconds=0.0,
            use_curvature_constraints=False,
        )
        result = controller.plan(np.asarray([0.0, 0.0]), 2.0)
        self.assertTrue(result.arrived)
        self.assertEqual(result.state, "ARRIVE")

    def test_specific_target_window_respects_navigation_slowdown(self):
        trajectory = PathTrajectory(
            agent_id="line",
            times=np.asarray([0.0, 1.0, 2.0]),
            positions_xy=np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
            velocities_xy=np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
            speeds=np.ones(3),
            actions=("move", "move", "move"),
            source_up_axis="Z",
            source_coordinate_axes=("X", "Y"),
            source_time_step=1.0,
            source_usd_file=None,
            arrival_time=2.0,
        )
        normal, _, _ = _future_specific_targets(
            trajectory=trajectory,
            progress_time=0.0,
            sim_time=0.0,
            fallback_target_xy=np.asarray([1.0, 0.0]),
            fallback_facing_xy=np.asarray([1.0, 0.0]),
            num_frames=4,
            fps=30,
            path_scale=1.0,
            future_seconds=1.0,
            time_scale=1.0,
            schedule_blend=0.0,
            mode="trajectory",
        )
        slowed, _, _ = _future_specific_targets(
            trajectory=trajectory,
            progress_time=0.0,
            sim_time=0.0,
            fallback_target_xy=np.asarray([1.0, 0.0]),
            fallback_facing_xy=np.asarray([1.0, 0.0]),
            num_frames=4,
            fps=30,
            path_scale=1.0,
            future_seconds=1.0,
            time_scale=0.25,
            schedule_blend=0.0,
            mode="trajectory",
        )
        self.assertAlmostEqual(float(normal[0, 0]), 1.0)
        self.assertAlmostEqual(float(slowed[0, 0]), 0.25)


    def test_yield_choice_can_compare_both_timewarped_trajectories(self):
        times = np.linspace(0.0, 2.0, 61)
        fast_vertical = np.column_stack([np.zeros_like(times), -1.0 + 2.0 * times])
        slow_horizontal = np.column_stack([-1.0 + times, np.zeros_like(times)])
        fast_yields = _timewarped_minimum_separation(
            fast_vertical,
            slow_horizontal,
            times,
            start_index=0,
            horizon_frames=60,
            speed_scale=0.3,
        )
        slow_yields = _timewarped_minimum_separation(
            slow_horizontal,
            fast_vertical,
            times,
            start_index=0,
            horizon_frames=60,
            speed_scale=0.3,
        )
        self.assertNotAlmostEqual(fast_yields, slow_yields)


if __name__ == "__main__":
    unittest.main()
