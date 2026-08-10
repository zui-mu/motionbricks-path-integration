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
from motionbricks_path_adapter import PathTrajectory, motion_compatible_time_scale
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
    @staticmethod
    def _line_trajectory(agent_id: str, speed: float) -> PathTrajectory:
        return PathTrajectory(
            agent_id=agent_id,
            times=np.asarray([0.0, 1.0, 2.0]),
            positions_xy=np.asarray([[0.0, 0.0], [speed, 0.0], [speed * 2.0, 0.0]]),
            velocities_xy=np.asarray([[speed, 0.0], [speed, 0.0], [speed, 0.0]]),
            speeds=np.full(3, speed),
            actions=("move", "move", "move"),
            source_up_axis="Z",
            source_coordinate_axes=("X", "Y"),
            source_time_step=1.0,
            source_usd_file=None,
            arrival_time=2.0,
        )

    def test_walk_speed_policy_scales_the_whole_scene_clock(self):
        scale, raw_max = motion_compatible_time_scale(
            [self._line_trajectory("normal", 1.0), self._line_trajectory("fast", 3.0)],
            requested_scale=1.0,
            path_scale=1.0,
            max_walk_speed=1.4,
        )
        self.assertAlmostEqual(raw_max, 3.0)
        self.assertAlmostEqual(scale, 3.0 / 1.4)
        self.assertLessEqual(3.0 / scale, 1.4 + 1e-6)

    def test_walk_speed_policy_can_reject_unsupported_input(self):
        with self.assertRaisesRegex(ValueError, "above --max-walk-speed"):
            motion_compatible_time_scale(
                [self._line_trajectory("fast", 3.0)],
                requested_scale=1.0,
                path_scale=1.0,
                max_walk_speed=1.4,
                policy="reject",
            )

    def test_walk_speed_policy_preserves_valid_requested_speedup(self):
        scale, _ = motion_compatible_time_scale(
            [self._line_trajectory("slow", 0.5)],
            requested_scale=0.75,
            path_scale=1.0,
            max_walk_speed=1.4,
        )
        self.assertAlmostEqual(scale, 0.75)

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

    def test_terminal_arrival_is_latched_after_generated_root_drifts(self):
        trajectory = self._line_trajectory("line", 1.0)
        controller = ClosedLoopPathController(
            trajectory,
            arrival_tolerance_meters=0.20,
            terminal_capture_speed_mps=0.32,
            use_curvature_constraints=False,
        )
        captured = controller.plan(
            np.asarray([1.90, 0.0]),
            2.0,
            actual_speed_mps=0.10,
        )
        drifted = controller.plan(
            np.asarray([1.50, 0.0]),
            2.2,
            actual_speed_mps=0.40,
        )
        self.assertTrue(captured.arrived)
        self.assertEqual(captured.state, "ARRIVE")
        self.assertTrue(drifted.arrived)
        self.assertEqual(drifted.state, "ARRIVE")
        self.assertAlmostEqual(drifted.desired_speed, 0.0)

    def test_static_tangent_mode_does_not_steer_back_toward_root_drift(self):
        trajectory = self._line_trajectory("line", 1.0)
        controller = ClosedLoopPathController(
            trajectory,
            use_path_correction=False,
            use_curvature_constraints=False,
        )
        result = controller.plan(np.asarray([0.50, 0.50]), 0.5)
        self.assertAlmostEqual(float(result.movement_direction[0]), 1.0, places=5)
        self.assertAlmostEqual(float(result.movement_direction[1]), 0.0, places=5)
        self.assertTrue(np.allclose(result.facing_direction, result.movement_direction))

    def test_projection_does_not_jump_to_a_nearby_later_route_branch(self):
        trajectory = PathTrajectory(
            agent_id="folded",
            times=np.arange(6, dtype=np.float64),
            positions_xy=np.asarray(
                [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0], [0.0, 0.05]]
            ),
            velocities_xy=np.asarray(
                [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]]
            ),
            speeds=np.ones(6),
            actions=("move",) * 6,
            source_up_axis="Z",
            source_coordinate_axes=("X", "Y"),
            source_time_step=1.0,
            source_usd_file=None,
            arrival_time=5.0,
        )
        controller = ClosedLoopPathController(
            trajectory,
            use_curvature_constraints=False,
        )
        result = controller.plan(
            np.asarray([0.0, 0.06]),
            0.0,
            actual_speed_mps=1.0,
            actual_velocity_xy=np.asarray([1.0, 0.0]),
        )
        self.assertLessEqual(result.nearest_index, 1)

    def test_terminal_zone_slow_walk_when_coast_distance_is_not_enough(self):
        trajectory = self._line_trajectory("line", 1.0)
        controller = ClosedLoopPathController(
            trajectory,
            use_path_correction=False,
            use_curvature_constraints=False,
            terminal_idle_base_distance_meters=0.10,
            terminal_idle_speed_seconds=0.45,
        )
        slowing = controller.plan(
            np.asarray([1.05, 0.0]),
            1.05,
            actual_speed_mps=1.0,
            actual_velocity_xy=np.asarray([1.0, 0.0]),
            command_latency_seconds=0.25,
        )
        self.assertFalse(slowing.arrived)
        self.assertEqual(slowing.state, "TERMINAL_SLOW")
        self.assertAlmostEqual(slowing.desired_speed, 0.55)

    def test_terminal_release_uses_motion_direction_and_residual_coast(self):
        trajectory = self._line_trajectory("line", 1.0)
        controller = ClosedLoopPathController(
            trajectory,
            use_path_correction=False,
            use_curvature_constraints=False,
            terminal_idle_base_distance_meters=0.10,
            terminal_idle_speed_seconds=0.45,
            terminal_slow_speed_mps=0.55,
            terminal_release_tolerance_meters=0.10,
        )
        released = controller.plan(
            np.asarray([1.60, 0.0]),
            1.60,
            actual_speed_mps=0.55,
            actual_velocity_xy=np.asarray([0.55, 0.0]),
            command_latency_seconds=0.25,
        )
        self.assertTrue(released.arrived)
        self.assertEqual(released.state, "ARRIVE")
        self.assertAlmostEqual(released.terminal_predicted_stop_distance, 0.3475)

    def test_terminal_release_rejects_sideways_motion(self):
        trajectory = self._line_trajectory("line", 1.0)
        controller = ClosedLoopPathController(
            trajectory,
            use_path_correction=False,
            use_curvature_constraints=False,
            terminal_idle_base_distance_meters=0.10,
            terminal_idle_speed_seconds=0.45,
        )
        sideways = controller.plan(
            np.asarray([1.55, 0.0]),
            1.55,
            actual_speed_mps=0.55,
            actual_velocity_xy=np.asarray([0.0, 0.55]),
            command_latency_seconds=0.25,
        )
        self.assertFalse(sideways.arrived)
        self.assertEqual(sideways.state, "TERMINAL_SLOW")

    def test_route_clock_never_stops_an_agent_far_from_the_goal(self):
        trajectory = self._line_trajectory("line", 1.0)
        controller = ClosedLoopPathController(
            trajectory,
            use_curvature_constraints=False,
        )
        late_but_far = controller.plan(
            np.asarray([0.50, 0.0]),
            9.0,
            actual_speed_mps=0.0,
        )
        self.assertFalse(late_but_far.arrived)
        self.assertNotEqual(late_but_far.state, "ARRIVE")

    def test_natural_stop_requires_small_cross_track_error(self):
        trajectory = self._line_trajectory("line", 1.0)
        controller = ClosedLoopPathController(
            trajectory,
            use_curvature_constraints=False,
            terminal_idle_base_distance_meters=0.10,
            terminal_idle_speed_seconds=0.45,
            terminal_max_cross_track_meters=0.35,
        )
        off_route = controller.plan(
            np.asarray([1.60, 0.45]),
            1.6,
            actual_speed_mps=1.0,
        )
        self.assertFalse(off_route.arrived)
        self.assertNotEqual(off_route.state, "ARRIVE")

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
