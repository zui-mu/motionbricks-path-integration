from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from navigation_safety import NavigationIntent, StaticSafetyMap
from realtime_tick_supervisor import MultiAgentTickSupervisor, TickSafetyDecision
from run_motionbricks_realtime_tick import (
    _apply_tick_decision,
    _commit_control_for_generation,
    _prepare_terminal_idle_control,
)


def intent(agent_id: str, position, direction, *, speed=1.0, radius=0.25, is_stationary_obstacle=False):
    direction = np.asarray(direction, dtype=np.float32)
    return NavigationIntent(
        agent_id=agent_id,
        position_xy=np.asarray(position, dtype=np.float32),
        velocity_xy=direction * float(speed),
        movement_direction=direction,
        facing_direction=direction,
        target_position=np.asarray(position, dtype=np.float32) + direction * 2.0,
        target_speed=float(speed),
        body_radius=float(radius),
        is_stationary_obstacle=bool(is_stationary_obstacle),
    )


class RealtimeTickSupervisorTests(unittest.TestCase):
    def test_control_changes_commit_only_at_chunk_boundary_or_terminal_entry(self):
        runtime = SimpleNamespace(
            current_frame_idx=0,
            last_committed_control=None,
            last_committed_speed=0.0,
            previous_state=None,
        )
        first = {"target_vel": torch.tensor([0.4])}
        committed, boundary = _commit_control_for_generation(
            runtime,
            first,
            {"control_state": "WALK"},
        )
        self.assertTrue(boundary)
        self.assertAlmostEqual(float(committed["target_vel"].item()), 0.4)

        changed = {"target_vel": torch.tensor([0.1])}
        held, boundary = _commit_control_for_generation(
            runtime,
            changed,
            {"control_state": "KEYPOINT"},
        )
        self.assertFalse(boundary)
        self.assertAlmostEqual(float(held["target_vel"].item()), 0.4)

        idle = {"target_vel": torch.tensor([0.0])}
        committed, boundary = _commit_control_for_generation(
            runtime,
            idle,
            {"control_state": "ARRIVE"},
        )
        self.assertTrue(boundary)
        self.assertEqual(float(committed["target_vel"].item()), 0.0)

    def test_custom_controller_interval_holds_direction_until_that_boundary(self):
        runtime = SimpleNamespace(
            current_frame_idx=15,
            last_committed_control={"mode": torch.tensor([0])},
            last_committed_speed=0.0,
            previous_state="WALK",
        )
        held, boundary = _commit_control_for_generation(
            runtime,
            {"mode": torch.tensor([2])},
            {"control_state": "WALK"},
            generation_interval_frames=16,
        )
        self.assertFalse(boundary)
        self.assertEqual(int(held["mode"].item()), 0)

        runtime.current_frame_idx = 16
        committed, boundary = _commit_control_for_generation(
            runtime,
            {"mode": torch.tensor([2])},
            {"control_state": "WALK"},
            generation_interval_frames=16,
        )
        self.assertTrue(boundary)
        self.assertEqual(int(committed["mode"].item()), 2)

    def test_terminal_idle_removes_future_locomotion_target(self):
        control = {
            "movement_direction": torch.ones((1, 3)),
            "facing_direction": torch.tensor([[0.0, 1.0, 0.0]]),
            "target_vel": torch.tensor([0.5]),
            "specific_target_positions": torch.ones((1, 4, 3)),
            "specific_target_headings": torch.ones((1, 4)),
            "has_specific_target": torch.ones((1, 4), dtype=torch.bool),
        }
        idle = _prepare_terminal_idle_control(control, "ARRIVE")
        self.assertNotIn("specific_target_positions", idle)
        self.assertNotIn("specific_target_headings", idle)
        self.assertNotIn("has_specific_target", idle)
        self.assertNotIn("target_vel", idle)
        self.assertTrue(torch.equal(idle["movement_direction"], control["movement_direction"]))
        self.assertIn("specific_target_positions", control)

    def test_wasd_style_yield_changes_only_the_motion_token(self):
        clips = ["walk", "idle", "slow_walk"]
        base = {
            "movement_direction": torch.tensor([[1.0, 0.0, 0.0]]),
            "facing_direction": torch.tensor([[1.0, 0.0, 0.0]]),
            "mode": torch.tensor([0]),
            "target_vel": torch.tensor([0.8]),
            "specific_target_positions": torch.ones((1, 4, 3)),
        }
        debug = {
            "actual_position": np.asarray([0.0, 0.0]),
            "target_position": np.asarray([1.0, 0.0]),
            "effective_desired_speed": 1.0,
            "control_state": "WALK",
            "agent_clip_names": clips,
        }
        slow = {key: value.clone() for key, value in base.items()}
        _apply_tick_decision(
            slow,
            debug.copy(),
            TickSafetyDecision(0.72, 0.72, "yield", "leader", 0.5, 0.6, "SLOW"),
        )
        self.assertEqual(int(slow["mode"].item()), clips.index("slow_walk"))
        self.assertTrue(torch.equal(slow["movement_direction"], base["movement_direction"]))
        self.assertTrue(torch.equal(slow["facing_direction"], base["facing_direction"]))
        self.assertNotIn("target_vel", slow)
        self.assertNotIn("specific_target_positions", slow)

        wait = {key: value.clone() for key, value in base.items()}
        _apply_tick_decision(
            wait,
            debug.copy(),
            TickSafetyDecision(0.0, 0.0, "yield", "leader", 0.3, 0.6, "WAIT"),
        )
        self.assertEqual(int(wait["mode"].item()), clips.index("idle"))
        self.assertTrue(torch.equal(wait["movement_direction"], base["movement_direction"]))
        self.assertNotIn("target_vel", wait)

    def test_terminal_slow_uses_slow_walk_without_extra_targets(self):
        clips = ["walk", "idle", "slow_walk"]
        control = {
            "movement_direction": torch.tensor([[1.0, 0.0, 0.0]]),
            "facing_direction": torch.tensor([[1.0, 0.0, 0.0]]),
            "mode": torch.tensor([0]),
            "target_vel": torch.tensor([0.55]),
        }
        debug = {
            "effective_desired_speed": 0.55,
            "control_state": "TERMINAL_SLOW",
            "agent_clip_names": clips,
        }
        _apply_tick_decision(
            control,
            debug,
            TickSafetyDecision(1.0, 1.0, "nominal", None, None, None, "WALK"),
        )
        self.assertEqual(int(control["mode"].item()), clips.index("slow_walk"))
        self.assertNotIn("target_vel", control)

    def test_special_locomotion_style_keeps_its_mode_during_slowdown(self):
        clips = ["walk", "idle", "slow_walk", "elbow_crawling"]
        control = {
            "movement_direction": torch.tensor([[1.0, 0.0, 0.0]]),
            "facing_direction": torch.tensor([[1.0, 0.0, 0.0]]),
            "mode": torch.tensor([0]),
            "target_vel": torch.tensor([0.55]),
        }
        debug = {
            "effective_desired_speed": 0.55,
            "control_state": "TERMINAL_SLOW",
            "agent_clip_names": clips,
            "locomotion_style": "elbow_crawling",
        }
        _apply_tick_decision(
            control,
            debug,
            TickSafetyDecision(1.0, 1.0, "nominal", None, None, None, "WALK"),
        )
        self.assertEqual(int(control["mode"].item()), clips.index("elbow_crawling"))
        self.assertNotIn("target_vel", control)

    def test_leader_keeps_nominal_speed_and_follower_yields(self):
        supervisor = MultiAgentTickSupervisor(prediction_horizon_seconds=2.0)
        decisions = supervisor.step(
            {
                "leader": intent("leader", (-1.0, 0.0), (1.0, 0.0)),
                "follower": intent("follower", (0.0, -1.0), (0.0, 1.0)),
            },
            priority_order=["leader", "follower"],
        )
        self.assertAlmostEqual(decisions["leader"].speed_scale, 1.0)
        self.assertLess(decisions["follower"].speed_scale, 1.0)
        self.assertEqual(decisions["follower"].yielding_to, "leader")

    def test_non_conflicting_agents_remain_nominal(self):
        supervisor = MultiAgentTickSupervisor()
        decisions = supervisor.step(
            {
                "a": intent("a", (0.0, 0.0), (1.0, 0.0)),
                "b": intent("b", (0.0, 4.0), (1.0, 0.0)),
            },
            priority_order=["a", "b"],
        )
        self.assertTrue(all(abs(item.speed_scale - 1.0) < 1e-6 for item in decisions.values()))

    def test_agent_closer_to_conflict_zone_gets_right_of_way(self):
        supervisor = MultiAgentTickSupervisor(
            prediction_horizon_seconds=3.0,
            deceleration_per_second=30.0,
        )
        decisions = supervisor.step(
            {
                "far": intent("far", (0.0, -2.0), (0.0, 1.0), speed=2.0),
                "near": intent("near", (-0.5, 0.0), (1.0, 0.0), speed=0.5),
            },
            priority_order=["far", "near"],
        )
        self.assertAlmostEqual(decisions["near"].speed_scale, 1.0)
        self.assertLess(decisions["far"].speed_scale, 1.0)
        self.assertEqual(decisions["far"].yielding_to, "near")

    def test_conflict_zone_reservation_does_not_swap_while_agents_are_close(self):
        supervisor = MultiAgentTickSupervisor(
            prediction_horizon_seconds=3.0,
            deceleration_per_second=30.0,
        )
        first = {
            "far": intent("far", (0.0, -2.0), (0.0, 1.0), speed=2.0),
            "near": intent("near", (-0.5, 0.0), (1.0, 0.0), speed=0.5),
        }
        supervisor.step(first, priority_order=["far", "near"])
        later = {
            "far": intent("far", (0.0, -0.8), (0.0, 1.0)),
            "near": intent("near", (-0.2, 0.0), (1.0, 0.0)),
        }
        decisions = supervisor.step(later, priority_order=["far", "near"])
        self.assertEqual(decisions["far"].yielding_to, "near")

    def test_stationary_intent_is_not_reported_as_yielding(self):
        supervisor = MultiAgentTickSupervisor()
        stationary = intent("idle", (0.0, 0.0), (1.0, 0.0), speed=0.0)
        decision = supervisor.step({"idle": stationary})["idle"]
        self.assertEqual(decision.reason, "stationary")
        self.assertIsNone(decision.yielding_to)
        self.assertEqual(decision.motion_state, "WAIT")

    def test_sub_gait_dynamic_slowdown_becomes_wait(self):
        supervisor = MultiAgentTickSupervisor(
            minimum_moving_speed=0.32,
            deceleration_per_second=30.0,
        )
        decision = supervisor.step(
            {
                "leader": intent("leader", (-1.0, 0.0), (1.0, 0.0), speed=1.0),
                "slow": intent("slow", (0.0, -1.0), (0.0, 1.0), speed=0.40),
            },
            priority_order=["leader", "slow"],
        )["leader"]
        self.assertEqual(decision.motion_state, "WAIT")
        self.assertEqual(decision.reason, "yield_wait")
        self.assertAlmostEqual(decision.target_speed, 0.0)

    def test_nominal_low_speed_stays_walk(self):
        supervisor = MultiAgentTickSupervisor(minimum_moving_speed=0.32)
        decision = supervisor.step(
            {"slow": intent("slow", (0.0, 0.0), (1.0, 0.0), speed=0.20)}
        )["slow"]
        self.assertEqual(decision.motion_state, "WALK")
        self.assertEqual(decision.reason, "nominal")

    def test_release_is_hysteretic_and_accelerates_gradually(self):
        supervisor = MultiAgentTickSupervisor(
            tick_seconds=0.1,
            release_ticks=2,
            acceleration_per_second=0.5,
            deceleration_per_second=20.0,
        )
        conflict = {
            "a": intent("a", (-1.0, 0.0), (1.0, 0.0)),
            "b": intent("b", (0.0, -1.0), (0.0, 1.0)),
        }
        yielded = supervisor.step(conflict, priority_order=["a", "b"])["b"].speed_scale
        clear = {
            "a": intent("a", (5.0, 0.0), (1.0, 0.0)),
            "b": intent("b", (0.0, -1.0), (0.0, 1.0)),
        }
        first_clear = supervisor.step(clear, priority_order=["a", "b"])["b"].speed_scale
        second_clear = supervisor.step(clear, priority_order=["a", "b"])["b"].speed_scale
        self.assertAlmostEqual(first_clear, yielded)
        self.assertGreater(second_clear, first_clear)
        self.assertLess(second_clear, 1.0)

    def test_light_turn_can_escape_existing_close_stationary_blocker(self):
        walkable = np.ones((40, 40), dtype=np.bool_)
        static_map = StaticSafetyMap(
            walkable=walkable,
            origin_xy=np.asarray([-10.0, -10.0], dtype=np.float64),
            resolution=0.5,
            clearance_meters=np.full(walkable.shape, 5.0, dtype=np.float64),
        )
        supervisor = MultiAgentTickSupervisor(
            static_map=static_map,
            light_turn_enabled=True,
            light_turn_angles_degrees=[45.0, -45.0],
            light_turn_max_lateral_deviation_meters=2.0,
            acceleration_per_second=30.0,
            deceleration_per_second=30.0,
            prediction_horizon_seconds=1.2,
        )
        decisions = supervisor.step(
            {
                "arrived": intent(
                    "arrived",
                    (0.0, 0.0),
                    (1.0, 0.0),
                    speed=0.0,
                    radius=0.34,
                    is_stationary_obstacle=True,
                ),
                "blocked": intent("blocked", (0.0, -0.56), (1.0, 0.0), speed=1.0, radius=0.34),
            },
            priority_order=["arrived", "blocked"],
        )
        blocked = decisions["blocked"]
        self.assertEqual(blocked.motion_state, "WALK")
        self.assertEqual(blocked.reason, "yield_light_turn")
        self.assertLess(blocked.heading_offset_degrees, 0.0)

    def test_parked_agent_triggers_early_light_turn_instead_of_wait(self):
        walkable = np.ones((60, 60), dtype=np.bool_)
        static_map = StaticSafetyMap(
            walkable=walkable,
            origin_xy=np.asarray([-15.0, -15.0], dtype=np.float64),
            resolution=0.5,
            clearance_meters=np.full(walkable.shape, 6.0, dtype=np.float64),
        )
        supervisor = MultiAgentTickSupervisor(
            static_map=static_map,
            light_turn_enabled=True,
            light_turn_angles_degrees=[45.0, -45.0],
            light_turn_max_lateral_deviation_meters=3.0,
            stationary_obstacle_horizon_seconds=3.0,
            acceleration_per_second=30.0,
            deceleration_per_second=30.0,
        )
        decisions = supervisor.step(
            {
                "parked": intent(
                    "parked",
                    (0.0, 0.0),
                    (1.0, 0.0),
                    speed=0.0,
                    radius=0.34,
                    is_stationary_obstacle=True,
                ),
                "walker": intent("walker", (-2.0, 0.0), (1.0, 0.0), speed=1.0, radius=0.34),
            },
            priority_order=["walker", "parked"],
        )
        walker = decisions["walker"]
        self.assertEqual(walker.motion_state, "WALK")
        self.assertEqual(walker.reason, "yield_light_turn")
        self.assertNotEqual(walker.heading_offset_degrees, 0.0)

    def test_light_turn_drops_as_soon_as_straight_path_is_clear(self):
        walkable = np.ones((60, 60), dtype=np.bool_)
        static_map = StaticSafetyMap(
            walkable=walkable,
            origin_xy=np.asarray([-15.0, -15.0], dtype=np.float64),
            resolution=0.5,
            clearance_meters=np.full(walkable.shape, 6.0, dtype=np.float64),
        )
        supervisor = MultiAgentTickSupervisor(
            static_map=static_map,
            light_turn_enabled=True,
            light_turn_angles_degrees=[45.0, -45.0],
            light_turn_max_lateral_deviation_meters=3.0,
            stationary_obstacle_horizon_seconds=3.0,
            acceleration_per_second=30.0,
            deceleration_per_second=30.0,
            light_turn_hold_ticks=8,
        )
        first = supervisor.step(
            {
                "parked": intent(
                    "parked",
                    (0.0, 0.0),
                    (1.0, 0.0),
                    speed=0.0,
                    radius=0.34,
                    is_stationary_obstacle=True,
                ),
                "walker": intent("walker", (-2.0, 0.0), (1.0, 0.0), speed=1.0, radius=0.34),
            },
            priority_order=["walker", "parked"],
        )["walker"]
        self.assertEqual(first.reason, "yield_light_turn")
        self.assertNotEqual(first.heading_offset_degrees, 0.0)

        clear = supervisor.step(
            {
                "parked": intent(
                    "parked",
                    (5.0, 5.0),
                    (1.0, 0.0),
                    speed=0.0,
                    radius=0.34,
                    is_stationary_obstacle=True,
                ),
                "walker": intent("walker", (-1.8, 0.0), (1.0, 0.0), speed=1.0, radius=0.34),
            },
            priority_order=["walker", "parked"],
        )["walker"]
        self.assertEqual(clear.reason, "nominal")
        self.assertEqual(clear.heading_offset_degrees, 0.0)

    def test_moving_agent_still_prefers_yield_over_turn(self):
        walkable = np.ones((60, 60), dtype=np.bool_)
        static_map = StaticSafetyMap(
            walkable=walkable,
            origin_xy=np.asarray([-15.0, -15.0], dtype=np.float64),
            resolution=0.5,
            clearance_meters=np.full(walkable.shape, 6.0, dtype=np.float64),
        )
        supervisor = MultiAgentTickSupervisor(
            static_map=static_map,
            light_turn_enabled=True,
            light_turn_angles_degrees=[45.0, -45.0],
            acceleration_per_second=30.0,
            deceleration_per_second=30.0,
        )
        decisions = supervisor.step(
            {
                "leader": intent("leader", (0.0, 0.0), (1.0, 0.0), speed=1.0),
                "follower": intent("follower", (0.0, -0.55), (1.0, 0.0), speed=1.0),
            },
            priority_order=["leader", "follower"],
        )
        follower = decisions["follower"]
        self.assertIn(follower.motion_state, {"WAIT", "SLOW"})
        self.assertEqual(follower.reason, "yield_wait")
        self.assertEqual(follower.heading_offset_degrees, 0.0)


if __name__ == "__main__":
    unittest.main()
