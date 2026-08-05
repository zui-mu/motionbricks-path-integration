from __future__ import annotations

import unittest

import numpy as np

from navigation_safety import NavigationIntent
from realtime_tick_supervisor import MultiAgentTickSupervisor


def intent(agent_id: str, position, direction, *, speed=1.0, radius=0.25):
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
    )


class RealtimeTickSupervisorTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
