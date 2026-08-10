import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from plan_multi import (
    AgentSpec,
    Settings,
    build_states,
    choose_velocities,
    load_scenario,
    simulate,
    time_to_collision,
    validate_trajectories,
    velocity_candidates,
)


def settings(**overrides: float | int) -> Settings:
    values = {
        "planning_mode": "fixed_speed_rvo",
        "clearance": 0.0,
        "person_clearance": 0.1,
        "motionbricks_safety_padding": 0.0,
        "g1_minimum_radius": 0.25,
        "clearance_preference_weight": 0.45,
        "resolution": 0.25,
        "time_step": 0.1,
        "neighbor_distance": 4.0,
        "time_horizon": 4.0,
        "waypoint_tolerance": 0.1,
        "goal_tolerance": 0.1,
        "max_simulation_time": 30.0,
        "deadlock_timeout": 5.0,
        "snap_distance": 0.0,
        "max_cells": 100_000,
        "angular_samples": 24,
    }
    values.update(overrides)
    return Settings(**values)


class MultiPlannerTests(unittest.TestCase):
    def test_direction_candidates_all_use_the_fixed_speed(self) -> None:
        candidates = velocity_candidates(np.asarray((1.0, 0.0)), np.zeros(2), 1.3, 24)
        self.assertGreaterEqual(len(candidates), 24)
        self.assertTrue(all(abs(float(np.linalg.norm(candidate)) - 1.3) < 1e-9 for candidate in candidates))

    def test_time_to_collision(self) -> None:
        relative_position = np.asarray((4.0, 0.0))
        relative_velocity = np.asarray((-2.0, 0.0))
        self.assertAlmostEqual(time_to_collision(relative_position, relative_velocity, 1.0), 1.5)

    def test_single_agent_reaches_goal(self) -> None:
        walkable = np.ones((30, 30), dtype=bool)
        origin = np.zeros(2)
        config = settings()
        states = build_states([AgentSpec("A", 0.2, (1.0, 1.0), (6.0, 4.0), 1.2)], config, walkable, origin)
        trajectories, reason, _ = simulate(states, origin, config)
        validation = validate_trajectories(states, trajectories, origin, config)
        self.assertEqual(reason, "all_agents_arrived")
        self.assertTrue(states[0].arrived)
        self.assertTrue(validation["collision_free"])
        self.assertTrue(validation["constant_speed_respected"])
        moving_records = trajectories[0][1:]
        self.assertTrue(all(record["action"] != "wait" for record in moving_records))
        self.assertTrue(all(abs(record["speed"] - 1.2) < 1e-7 for record in moving_records))
        self.assertEqual(tuple(trajectories[0][-1]["position"]), states[0].actual_goal)
        self.assertLessEqual(trajectories[0][-1]["motion_duration_seconds"], config.time_step)

    def test_two_agents_exchange_without_collision(self) -> None:
        walkable = np.ones((40, 40), dtype=bool)
        origin = np.zeros(2)
        config = settings(max_simulation_time=40.0)
        specs = [
            AgentSpec("A", 0.25, (1.0, 5.0), (8.0, 5.0), 1.0),
            AgentSpec("B", 0.25, (8.0, 5.0), (1.0, 5.0), 1.0),
        ]
        states = build_states(specs, config, walkable, origin)
        trajectories, reason, _ = simulate(states, origin, config)
        validation = validate_trajectories(states, trajectories, origin, config)
        self.assertEqual(reason, "all_agents_arrived")
        self.assertTrue(validation["collision_free"])
        self.assertTrue(validation["constant_speed_respected"])
        self.assertFalse(any(record["action"] == "wait" for trajectory in trajectories for record in trajectory))
        self.assertTrue(any(state.avoidance_steps > 0 for state in states))

    def test_right_of_way_does_not_rotate_every_frame(self) -> None:
        walkable = np.ones((40, 40), dtype=bool)
        origin = np.zeros(2)
        config = settings()
        specs = [
            AgentSpec("A", 0.25, (1.0, 5.0), (8.0, 5.0), 1.0),
            AgentSpec("B", 0.25, (8.0, 5.0), (1.0, 5.0), 1.0),
        ]
        states = build_states(specs, config, walkable, origin)
        first, _ = choose_velocities(states, origin, config, 0)
        second, _ = choose_velocities(states, origin, config, 1)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        for first_motion, second_motion in zip(first or [], second or []):
            np.testing.assert_allclose(first_motion.velocity, second_motion.velocity)
            self.assertEqual(first_motion.duration, second_motion.duration)

    def test_four_way_crossing_with_mixed_sizes_and_speeds(self) -> None:
        walkable = np.ones((48, 48), dtype=bool)
        origin = np.zeros(2)
        config = settings(max_simulation_time=50.0, neighbor_distance=5.0)
        specs = [
            AgentSpec("west", 0.20, (1.0, 6.0), (10.0, 6.0), 1.2),
            AgentSpec("east", 0.25, (10.0, 6.0), (1.0, 6.0), 0.9),
            AgentSpec("south", 0.18, (6.0, 1.0), (6.0, 10.0), 1.0),
            AgentSpec("north", 0.30, (6.0, 10.0), (6.0, 1.0), 1.1),
        ]
        states = build_states(specs, config, walkable, origin)
        trajectories, reason, _ = simulate(states, origin, config)
        validation = validate_trajectories(states, trajectories, origin, config)
        self.assertEqual(reason, "all_agents_arrived")
        self.assertTrue(validation["collision_free"])
        self.assertTrue(validation["constant_speed_respected"])
        self.assertTrue(all(state.arrived for state in states))

    def test_rejects_overlapping_final_occupancy(self) -> None:
        walkable = np.ones((20, 20), dtype=bool)
        origin = np.zeros(2)
        specs = [
            AgentSpec("A", 0.3, (1.0, 1.0), (3.0, 3.0), 1.0),
            AgentSpec("B", 0.3, (4.0, 4.0), (3.0, 3.0), 1.0),
        ]
        with self.assertRaisesRegex(RuntimeError, "Goal positions"):
            build_states(specs, settings(), walkable, origin)

    def test_disconnected_static_route_reports_agent_id(self) -> None:
        walkable = np.ones((8, 8), dtype=bool)
        walkable[:, 4] = False
        origin = np.zeros(2)
        specs = [AgentSpec("blocked_person", 0.0, (1.0, 1.0), (6.0, 1.0), 1.0)]
        with self.assertRaisesRegex(RuntimeError, "Agent blocked_person cannot connect"):
            build_states(specs, settings(), walkable, origin)

    def test_scenario_requires_matching_agent_count(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "floor.usda").write_text("#usda 1.0", encoding="ascii")
            (root / "scenario.json").write_text(
                '{"usd_file":"floor.usda","agent_count":2,"agents":['
                '{"id":"A","radius":0.2,"start":[0,0],"goal":[1,1],"max_speed":1.0}]}',
                encoding="ascii",
            )
            with self.assertRaisesRegex(RuntimeError, "agent_count"):
                load_scenario(root / "scenario.json")

    def test_scenario_requires_agent_count(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "floor.usda").write_text("#usda 1.0", encoding="ascii")
            (root / "scenario.json").write_text(
                '{"usd_file":"floor.usda","agents":['
                '{"id":"A","radius":0.2,"start":[0,0],"goal":[1,1],"max_speed":1.0}]}',
                encoding="ascii",
            )
            with self.assertRaisesRegex(RuntimeError, "agent_count is required"):
                load_scenario(root / "scenario.json")

    def test_scenario_parses_motionbricks_padding(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "floor.usda").write_text("#usda 1.0", encoding="ascii")
            (root / "scenario.json").write_text(
                '{"usd_file":"floor.usda","agent_count":1,"motionbricks_safety_padding":0.08,"agents":['
                '{"id":"A","radius":0.2,"start":[0,0],"goal":[1,1],"max_speed":1.0}]}',
                encoding="ascii",
            )
            _, _, settings, _, _ = load_scenario(root / "scenario.json")
            self.assertAlmostEqual(settings.motionbricks_safety_padding, 0.08)

    def test_scenario_accepts_official_locomotion_styles(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "floor.usda").write_text("#usda 1.0", encoding="ascii")
            (root / "scenario.json").write_text(
                '{"usd_file":"floor.usda","agent_count":1,"agents":['
                '{"id":"crawler","radius":0.2,"start":[0,0],"goal":[1,1],'
                '"speed":1.0,"locomotion_style":"elbow_crawling"}]}',
                encoding="ascii",
            )
            _, agents, _, _, _ = load_scenario(root / "scenario.json")
            self.assertEqual(agents[0].locomotion_style, "elbow_crawling")


if __name__ == "__main__":
    unittest.main()
