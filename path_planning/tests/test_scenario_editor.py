import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2] / "code" / "path_plan"
if not PROJECT_DIR.is_dir():
    PROJECT_DIR = Path(__file__).resolve().parents[1] / "path_plan_work"
if not PROJECT_DIR.is_dir():
    PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from scenario_editor import (
    AgentInput,
    LOCOMOTION_STYLES,
    build_scenario_document,
    make_agents,
    normalize_scenario_path,
)


class ScenarioEditorTests(unittest.TestCase):
    def test_make_agents_uses_unique_ids(self) -> None:
        agents = make_agents(4)
        self.assertEqual([agent.id for agent in agents], ["person_1", "person_2", "person_3", "person_4"])

    def test_document_uses_relative_model_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model = root / "models" / "scene.usdc"
            model.parent.mkdir()
            model.write_bytes(b"test")
            scenario = root / "cases" / "scenario.json"
            agents = [AgentInput("A", 0.2, 1.3, (1.0, 2.0), (3.0, 4.0))]
            document = build_scenario_document(model, scenario, agents, {"resolution": 0.25})
            self.assertEqual(document["agent_count"], 1)
            self.assertEqual(document["usd_file"], str(Path("..") / "models" / "scene.usdc"))
            self.assertEqual(document["agents"][0]["speed"], 1.3)
            self.assertNotIn("max_speed", document["agents"][0])
            json.dumps(document)

    def test_document_preserves_official_locomotion_style(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model = root / "scene.usdc"
            model.write_bytes(b"test")
            agents = [
                AgentInput(
                    "crawler",
                    0.2,
                    1.0,
                    (0.0, 0.0),
                    (1.0, 1.0),
                    locomotion_style="elbow_crawling",
                )
            ]
            document = build_scenario_document(model, root / "scenario.json", agents, {})
            self.assertIn("elbow_crawling", LOCOMOTION_STYLES)
            self.assertEqual(document["agents"][0]["locomotion_style"], "elbow_crawling")

    def test_document_rejects_missing_points(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model = Path(temp_dir) / "scene.usdc"
            model.write_bytes(b"test")
            with self.assertRaisesRegex(RuntimeError, "起点和终点"):
                build_scenario_document(model, Path(temp_dir) / "scenario.json", make_agents(1), {})

    def test_scenario_path_accepts_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir) / "case_1"
            directory.mkdir()
            self.assertEqual(normalize_scenario_path(directory), directory / "scenario.json")

    def test_scenario_path_accepts_directory_like_value(self) -> None:
        path = Path("case_1")
        self.assertEqual(normalize_scenario_path(path), path / "scenario.json")

    def test_scenario_path_keeps_json_file(self) -> None:
        path = Path("case_1") / "my_scene.json"
        self.assertEqual(normalize_scenario_path(path), path)


if __name__ == "__main__":
    unittest.main()
