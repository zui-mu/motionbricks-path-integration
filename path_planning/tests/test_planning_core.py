import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2] / "code" / "path_plan"
if not PROJECT_DIR.is_dir():
    PROJECT_DIR = Path(__file__).resolve().parents[1] / "path_plan_work"
sys.path.insert(0, str(PROJECT_DIR))

from planning_core import erode_for_circle


class PlanningCoreTests(unittest.TestCase):
    def test_erode_treats_outside_map_as_blocked(self) -> None:
        walkable = np.ones((5, 5), dtype=bool)
        valid = erode_for_circle(walkable, radius=1.0, resolution=1.0)
        self.assertFalse(valid[0, 2])
        self.assertFalse(valid[2, 0])
        self.assertTrue(valid[2, 2])

    def test_erode_keeps_base_map_shape(self) -> None:
        walkable = np.ones((7, 9), dtype=bool)
        valid = erode_for_circle(walkable, radius=1.5, resolution=0.5)
        self.assertEqual(valid.shape, walkable.shape)


if __name__ == "__main__":
    unittest.main()
