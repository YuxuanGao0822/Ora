"""Repeat every committed closed-loop command tape without policy inference."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.lifelong_memory.evaluation.evaluate_fresh_ora import read_commits
from research.lifelong_memory.fixed_action_replay import replay


@unittest.skipUnless(os.getenv("M1_ROOT"), "Set M1_ROOT after completing the closed-loop matrix")
class RolloutReproductionTest(unittest.TestCase):
    def test_exact_physical_reproduction(self):
        root = Path(os.environ["M1_ROOT"]) / "fresh"
        episodes, _ = read_commits(root)
        self.assertEqual(len(episodes), 24)
        for (seed, condition, budget), entry in sorted(episodes.items()):
            source = root / entry["attempt"] / "oracle"
            with self.subTest(seed=seed, condition=condition, budget=budget), tempfile.TemporaryDirectory() as temp:
                out = Path(temp)
                with np.load(source / "execution.npz") as original:
                    result = replay(seed, original["hold"], entry["friction"], out)
                    with np.load(out / "trajectory.npz") as actual:
                        np.testing.assert_array_equal(actual["qpos"], original["qpos"])
                        np.testing.assert_array_equal(actual["qvel"][1:], original["qvel"])
                self.assertEqual(result["success"], entry["success"])
                self.assertEqual(result["in_bin"], entry["in_bin"])
                for name in ("physical.json", "contacts.json"):
                    self.assertEqual(json.loads((out / name).read_bytes()), json.loads((source / name).read_bytes()))
                print("reproduced", seed, condition, budget, result["ticks"], entry["in_bin"])
