"""Integration tests against complete, independently re-created command replays."""
import json
import os
from pathlib import Path
import unittest

import numpy as np


@unittest.skipUnless(os.getenv("M1_ROOT"), "Set M1_ROOT to the directory containing calibration/")
class FixedReplayTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ["M1_ROOT"]) / "calibration"

    def result(self, name):
        return json.loads((self.root / name / "result.json").read_bytes())

    def test_native_reproduces_source_and_rebuilding_is_neutral(self):
        native = self.result("native")
        self.assertTrue(native["success"])
        self.assertTrue(all(b["stable_lift"] and b["final_placement"] for b in native["bottles"]))
        self.assertGreater(native["original_samples"], 0)
        self.assertEqual(native["max_abs_qpos_vs_original"], 0)
        self.assertTrue(json.loads((self.root / "sham/contacts.json").read_bytes())["split"])
        for orig, repeat in (("native", "sham"), ("native", "native-r"), ("0.15", "0.15-r"), ("0.05", "0.05-r")):
            with self.subTest(repeat=repeat), np.load(self.root / orig / "trajectory.npz") as a, \
                    np.load(self.root / repeat / "trajectory.npz") as b:
                for key in ("command", "qpos", "qvel"):
                    np.testing.assert_array_equal(a[key], b[key])
                self.assertEqual(self.result(orig), self.result(repeat))

    def test_same_commands_and_first_divergence_at_target_contact(self):
        with np.load(self.root / "native/trajectory.npz") as orig:
            for condition in ("0.15", "0.05"):
                contacts = json.loads((self.root / condition / "contacts.json").read_bytes())
                first = min(p["first_tick"] for p in contacts["pairs"] if p["targeted"])
                with np.load(self.root / condition / "trajectory.npz") as trial:
                    np.testing.assert_array_equal(orig["command"], trial["command"])
                    for key in ("qpos", "qvel"):
                        diff = np.flatnonzero(np.any(orig[key] != trial[key], axis=1))
                        self.assertEqual(diff[0], first)
                self.assertLess(self.result(condition)["in_bin"], self.result("native")["in_bin"])
        self.assertGreater(self.result("0.15")["in_bin"], 0)
