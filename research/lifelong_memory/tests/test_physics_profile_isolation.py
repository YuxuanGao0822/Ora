"""Match actual contact pairs, compiled parameters and reset frames across profiles."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from research.lifelong_memory.runner import PROFILES


def check_pairs(test, c, friction):
    fingers = set(c["fingers"])
    bottles = set(sum(c["bottles"], []))
    test.assertEqual((len(fingers), len(bottles)), (52, 64))
    test.assertEqual(c["friction"], friction)
    seen = set()
    for pair in c["pairs"]:
        a, b = pair["geom"]
        if a in bottles:
            a, b = b, a
        targeted = a in fingers and b in bottles
        test.assertEqual(pair["targeted"], targeted)
        expected = pair["native"].copy()
        if targeted and friction is not None:
            expected[:2] = [friction] * 2
        if not targeted and b in bottles:
            seen.update((c["geoms"][a]["name"], c["geoms"][a]["body"]))
        test.assertEqual(pair["effective"], expected, pair)
    test.assertEqual(c["changed_contacts"], 0 if friction is None else c["target_contacts"])
    return seen


@unittest.skipUnless(os.getenv("M1_ROOT"), "Set M1_ROOT to the directory containing profiles/ and calibration/")
class ProfileTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ["M1_ROOT"])

    def test_rebuild_a_b_c_a(self):
        root = self.root / "profiles"
        original = json.loads((root / "0-P0/oracle/contacts.json").read_bytes())
        for i, name in enumerate(("P0", "P1", "P2", "P0")):
            directory = root / f"{i}-{name}"
            c = json.loads((directory / "oracle/contacts.json").read_bytes())
            self.assertEqual(c["friction"], PROFILES[name])
            for k in ("geoms", "body_mass", "body_inertia", "body_ipos", "dt", "integrator", "cone"):
                self.assertEqual(original[k], c[k], k)
            for file in ("first.npz", "oracle/initial.npz"):
                with np.load(root / "0-P0" / file) as a, np.load(directory / file) as b:
                    for k in a.files:
                        np.testing.assert_array_equal(a[k], b[k], strict=True)

    def test_target_and_environment_pairs(self):
        root = self.root / "calibration"
        for name, key in (("native", "P0"), ("sham", "P0"), ("0.15", "P1"), ("0.05", "P2")):
            with self.subTest(profile=name):
                c = json.loads((root / name / "contacts.json").read_bytes())
                seen = check_pairs(self, c, PROFILES[key])
                self.assertGreater(c["target_contacts"], 0)
                self.assertTrue({"table_plane", "bin_container"} <= seen, seen)
