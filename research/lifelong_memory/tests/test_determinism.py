"""Scheduling determinism only. Physical reset parity needs the simulator."""

import json
import tempfile
import unittest
from pathlib import Path

from research.lifelong_memory.environments.episode_stream import make_manifest
from research.lifelong_memory.stream_state import StreamState


class ManifestTest(unittest.TestCase):
    def test_paired_conditions_preserve_input_order(self):
        seeds, budgets = [105, 100], [192, 128]
        conditions = {"P1": 1.5, "P0": None}
        rows = make_manifest("dev", seeds, conditions, budgets)
        self.assertEqual(rows, make_manifest("dev", seeds, conditions, budgets))
        self.assertEqual([row["index"] for row in rows], list(range(8)))
        self.assertEqual(
            [(r["seed"], r["budget"], r["condition"], r["friction"]) for r in rows],
            [(s, b, c, f) for s in (105, 100) for b in (192, 128) for c, f in conditions.items()],
        )
        for row in rows:
            self.assertEqual((row["suite"], row["task"]), ("abc_crank", "put_plastic_bottles_in_bin"))
            self.assertEqual((row["bottle_count"], row["bottle_variant"]), (4, "bottle_0"))
            self.assertFalse(row["randomize_scales"])
            self.assertEqual(row["policy_seed"], 0)

    def test_manifest_shared_across_methods_and_immutable_on_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = make_manifest("dev", [101], {"P0": None, "P1": 1.5}, [128])
            first = StreamState(root, "B0", "dev", rows)
            second = StreamState(root, "other", "dev", rows)
            self.assertEqual(first.manifest_path, second.manifest_path)
            original = first.manifest_path.read_bytes()
            self.assertEqual([json.loads(line) for line in original.splitlines()], rows)
            rows[0]["budget"] = 192
            with self.assertRaises(ValueError):
                StreamState(root, "B0", "dev", rows)
            self.assertEqual(first.manifest_path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
