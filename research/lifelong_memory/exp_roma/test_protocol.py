import unittest
from .protocol import manifest, TASKS, result_file, ROOT


class ProtocolTest(unittest.TestCase):
    def test_paired_native_splits(self):
        from ora.playground.suite import load_suite
        for suite, name in TASKS.values():
            self.assertIn(name, load_suite(suite)["tasks"])
        a = list(manifest("A4"))
        self.assertEqual(len({result_file(ROOT, r) for r in a}), 1560)
        self.assertEqual([dict(r, arm="A2") for r in a], list(manifest("A2")))
        pools = {s: {r["seed"] for r in a if r["split"] == s} for s in ("collect", "eval", "held")}
        self.assertEqual(pools, dict(collect=set(range(1000, 1240)), eval=set(range(2000, 2020)),
                                    held=set(range(3000, 3030))))
