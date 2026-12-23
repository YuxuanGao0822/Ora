"""Compare committed M1 reset trials against B run in a fresh policy process."""

import json
import os
import unittest
from pathlib import Path

import numpy as np


def _first_command(attempt):
    with (attempt / "commands.jsonl").open() as commands:
        return json.loads(next(commands))


@unittest.skipUnless(os.environ.get("M1_ROOT"), "Set M1_ROOT to the M1 run containing reset trials")
class EpisodeResetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ["M1_ROOT"]) / "reset" / "FreshOra"
        cls.episodes = {}
        for name, count in (("independent", 1), ("after-a", 2), ("after-prime", 2),
                            ("restarted", 1), ("isolated", 1)):
            paths = sorted((root / name).glob("*/commit.json"))
            if len(paths) != count:
                raise AssertionError(f"{name}: expected {count} committed episodes, found {len(paths)}")
            cls.episodes[name] = [p.parent / json.loads(p.read_bytes())["attempt"] for p in paths]
        cls.b = {name: attempts[-1] for name, attempts in cls.episodes.items()}

    def test_processes_and_session_boundaries(self):
        fresh = dict(fresh=True, turn=0, resident_tokens=0, next_position=0,
                     kv_layers=8, kv_lengths=[0] * 8, gdn_layers=24,
                     conv_initialized=0, recurrent_initialized=0, previous_state=0,
                     repeat_slot=4, previous_action=False, next_temperature=None, last_base_temperature=None)
        pids = {}
        for name, attempts in self.episodes.items():
            for attempt in attempts:
                session = json.loads((attempt / "session.json").read_bytes())
                with self.subTest(attempt=attempt):
                    self.assertEqual(session["pid"], pids.setdefault(name, session["pid"]))
                    self.assertEqual({k: session["start"][k] for k in fresh}, fresh)
                    self.assertTrue(session["close"]["released"])
                    self.assertGreater(session["close"]["final"]["turn"], 0)
        self.assertEqual(pids["after-a"], pids["after-prime"])
        self.assertEqual(pids["restarted"], pids["isolated"])
        self.assertEqual(len(set(pids.values())), 3, pids)

    def test_same_initial_physics_and_observation(self):
        for filename, keys in (("oracle/initial.npz", ("qpos", "qvel")),
                               ("first.npz", ("rgb", "state", "jpeg0", "jpeg1", "jpeg2"))):
            with np.load(self.b["independent"] / filename) as reference:
                for name, attempt in self.b.items():
                    with np.load(attempt / filename) as actual:
                        for key in keys:
                            with self.subTest(stream=name, field=key):
                                np.testing.assert_array_equal(actual[key], reference[key], strict=True)

    def test_same_first_free_route_and_motor_chunk(self):
        reference = _first_command(self.b["independent"])
        for name, attempt in self.b.items():
            first = _first_command(attempt)
            with self.subTest(stream=name):
                self.assertTrue(first["forced_opening"])
                self.assertEqual(first["kind"], "action")
                self.assertIn(first["route"], ("action", "text"))
                self.assertEqual(first["route_turn"], 1)
                self.assertEqual(len(first["token_ids"]), 5)
                for key in ("route", "route_id", "route_turn", "token_ids"):
                    self.assertEqual(first[key], reference[key], key)
                actions = np.asarray(first["actions"])
                self.assertEqual(actions.shape, (5, 20))
                self.assertTrue(np.isfinite(actions).all())
                np.testing.assert_array_equal(actions, reference["actions"])


if __name__ == "__main__":
    unittest.main()
