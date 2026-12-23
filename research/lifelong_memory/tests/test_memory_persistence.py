"""Check process recovery with opaque sentinels, independent of model or simulation."""

import json
import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path

from research.lifelong_memory.environments.episode_stream import make_manifest
from research.lifelong_memory.stream_state import StreamState


def _state(root, method="B0", stream="dev"):
    return StreamState(root, method, stream, make_manifest(stream, [100, 101], {"default": None}, [128]))


def _interrupt(root):
    state = _state(root)
    attempt = state.begin(state.next_index)
    (attempt / "readback.json").write_text(json.dumps(state.external))
    os._exit(17)  # Simulate worker loss without closing the lease or posting a result.


class PersistenceTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.state = _state(self.root)
        self.addCleanup(self.state.close)

    def test_restart_resumes_only_after_committed_failure(self):
        attempt = self.state.begin(0)
        outcome = {"success": False, "reason": "budget", "seed": 100, "friction": None}
        marker = {"sentinel": "alpha"}
        self.state.commit(0, attempt, outcome, marker)
        worker = multiprocessing.get_context("spawn").Process(target=_interrupt, args=(self.root,))
        worker.start()
        worker.join()
        self.assertEqual(worker.exitcode, 17)
        interrupted, = self.state.path.glob("000001/attempt-*/readback.json")
        self.assertEqual(json.loads(interrupted.read_bytes()), marker)
        restarted = _state(self.root)
        self.assertEqual(restarted.next_index, 1)
        self.assertEqual(restarted.commits[0]["summary"], outcome)
        retry = restarted.begin(1)
        self.assertNotEqual(retry, interrupted.parent)
        restarted.commit(1, retry, {"success": True}, {"sentinel": "beta"})
        self.assertTrue(interrupted.exists())
        self.assertEqual(self.state.next_index, 2)
        self.assertEqual(self.state.external, {"sentinel": "beta"})

    def test_commit_is_atomic_and_idempotent(self):
        attempt = self.state.begin(0)
        with self.assertRaises(ValueError):
            self.state.commit(0, attempt, {"success": True}, {"invalid": float("nan")})
        self.assertEqual(self.state.next_index, 0)
        self.assertEqual(self.state.external, {})
        snapshot = {"sentinel": ["a"]}
        self.state.commit(0, attempt, {"success": False}, snapshot)
        _state(self.root).commit(0, attempt, {"success": False}, snapshot)
        with self.assertRaises(ValueError):
            self.state.commit(0, attempt, {"success": True}, snapshot)
        snapshot["sentinel"].append("b")
        self.assertEqual(self.state.external, {"sentinel": ["a"]})
        self.assertEqual(self.state.next_index, 1)

    def test_separate_streams_methods_and_one_writer(self):
        with self.assertRaises(ValueError):
            self.state.begin(1)
        attempt = self.state.begin(0)
        with self.assertRaises(BlockingIOError):
            _state(self.root).begin(0)
        self.state.commit(0, attempt, {}, {"sentinel": 9})
        for other in (_state(self.root, stream="second"), _state(self.root, method="other")):
            self.assertEqual((other.next_index, other.external), (0, {}))
            with self.assertRaises(ValueError):
                other.commit(0, attempt, {}, {"sentinel": 9})
        with self.assertRaises(ValueError):
            self.state.begin(0)


if __name__ == "__main__":
    unittest.main()
