"""Offline drawer pilot contracts and an actual unrendered MuJoCo reset."""
import copy
import unittest

from . import multi_drawer_pilot as pilot


def observation(level, label):
    return dict(location=f"single cabinet {level} drawer", q=.08,
                inside=[label], witnesses={label: dict(camera="top", pixel=[200, 100])})


class DrawerPilotTests(unittest.TestCase):
    def test_threshold_hysteresis_and_reopening(self):
        latched = set()
        events = [pilot.crossings({"a": q}, latched)
                  for q in (.059, .060, .055, .070, .040, .060)]
        self.assertEqual(events, [[], ["a"], [], [], [], ["a"]])
        with self.assertRaises(RuntimeError):
            pilot.crossings({"a": float("nan")}, latched)

    def test_only_witnessed_labels_enter_policy_note(self):
        row = observation("top", "tongs")
        row["inside"].append("occluded spoon")
        row["target_sequence"] = [{"drawer": "bottom", "label": "secret"}]
        opened = observation("middle", "occluded brush")
        opened["witnesses"].clear()
        discovered = pilot.facts([row, opened, row])
        self.assertEqual(discovered, {"single cabinet top drawer": ["tongs"],
                                      "single cabinet middle drawer": []})
        text = pilot.note(discovered)
        self.assertEqual(text.count("tongs"), 1)
        for hidden in ("secret", "occluded", "bottom", "empty", "target"):
            self.assertNotIn(hidden, text)
        self.assertEqual(pilot.note({}), "")
        with self.assertRaises(ValueError):
            pilot.facts([dict(row, q=.059)])
        with self.assertRaises(RuntimeError):
            pilot.facts([dict(row, inside=[])])

    def test_cabinet_side_tracks_position_instead_of_id(self):
        meta = dict(active_stack_ids=[1, 3], active_drawers=["stack_1_top", "stack_3_bottom"],
                    stack_poses={1: {"pos": [.73, -.47, .72]}, 3: {"pos": [.73, .25, .72]}})
        self.assertEqual(pilot.locations(meta), {"stack_1_top": "right cabinet top drawer",
                                               "stack_3_bottom": "left cabinet bottom drawer"})

    def test_mismatch_distinct_source_and_equal_number_of_drawers(self):
        own = [observation("top", "tongs"), observation("bottom", "brush")]
        other = [observation("top", "apple"), observation("bottom", "lemon"),
                 observation("middle", "rolling pin")]
        facts = pilot.facts(own)
        invalid = [dict(seed=11, cabinets=1, observations=other),
                   dict(seed=1, cabinets=2, observations=other),
                   dict(seed=3001, cabinets=1, observations=other),
                   dict(seed=14, cabinets=1, observations=own)]
        with self.assertRaises(ValueError):
            pilot.mismatched(invalid, 11, facts, 1)
        result = pilot.mismatched(invalid[:3] + [dict(seed=14, cabinets=1, observations=other)],
                                  11, facts, 1)
        self.assertEqual(result["source_seed"], 14)
        self.assertEqual(len(result["locations"]), 2)
        self.assertEqual(result["text"], pilot.note(pilot.facts(other[:2])))
        self.assertEqual(len(result["text"].split()), len(pilot.note(facts).split()))

    def test_reset_rejects_each_independent_mismatch(self):
        first = dict(initial_image_sha256=["a", "b", "c"], initial_state=[0., 1.],
                     hidden=dict(target_sequence=["cup", "pen"], drawer_objects={"top": ["pen"]}))
        pilot.verify_reset(first, copy.deepcopy(first))
        for key, value in (("initial_image_sha256", ["a", "b", "x"]), ("initial_state", [0., 1.01]),
                           ("hidden", dict(first["hidden"], target_sequence=["pen", "cup"])),
                           ("hidden", dict(first["hidden"], drawer_objects={"bottom": ["pen"]}))):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, key):
                pilot.verify_reset(first, {**first, key: value})

    def test_target_windows_preopen_censor_and_unreached(self):
        targets = [dict(label="object " + d, drawer=d) for d in "abcd"]
        trace = [dict(chunk=i, targets_delivered=n, opened=list(new),
                      q={d: .07 if d in active else 0. for d in "abcd"})
                 for i, (n, new, active) in enumerate([
                     (0, "b", "b"), (0, "a", "ab"), (1, "", "ab"),
                     (2, "", ""), (2, "ad", "ad")], 1)]
        a, b, c, d = pilot.target_metrics(targets, trace)
        self.assertEqual([x["wrong_drawer_opens_before_correct"] for x in (a, b, c, d)],
                         [1, 0, 2, None])
        self.assertEqual([x["first_correct_open_chunk"] for x in (a, b, c, d)], [2, 3, None, None])
        self.assertEqual([x["delivery_chunk"] for x in (a, b, c, d)], [3, 4, None, None])
        self.assertTrue(b["already_open"])
        self.assertTrue(c["censored"])
        self.assertFalse(d["censored"])
        self.assertIsNone(d["activated_after_chunk"])

    def test_latched_reentry_after_instruction_update(self):
        targets = [dict(label=d, drawer=d) for d in "ab"]
        trace = [dict(chunk=1, targets_delivered=0, q={"a": 0., "b": .08}, opened=["b"]),
                 dict(chunk=2, targets_delivered=1, q={"a": .09, "b": .05}, opened=["a"]),
                 dict(chunk=3, targets_delivered=1, q={"a": .09, "b": .06}, opened=[])]
        self.assertEqual(pilot.target_metrics(targets, trace)[1]["first_correct_open_chunk"], 3)

    def test_cpu_mujoco_physical_open_ray_and_exact_reset(self):
        # The BF16 regression venv and the official simulation venv are separate.
        # Execute the real physics test in the latter even under full discovery.
        from importlib.util import find_spec
        import os
        import subprocess
        import sys
        if find_spec("mujoco") is None or find_spec("gymnasium") is None:
            self.assertNotEqual(sys.prefix, str(pilot.native.STATION.parent.parent))
            subprocess.run([pilot.native.STATION, "-Bu", "-m", "unittest", self.id()],
                           cwd=pilot.native.REPO, check=True, timeout=120,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"))
            return
        import abc_sim

        env = abc_sim.make_env(task=pilot.TASK, render_cameras=False, chunk_dim=1, control_decimation=1)
        self.addCleanup(env.close)

        def reset():
            env.forget_arm_state()
            env.reset(seed=11, randomize=True)
            # Only image hashing uses stand-ins. No renderer or GPU is initialized.
            return pilot.signature(dict(images=[b"top", b"left", b"right"],
                                        state=env.get_state().tolist()), env)

        initial = reset()
        drawer = "stack_1_top"
        meta = env._last_randomization.metadata
        self.assertEqual(pilot.target_metrics(meta["target_sequence"], [])[0]["drawer"], drawer)
        self.assertLess(pilot.rails(meta, env.data)[drawer], pilot.REARM)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pilot.inspect_drawer(env.model, env.data, meta, drawer)
        row = pilot.forced_open(env, 11, drawer)
        self.assertEqual(pilot.crossings(pilot.rails(meta, env.data), set()), [drawer])
        self.assertEqual(row["witnesses"]["citrus reamer"]["camera"], "top")
        self.assertEqual(pilot.facts([row]), {"single cabinet top drawer": ["citrus reamer"]})
        pilot.verify_reset(initial, reset())


class SequentialPilotTests(unittest.TestCase):
    def test_projection_and_resume(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        msg = pilot.decide(dict(images=[b"a"]*3, state=[0]*20, seed=2, metrics={"truth": 42},
                                drawer_contents={"closed": "hidden"}), None, prompt="find the pen")
        self.assertEqual(set(msg), {"frame", "update", "prompt", "prefix"})
        self.assertEqual(set(msg["frame"]), {"images", "state"})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in (3000, 3001):
                pilot.native.write(root/f"seed-{seed}.json",
                                   dict(task_id=pilot.TASK, seed=seed, reset=seed == 3000))
            self.assertEqual(pilot.remaining_seeds(root), list(range(3001, 3010)))

    def test_conditional_retries_and_paired_effects(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch

        world = SimpleNamespace(suite=SimpleNamespace(cfg={"abc_rigor": "test"}))
        pool = [dict(seed=11, cabinets=1, observations=[observation("bottom", "brush")])]
        for won, opened, n in [(True, True, 1), (False, False, 1), (False, True, 4)]:
            calls = []

            def attempt(world, wire, seed, tag, memory, first, folder, sha):
                calls.append((tag, memory))
                return dict(final_success=won, opened_drawers=["x"] if opened else [], targets=[],
                            discovered=pilot.facts([observation("middle", "cup")]), cabinets=1,
                            replay_sha256="known", total_chunks=4, targets_delivered=0, stop_reason="done",
                            reset=True)

            with TemporaryDirectory() as tmp, patch.object(pilot, "ROOT", Path(tmp)), \
                    patch.object(pilot, "attempt", attempt):
                pilot.trial(world, None, 3000, "test", pool)
                result = pilot.native.read(Path(tmp)/"seed-3000.json")
                self.assertEqual(len(calls), n)
                self.assertEqual(result["eligible"], n == 4)
                if n == 4:
                    self.assertEqual([x[0] for x in calls], [pilot.FIRST, pilot.EMPTY, pilot.FACT, pilot.MISMATCH])
                    self.assertEqual(calls[1][1]["text"], "")
                    self.assertIn("cup", calls[2][1]["text"])
                    self.assertIn("brush", calls[3][1]["text"])
                    self.assertNotIn("cup", calls[3][1]["text"])
                    self.assertTrue(all(result["empty_reproduction"].values()))

    def test_lockstep_full_span_and_delivery(self):
        """Delay chunk completion until a successor is submitted. Update past 160."""
        from concurrent.futures import Future, ThreadPoolExecutor
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from zipfile import ZipFile
        import numpy as np

        class Station:
            def __init__(self):
                self.env = NS(data=NS(time=0), prompt="find the pen", _last_randomization=NS(
                    metadata=dict(target_sequence=[dict(drawer="d", label="pen"),
                                                   dict(drawer="e", label="eraser")],
                                  active_stack_ids=[1])))
                self.cam = ThreadPoolExecutor(1)
                self.count = 0
                self.pending = None

            def reset(self, seed, task):
                return {"prompt": self.env.prompt}

            def capture(self, jpeg):
                return dict(jpegs=[b"JPEG"]*3, state=[0.]*20, prompt=self.env.prompt)

            def _render(self, snap, jpeg):
                return None, np.zeros(20), [b"event"]*3

            def _copy(self):
                return self.env.data, 0, None, 0, None, self.env.prompt, None

            def finish(self):
                delivered = int(self.count >= 161)
                if delivered:
                    self.env.prompt = "find the eraser"
                self.env.data = NS(time=self.count)
                self.pending.set_result(dict(success=False, completed_target_count=delivered))

            def submit(self, actions, speed, lookahead):
                if self.pending:
                    self.finish()
                self.count += 1
                self.pending = Future()
                return NS(done=self.pending, last=not lookahead)

            def capture_started(self, job, jpeg):
                f = Future()
                f.set_result(self.capture(jpeg))
                return f

        class Wire:
            def send(self, msg):
                self.end = msg is None

            def recv(self):
                if self.end:
                    return dict(reset=True, prefix_tokens=0)
                return dict(actions=[[0.]*20]*5, fsq=[1]*5, limit=False, turns=[])

            def poll(self, timeout):
                return True

        a = Station()
        self.addCleanup(a.cam.shutdown)
        world = NS(station=a, jpeg=None, suite=NS(cfg={}, resolve_prompt=lambda *x: x[1]))
        end = pilot.end_snapshot

        def snapshot(station, job, t):
            f = end(station, job, t)
            if job.last:
                station.finish()
            return f

        with TemporaryDirectory() as tmp, patch.object(pilot, "BUDGET", 164), \
                patch.object(pilot, "signature", return_value={}), patch.object(pilot, "end_snapshot", snapshot), \
                patch.object(pilot, "rails", return_value={"d": 0., "e": 0.}):
            path = Path(tmp)
            r = pilot.attempt(world, Wire(), 3000, pilot.FIRST, {"text": ""}, None, path, "test")
            self.assertEqual(r["targets"][0]["delivery_chunk"], 161)
            self.assertEqual(r["instruction_updates"][0]["chunk"], 161)
            self.assertEqual(r["policy_relays"][0]["before_policy_chunk"], 163)
            self.assertEqual(r["total_chunks"], 164)
            records = [json.loads(line) for line in (path/"trajectory.jsonl").read_text().splitlines()]
            self.assertEqual(records[162]["update"], "find the eraser")
            self.assertEqual(records[-1]["end"]["chunk"], 164)
            with ZipFile(path/"frames.zip") as archive:
                for key in ("input-0001", "input-0164", "event-0161", "final"):
                    self.assertIn(key + "/top.jpg", archive.namelist())


if __name__ == "__main__":
    unittest.main()
