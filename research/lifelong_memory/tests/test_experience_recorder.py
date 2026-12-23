"""Offline alignment, object-frame invariance, and channel separation for the recorder."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.lifelong_memory.data.experience_recorder import record


class RecorderTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.attempt = Path(tmp.name)
        self.oracle = self.attempt / "oracle"
        self.oracle.mkdir()
        self.times = np.arange(61) * .01
        self.names = ["bottle_3", "bottle_1", "bottle_4", "bottle_2"]
        self.centers = np.zeros((4, 3))
        self.centers[0] = [.01, .02, .03]
        self.axes = np.tile([0., 0., 1.], (4, 1))
        self.axes[0] = [2., 0., 0.]  # canonical xyz follows local yzx
        self.context = dict(visual=[.1] * 144, proprio=[.2] * 20, seed=456, hidden={"mass": 98})
        self.commands = [dict(chunk=k, observation_tick=t, token_ids=[k] * 5,
                              actions=np.full((5, 20), k).tolist()) for k, t in [(1, 0), (2, 0), (3, 18)]]
        (self.attempt / "commands.jsonl").write_text("".join(json.dumps(c) + "\n" for c in self.commands))
        self.chunk = np.repeat([1, 2, 3], [18, 19, 23])
        self.write_execution()

        def event(start, kind, tick, **kw):
            return dict(name=self.names[0], arm="left", grasp_tick=start, kind=kind, tick=tick, **kw)

        self.events = [
            event(11, "grasp", 11, reference_tick=14, last_tick=25, drift_m=.021),
            event(11, "slip", 16), event(11, "drop", 26), event(11, "fall", 31),
            event(38, "grasp", 38, reference_tick=41, last_tick=56, drift_m=.002),
            event(38, "stable_lift", 45), event(38, "release", 57),
        ]
        self.write_physical()

    def write_execution(self):
        np.savez(self.oracle / "execution.npz", time_s=self.times[1:], chunk=self.chunk,
                 measured=np.arange(60 * 14).reshape(60, 14), hold=np.zeros((60, 14)))

    def write_physical(self, moved=False, hidden=42):
        bottles = [dict(name=n, final_placement=n == self.names[0]) for n in reversed(self.names)]
        report = dict(dt_s=.01, events=self.events, bottles=bottles, thresholds=dict(finger_normal_n=.05),
                      friction=hidden, condition=str(hidden))
        (self.oracle / "physical.json").write_text(json.dumps(report))
        pose = np.zeros((61, 4, 7))
        pose[..., 3] = 1
        rot = np.tile(np.eye(3), (61, 2, 1, 1))
        tip = np.zeros((61, 2, 3))
        tip[:, 0] = self.centers[0] + [.003, .004, .005]
        tip[:, 0, 0] += .001 * (np.arange(61) - 14)
        if moved:
            r = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
            pose[..., :3] = [5., 6., 7.]
            pose[..., 3:] = np.array([1., 0., 1., 0.]) / np.sqrt(2)
            rot = r @ rot
            tip = tip @ r.T + [5., 6., 7.]
        normal = np.zeros((61, 4, 2, 2))
        normal[11:26, 0, 0] = normal[38:57, 0, 0] = 1
        normal[20, 0, 0] = 0
        normal[31, 2, 1] = 1
        np.savez(self.oracle / "physical.npz", time_s=self.times, bottle_names=self.names,
                 bottle_pose=pose, gripper_xyz=tip, gripper_rot=rot, normal_force_n=normal,
                 bottle_center=np.full((61, 4, 3), hidden), mass=hidden)

    def record(self, source="private-episode"):
        return record(self.attempt, source, False, self.centers, self.axes, self.context)

    def test_chunk_boundaries_and_execution_provenance(self):
        self.record()
        p = json.loads((self.oracle / "action_provenance.json").read_bytes())
        self.assertEqual(p["episode_id"], "private-episode")
        self.assertEqual([c["execution_slice"] for c in p["chunks"]], [[0, 18], [18, 37], [37, 60]])
        chunk = p["chunks"][1]
        self.assertEqual((chunk["observation_tick"], chunk["pre_tick"], chunk["post_tick"]), (0, 18, 37))
        source = (self.oracle / p["commands"]).read_bytes().splitlines()
        command = json.loads(source[chunk["command_line"] - 1])
        self.assertEqual(command["token_ids"], chunk["token_ids"])
        self.assertEqual(command[p["action_field"]], self.commands[1]["actions"])
        with np.load(self.oracle / p["execution"]) as execution:
            measured = execution[p["executed_field"]][slice(*chunk["execution_slice"])]
            self.assertEqual(measured.shape, (19, 14))
            self.assertEqual(measured[0, 0], 18 * 14)
        first, second = p["segments"]
        self.assertEqual((first["execution_slice"], first["chunks"]), ([10, 25], [1, 2]))
        self.assertEqual((second["execution_slice"], second["chunks"]), ([37, 56], [3]))
        self.assertEqual(p["brief_contacts"], [dict(name="bottle_4", arm="right", pre_tick=30, post_tick=31)])

    def test_distinct_outcomes_on_same_bottle(self):
        failed, recovered = self.record()
        self.assertTrue(failed["slip"] and failed["drop"] and failed["fall"])
        self.assertFalse(failed["stable_lift"])
        self.assertFalse(recovered["slip"] or recovered["drop"])
        self.assertTrue(recovered["stable_lift"] and recovered["release"])
        self.assertEqual((failed["drift_mm"], recovered["drift_mm"]), (21., 2.))
        self.assertAlmostEqual(failed["confidence"], 14 / 15)
        self.assertTrue(failed["in_bin"] and recovered["in_bin"])
        self.assertFalse(recovered["episode_success"])
        self.assertFalse(failed["positive"])
        self.assertTrue(recovered["positive"])

    def test_canonical_motion_is_invariant_to_world_transform(self):
        for moved in (False, True):
            self.write_physical(moved=moved)
            row = self.record()[0]
            np.testing.assert_allclose(row["grasp_mm"], [4., 5., 3.], atol=1e-9)
            self.assertAlmostEqual(row["axis_offset_mm"], 3.)
            np.testing.assert_allclose(row["grasp_rot"], np.eye(3)[[1, 2, 0]], atol=1e-9)
            for key in ("approach_mm", "lift_mm"):
                np.testing.assert_allclose(row[key], [0., 0., 10.], atol=1e-9)
            self.assertAlmostEqual(row["lift_duration_s"], .1)

    def test_no_metadata_leakage_or_stale_rows(self):
        rows = self.record()
        self.context.update(hidden=None, seed=987, profile="forbidden", path="/oracle")
        self.write_physical(hidden=999)
        self.assertEqual(self.record(source="another-episode"), rows)
        persisted = (self.attempt / "experience.jsonl").read_bytes().splitlines()
        self.assertEqual([json.loads(line) for line in persisted], rows)
        self.assertEqual(set(rows[0]["context"]), {"visual", "proprio"})
        self.assertEqual(set(rows[0]), {"schema_version", "context", "arm", "grasp_mm", "grasp_rot",
                                       "axis_offset_mm", "approach_mm", "lift_mm", "lift_duration_s",
                                       "confidence", "stable_lift", "slip", "drop", "release", "fall",
                                       "censored", "drift_mm", "in_bin", "episode_success", "positive"})
        self.events.clear()
        self.write_physical()
        self.assertEqual(self.record(), [])
        self.assertEqual((self.attempt / "experience.jsonl").read_bytes(), b"")

    def test_noncontiguous_chunk_rejected(self):
        self.chunk[20] = 1
        self.write_execution()
        with self.assertRaises(ValueError):
            self.record()
