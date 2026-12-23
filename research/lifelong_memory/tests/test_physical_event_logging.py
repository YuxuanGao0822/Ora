"""Native contact/FK checks and deterministic tests of the offline event proxies."""

import json
import tempfile
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np

from research.lifelong_memory.environments.diagnostics import Diagnostics, SIDES, _events


def _model():
    # Deliberately use nested collision bodies and out-of-order free joints.
    bottles = "".join(f"""
        <body name="bottle_{b}" pos="0 {b - 1} 0">
          <freejoint name="bottle_{b}_joint"/>
          <body name="bottle_{b - 1}_bottle_0_object" pos=".01 0 0">
            <geom type="sphere" size=".02" mass=".05"/>
          </body>
        </body>""" for b in (4, 1, 3, 2))
    hands = ""
    for arm, y in zip(SIDES, (0, 2)):
        fingers = "".join(f"""
            <body name="{arm}_link_{finger}_finger" pos="0 {dy} 0">
              <joint name="{arm}_{finger}_finger" type="slide" axis="0 1 0"/>
              <body><geom type="sphere" size=".01" mass=".02"/></body>
            </body>""" for finger, dy in zip(SIDES, (.029, -.029)))
        hands += f"""
        <body pos=".01 {y} 0">
          <joint name="{arm}_motion" type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
          <site name="{arm}_grasp_site" pos=".01 0 0" quat="1 0 0 1"/>
          {fingers}
        </body>"""
    return mj.MjModel.from_xml_string(f"""
        <mujoco><option gravity="0 0 0" timestep=".002"/>
          <worldbody>{bottles}{hands}</worldbody>
        </mujoco>""")


class PhysicalLogTest(unittest.TestCase):
    def test_tick_alignment_contacts_and_abc_mask(self):
        model = _model()
        data = mj.MjData(model)
        data.qvel[model.jnt_dofadr[model.joint("left_motion").id]] = .1
        record = Diagnostics(model, data)
        mj.mj_step(model, data)
        untouched = (data.qpos.copy(), data.qvel.copy(), data.site_xpos.copy())
        record.sample(model, data)
        metrics = dict(bottle_in_bin_mask=[[True, False, True, False]],
                       bottle_names=["bottle_4", "bottle_1", "bottle_2", "bottle_3"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            result = record.save(path, metrics)
            self.assertEqual(json.loads((path / "physical.json").read_text()), result)
            self.assertEqual(result["ticks"], 1)
            bottles = result["bottles"]
            self.assertEqual([b["final_placement"] for b in bottles], [False, True, False, True])
            self.assertEqual([b["contact_s"] for b in bottles], [.002, 0., .002, 0.])
            self.assertGreater(bottles[0]["peak_force_n"], 0)
            for before, after in zip(untouched, (data.qpos, data.qvel, data.site_xpos)):
                np.testing.assert_array_equal(before, after)
            with np.load(path / "physical.npz") as log:
                self.assertFalse(log["contact"][0].any())
                self.assertTrue(log["contact"][1, 0, 0].all())
                self.assertTrue(log["contact"][1, 2, 1].all())
                self.assertEqual(log["contact"].sum(), 4)
                self.assertTrue((log["normal_force_n"][1, 0, 0] > 0).all())
                np.testing.assert_allclose(log["relative_xyz"][0, 0, 0], [0, .01, 0], atol=1e-7)
                mj.mj_forward(model, data)
                expected = data.site_xpos[model.site("left_grasp_site").id]
                self.assertGreater(expected[2], 0)
                np.testing.assert_allclose(log["gripper_xyz"][1, 0], expected, atol=1e-8)

    def test_missing_native_tick(self):
        model = _model()
        data = mj.MjData(model)
        record = Diagnostics(model, data)
        mj.mj_step(model, data, nstep=2)
        record.sample(model, data)
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            record.save(Path(folder), {"bottle_in_bin_mask": [False] * 4})


class EventTest(unittest.TestCase):
    def setUp(self):
        self.normal = np.zeros((120, 2, 2))
        self.normal[5:70, 0] = 1
        self.other = np.zeros(120, bool)
        self.z = np.zeros(120)
        self.z[20:80] = .06
        self.xyz = np.zeros((120, 2, 3))
        self.rot = np.tile(np.eye(3), (120, 2, 1, 1))
        self.aperture = np.zeros((120, 2))

    def events(self):
        return _events("bottle_1", .01, self.normal, self.other, self.z,
                       self.xyz, self.rot, self.aperture)

    def test_slip_and_drop_vs_opening(self):
        self.normal[29, 0] = 0
        self.xyz[40:70, 0, 0] = .02
        events = self.events()
        self.assertEqual([(e["kind"], e["tick"]) for e in events],
                         [("grasp", 5), ("stable_lift", 20), ("slip", 40), ("drop", 70), ("fall", 80)])
        self.assertEqual(events[0]["drift_m"], .02)
        self.assertEqual(events[-2]["fall_tick"], 80)
        self.aperture[71:, 0] = .01
        self.assertEqual([e["kind"] for e in self.events()],
                         ["grasp", "stable_lift", "slip", "release", "opening", "fall"])

    def test_fall_before_opening(self):
        self.z[72:] = 0
        self.aperture[73:, 0] = .01
        events = {e["kind"]: e for e in self.events()}
        self.assertEqual(events["fall"]["tick"], 72)
        self.assertEqual(events["opening"]["tick"], 73)
        self.assertEqual(events["release"]["tick"], 70)
        self.assertNotIn("drop", events)

    def test_only_qualified_regrasp_or_transfer_stops_fall(self):
        for arm in range(2):
            with self.subTest(arm=arm):
                self.normal[74:86] = 0
                self.normal[74, arm] = 1
                self.assertIn("drop", [e["kind"] for e in self.events()])
                self.normal[74:86, arm] = 1
                self.assertNotIn("fall", [e["kind"] for e in self.events()])

    def test_incomplete_followup(self):
        self.normal[70:118, 0] = 1
        self.z[80:119] = .06
        events = {e["kind"]: e for e in self.events()}
        self.assertIn("fall", events)
        self.assertNotIn("drop", events)
        self.assertEqual(events["censored"]["windows"], ["opening"])
        self.normal[110:, 0] = 0
        self.z[119] = .06
        self.assertEqual(self.events()[-1]["windows"], ["fall"])

    def test_separate_hands_handoff_and_regrasp(self):
        self.normal[5:70, 0, 1] = 0
        self.normal[5:70, 1, 1] = 1
        self.assertFalse(self.events())
        self.normal[5:70, 0, 1] = 1
        self.normal[69:90, 1] = 1
        self.normal[97:, 0] = 1
        self.xyz[97:, 0, 1] = .1
        self.other[20:80] = True
        events = self.events()
        self.assertEqual([(e["kind"], e["arm"]) for e in events],
                         [("grasp", "left"), ("grasp", "left"), ("censored", "left"), ("grasp", "right")])
        self.assertEqual(events[2]["windows"], ["grasp_end"])


if __name__ == "__main__":
    unittest.main()
