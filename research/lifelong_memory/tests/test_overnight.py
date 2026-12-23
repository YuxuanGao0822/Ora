"""Small tests of the blind query path, signed revisions, and held-out schedule."""
import unittest

import numpy as np

from research.lifelong_memory.memory import bank
from research.lifelong_memory.memory.steering import project, ranker, Guide
from research.lifelong_memory.overnight.protocol import formal, GRID

CTX = dict(visual=[0.]*144, proprio=[0.]*20, chroma=[20.]*12)


def grip(ok, z=0.):
    return dict(context=CTX, arm="left", positive=ok, grasp_mm=[0., 0., z],
                grasp_rot=np.eye(3).tolist(), approach_mm=[0., 0., -10.], lift_mm=[0., 0., 20.],
                confidence=1., stable_lift=ok, slip=not ok, drop=False, drift_mm=2., axis_offset_mm=z)


class Overnight(unittest.TestCase):
    def test_schedule(self):
        streams = list(formal(GRID["C_med"]))
        self.assertEqual(len({r["seed"] for _, rows in streams for r in rows}), 180)
        orders = set()
        for _, rows in streams:
            self.assertEqual(len(rows), 30)
            stages = {r["stage"]: r for r in rows[::5]}
            orders.add(tuple(stages))
            self.assertEqual(stages["C1"]["condition"], stages["Acquisition"]["condition"])
            self.assertNotEqual(stages["C3"]["condition"], stages["Acquisition"]["condition"])
            self.assertEqual(stages["C2"]["condition"], stages["Acquisition"]["condition"])
            self.assertTrue(all(1000 <= r["seed"] <= 6999 for r in rows))
        self.assertEqual(len(orders), 6)

    def test_memory_modes(self):
        for arm, n in zip(("B0", "B2", "B3", "B4", "B5"), (0, 1, 3, 6, 3)):
            state = {}
            for i in range(4):
                state, _ = bank.update(arm, state, CTX, [grip(True), grip(False)], False, str(i))
            hits = bank.retrieve(arm, state, CTX)
            self.assertEqual(len(hits), n)
            if arm == "B5":
                self.assertTrue(all(h["positive"] for h in hits))
            if arm == "B2":
                self.assertEqual(set(hits[0]), {"raw", "context"})

    def test_revision(self):
        prior, _ = bank.revise([], [grip(True, -2.), grip(True, 2.)], CTX)
        self.assertEqual(prior[0]["variance"]["grasp_mm"][-1], 4.)
        bank2, events = bank.revise(prior, [grip(False), grip(False)], CTX)
        self.assertEqual(len(bank2), 2)
        self.assertEqual(bank2[0]["contradictions"], 1)
        self.assertTrue(events[0]["split"])
        self.assertEqual(prior[0]["weight"], 1.)
        same = bank.retrieve("B6", {"bank": prior}, CTX)[0]
        other = bank.retrieve("B6", {"bank": prior}, dict(CTX, chroma=[120.]*12))[0]
        self.assertGreater(same["gate"], other["gate"])

    def test_projection_then_ranking(self):
        hits = bank.retrieve("B4", {"bank": [grip(True)]}, CTX)
        self.assertEqual(set(hits[0]), {"arm", "positive", "gate", *bank.FIELDS})
        target = project(hits, [[.03, 0., .01, 1., 0., 0., 0.]], [np.zeros(3)], [np.array([0., 0., 1.])])
        state = [0., 0., 0., 1., 0., 0., 0., 1., 0., 0.] * 2
        goal = Guide(hits).goal(state, target)
        actions = np.tile(np.array(state), (8, 5, 1))
        actions[2, -1, 0] = .03
        scores, meta = ranker(goal)(actions, np.zeros(8))
        self.assertEqual(meta["gamma"], 0.)
        self.assertEqual(scores.argmax(), 2)
