"""CPU tests for the observable memory path and read-before-write protocol."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .bank import Bank, _pack, make_entry


class Words:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)


def key(task=0., visual=0.):
    def unit(angle):
        return _pack([math.cos(angle), math.sin(angle)])

    return dict(k_task=unit(task), k_vis=unit(visual))


def episode(k, success=True, done=True):
    states = np.zeros((4, 20))
    states[:, 0] = [0, .02, .04, .03]
    states[:, 9] = [0, .7, .8, .1]
    thoughts = ["<think>" + "move " * 80 + "</think>", "check " * 50 + "<done>"]
    return make_entry(k, Words(), thoughts, states, success, done, 3)


class BankTest(unittest.TestCase):
    def test_mixed_cosine_and_bounded_plain_prefix(self):
        b, tok = Bank(), Words()
        e = episode(key())
        self.assertEqual(e["motor_summary"]["closes"], [1, 0])
        self.assertEqual(e["motor_summary"]["path_m"], [.05, 0.])
        self.assertEqual([len(t.split()) for t in e["plan_summary"].values()], [60, 40])
        b.update(e)
        self.assertAlmostEqual(b.retrieve(key(0, math.pi/2), tok).scores[0], .6)
        self.assertFalse(b.retrieve(key(math.pi/2, 0), tok).prefix)
        b.update(episode(key(0, math.pi/2)))
        b.update(episode(key(), False))
        b.update(episode(key(0, math.pi/2), False, False))
        hit = b.retrieve(key(), tok)
        self.assertEqual(hit.polarities, ["success", "success", "failure", "failure"])
        self.assertIn("AVOID premature done", hit.prefix)
        self.assertIn("AVOID budget exhausted", hit.prefix)
        self.assertNotIn("<", hit.prefix)
        self.assertLessEqual(len(tok.encode(hit.prefix)), 220)

    def test_committed_view_revision_and_positive_only(self):
        b, tok, q = Bank(), Words(), key()
        b.update(episode(q))
        b.update(episode(q))
        with TemporaryDirectory() as root:
            snapshot = Path(root) / "prior.json"
            b.save(snapshot)
            prior = Bank.load(snapshot)
            hit = prior.retrieve(q, tok)
            self.assertEqual(hit.ids, [0])
            self.assertEqual(prior.prototypes[0]["reliability"], .75)
            b.update(episode(q, False), hit.ids)
            self.assertEqual((b.positive, b.negative, b.revisions), (1, 1, 1))
            self.assertEqual(b.prototypes[0]["reliability"], .6)
            b.update(episode(q, False), b.retrieve(q, tok, dropout=True).ids)
            self.assertEqual(b.revisions, 1)
            b.update(episode(q))
            self.assertEqual(b.prototypes[0]["counterexample"], "premature_done")
            self.assertEqual(Bank.load(snapshot).retrieve(q, tok), hit)
        a3 = Bank(positive_only=True)
        a3.update(episode(q))
        a3.update(episode(q, False), [0])
        self.assertEqual((len(a3.entries), a3.negative, a3.revisions), (1, 0, 0))
