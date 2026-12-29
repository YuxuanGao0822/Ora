"""CPU tests for the shared history and the two autoregressive FSQ branches."""
from copy import deepcopy
import math
import unittest

import torch

from . import tstar_policy_probe as probe


def fixture():
    chosen = [10, 20, 30, 40, 50]
    rejected = [10, 21, 30, 40, 51]
    row = dict(seed=1000, t_star=2, fsq_win=chosen, fsq_fail=rejected,
               slots_different=[2, 5], pre_action_history_exact=True)
    turns = [
        dict(kind="text", chunk_idx=1, generated=[7, 8, 9]),
        dict(kind="action", chunk_idx=1, generated=chosen + [98, 99]),
        dict(kind="text", chunk_idx=2, generated=[2, 3]),
        dict(kind="action", chunk_idx=2, generated=chosen + [98, 99]),
        dict(kind="action", chunk_idx=3, generated=chosen + [98, 99]),
    ]
    win = dict(seed=1000, prompt="sweep", final_success=True, turns=turns,
               obs_by_chunk={i: dict(images=[b"a", b"b", b"c"], state=[0.] * 20)
                             for i in (1, 2, 3)})
    fail = deepcopy(win)
    fail["final_success"] = False
    fail["turns"][3]["generated"] = rejected + [98, 99]
    fail["obs_by_chunk"][3]["images"][0] = b"post-action"
    fail["obs_by_chunk"][3]["state"][0] = .125
    return win, fail, row


class AlignmentTest(unittest.TestCase):
    def test_cut_after_event_and_drop_later_observations(self):
        win, fail, row = fixture()
        tape = probe.aligned(win, fail, row)
        self.assertEqual(tape["turns"], win["turns"][:4])
        self.assertEqual(tape["turns"][-1]["generated"][:5], row["fsq_win"])
        self.assertEqual(set(tape["obs_by_chunk"]), {1, 2})
        self.assertIn(3, win["obs_by_chunk"])

    def test_no_visual_or_physical_drift_through_event(self):
        for chunk in (1, 2):
            with self.subTest(chunk=chunk, field="images"):
                win, fail, row = fixture()
                fail["obs_by_chunk"][chunk]["images"][2] = b"d"
                with self.assertRaises(ValueError):
                    probe.aligned(win, fail, row)
            with self.subTest(chunk=chunk, field="state"):
                win, fail, row = fixture()
                # Compare actual float64 bytes, including the sign bit of zero.
                fail["obs_by_chunk"][chunk]["state"][19] = -0.
                with self.assertRaises(ValueError):
                    probe.aligned(win, fail, row)

    def test_prompt_and_all_pre_action_turns_must_match(self):
        for turn in (None, 0, 1, 2):
            with self.subTest(turn=turn):
                win, fail, row = fixture()
                if turn is None:
                    fail["prompt"] = "different instruction"
                else:
                    fail["turns"][turn]["generated"][0] += 1
                with self.assertRaises(ValueError):
                    probe.aligned(win, fail, row)

    def test_disallow_stale_audit(self):
        for key, value in (("t_star", 1), ("slots_different", [2]),
                           ("fsq_fail", [10, 21, 30, 40, 53])):
            with self.subTest(key=key):
                win, fail, row = fixture()
                row[key] = value
                with self.assertRaises(ValueError):
                    probe.aligned(win, fail, row)


class ScoringTest(unittest.TestCase):
    def test_hybrid_two_branch_replay_and_same_prefix(self):
        from .test_injection_sensitivity_probe import HybridTest
        from types import SimpleNamespace

        hybrid = HybridTest()
        self.addCleanup(hybrid.doCleanups)
        hybrid.setUp()
        ora = SimpleNamespace(backend=SimpleNamespace(engine=hybrid.model, policy=hybrid.p, session_cfg=None))
        row = dict(seed=1000, fsq_win=hybrid.turns[-1]["targets"][:5],
                   fsq_fail=[9, 10, 12, 14, 16], slots_different=[2, 5])
        for z in (None, torch.randn(1, 32, 32)):
            actual = probe.evaluate(ora, hybrid.turns, z, row)
            reverse = probe.evaluate(ora, hybrid.turns, z,
                                     dict(row, fsq_fail=row["fsq_win"], fsq_win=row["fsq_fail"]))
            self.assertEqual(actual["plus"], reverse["minus"])
            self.assertEqual(actual["minus"], reverse["plus"])
            self.assertEqual(actual["plus"][0], actual["minus"][0])
            self.assertNotEqual(actual["plus"][2], actual["minus"][2])

    def test_reference_subtraction_and_gain_sign(self):
        models = {}
        for j, name in enumerate(probe.MODELS):
            models[name] = {}
            for arm in (probe.dose.ARMS if name in probe.dose.MODELS else ["Empty"]):
                p = -8. + j + (arm == "Relevant")
                models[name][arm] = dict(views=probe.scores([p]*5, [-4.]*5, [2, 5]))
        s = probe.summarize([dict(models=models)])
        self.assertEqual(s["full"][probe.REF]["arms"]["Empty"]["reward"]["mean"], 0)
        m = s["diff"][probe.MODELS[2]]
        self.assertEqual(m["arms"]["Relevant"]["reward"]["mean"], 6.)
        self.assertEqual(m["relevant_minus"]["Random"]["plus"]["mean"], 2.)
        self.assertEqual(m["relevant_minus"]["Mean"]["pref"]["mean"], 2.)

    def test_candidate_uses_own_previous_tokens_and_preserves_controls(self):
        _, _, row = fixture()
        targets = row["fsq_win"] + [98, 99]
        prompt = [6, 7, 8]
        pt = dict(kind="action", n_input=len(prompt), targets=targets.copy(),
                  full_ids=torch.tensor(prompt + targets[:-1]))
        branch = probe.candidate(pt, row["fsq_fail"])
        self.assertEqual(branch["targets"], row["fsq_fail"] + [98, 99])
        self.assertEqual(branch["full_ids"].tolist(), prompt + row["fsq_fail"] + [98])
        self.assertEqual(pt["targets"], targets)
        self.assertEqual(pt["full_ids"].tolist(), prompt + targets[:-1])

    def test_slot_specific_legal_normalization(self):
        ids = [torch.tensor([i, i + 5]) for i in range(5)]
        logits = [torch.tensor([0., math.log(3.)])] * 5
        values = probe.logps(logits, ids, [0, 6, 2, 8, 4])
        self.assertEqual(len(values), 5)
        for value, p in zip(values, (.25, .75, .25, .75, .25), strict=True):
            self.assertAlmostEqual(value, math.log(p), places=6)
        with self.assertRaises(ValueError):
            probe.logps(logits, ids, [1, 6, 2, 8, 4])
        with self.assertRaises(ValueError):
            probe.logps([torch.tensor([0., math.nan])] + logits[1:], ids, [0, 6, 2, 8, 4])

    def test_masks_and_reversal(self):
        # An identical token in slot 3 can have a different conditional
        # likelihood after the branches separate in slot 2.
        plus = [-1., -2., -4., -1., -1.]
        minus = [-1., -1., -1., -1., -3.]
        forward = probe.scores(plus, minus, [2, 5])
        reverse = probe.scores(minus, plus, [2, 5])
        for scope, (a, b) in {"first": (-2., -1.), "diff": (-3., -4.),
                              "full": (-9., -7.)}.items():
            self.assertEqual(forward[scope]["plus"], a)
            self.assertEqual(forward[scope]["minus"], b)
            self.assertEqual(forward[scope]["pref"], a - b)
            self.assertEqual(reverse[scope]["pref"], b - a)


if __name__ == "__main__":
    unittest.main()
