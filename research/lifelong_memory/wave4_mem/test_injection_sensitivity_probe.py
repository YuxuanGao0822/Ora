"""No CUDA or simulator required. Run with the native CPU environment."""
import asyncio
from contextlib import ExitStack
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from . import injection_sensitivity_probe as probe
from . import summarize_injection as summary
from .test_raw_interference_ablation import _tiny_model, _turn


class DoseTest(unittest.TestCase):
    def test_zero_is_wrapped_and_all_positive_doses_are_distinct(self):
        z = {a: torch.tensor([[[-.5, float(i)]]]) for i, a in enumerate(probe.ARMS[1:], 1)}
        keys, tensors = probe.variants(z)
        self.assertEqual(len(tensors), 11)
        self.assertIsNone(tensors["Empty"])
        self.assertEqual(len(set(keys["0.0"].values())), 2)
        for a in probe.ALPHAS:
            self.assertEqual(keys[str(a)]["Empty"], "Empty")
            for c, x in z.items():
                value = tensors[keys[str(a)][c]]
                self.assertTrue(torch.equal(value, (a*x).bfloat16()))
                if a == 0:
                    self.assertFalse(torch.signbit(value).any())

    def test_ties_support_and_ulp_units(self):
        ids = [torch.tensor([10, 11])] * 5
        a = [torch.tensor([16., 16.], dtype=torch.bfloat16)] * 5
        b = [torch.tensor([15.875, 16.125], dtype=torch.bfloat16)] * 5
        x, y = probe.slots(a, ids), probe.slots(b, ids)
        self.assertEqual(x[0]["token"], 10)
        self.assertEqual(x[0]["margin"], 0.)
        self.assertEqual(y[1]["margin_ulp"], 2.)
        diff = probe.contrast(a, b, x, y)[0]
        self.assertTrue(diff["flip"])
        self.assertAlmostEqual(diff["l2_ulp"], math.sqrt(2))
        self.assertEqual(diff["linf_ulp"], 1.)
        self.assertEqual(diff["rel_top1_delta_ulp"], 1.)
        self.assertEqual(diff["max_delta_ulp"], -1.)
        self.assertEqual(probe.slots([torch.tensor([8., 7.])] * 5, ids)[1]["ulp"], .0625)
        with self.assertRaises(ValueError):
            probe.slots([torch.tensor([8., math.nan])] * 5, ids)

    def test_donor_is_fixed_train_failure_and_excludes_self(self):
        choices = [dict(seed=i, final_success=i == 1002, saved_turns=4)
                   for i in (1000, 1001, 1002, 1050, 2201)]
        idx = {"tasks": {probe.arena.TASK: choices}}
        self.assertEqual(probe.donors(idx, 1000)["seed"], 1001)
        self.assertEqual(probe.donors(idx, 2201), probe.donors(idx, 2201))

    def test_flip_margin_audit_uses_both_sides_and_legal_slot_index(self):
        ids = [torch.tensor([10, 11])] * 5
        x = [torch.tensor([16., 16.])] * 5
        y = x.copy()
        y[1] = torch.tensor([16., 16.125])
        y[4] = torch.tensor([16., 16.25])
        a, b = (probe.slots(z, ids) for z in (x, y))
        diff = probe.contrast(x, y, a, b)
        view = "common_history"
        data = dict(seed=2201, keys={"1.0":{k:k for k in summary.ARMS}},
                    scores={k:{view:a if k == "Relevant" else b} for k in summary.ARMS},
                    diffs={"1.0":{view:{k:diff for k in summary.CONTROL}}})
        stat = summary.block_a([data], "1.0", view)["relevant_minus"]["Mean"]
        self.assertEqual(stat["flipped_margins"], [[2201, 2, 0., 1.], [2201, 5, 0., 2.]])
        self.assertEqual(stat["both_le_one_ulp"], 1)
        self.assertEqual(stat["by_slot_ulp"]["linf"], [0., 1., 0., 0., 2.])

    def test_utility_sign_and_resume(self):
        keys = {str(a): {k: k for k in probe.ARMS} for a in probe.ALPHAS}
        scores = {k: dict(fsq_nll=i, fsq_init_nll=-i) for i, k in enumerate(probe.ARMS)}
        u = probe.utilities(keys, scores)
        self.assertEqual(u["1.0"]["Empty"]["fsq_nll"], -1)
        self.assertEqual(u["0.5"]["Mean"]["fsq_init_nll"], -2)
        with tempfile.TemporaryDirectory() as d:
            path = probe.todo(Path(d), {}, "B", "m", 7)
            probe.save(path, dict(model="m", seed=7, part="B", plan_sha256=probe.sha({}),
                                  keys=keys, scores=scores))
            self.assertIsNone(probe.todo(Path(d), {}, "B", "m", 7))
            with self.assertRaises(ValueError):
                probe.todo(Path(d), {"different": True}, "B", "m", 7)
            with self.assertRaises(ValueError):
                probe.save(path, {})


class HybridTest(unittest.TestCase):
    def setUp(self):
        from research.ora_followup.rl_native.timing import kernels

        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(torch.random.fork_rng(devices=[]))
        stack.enter_context(torch.no_grad())
        stack.enter_context(kernels("baseline_eager", False))
        torch.random.default_generator.manual_seed(7)
        self.model = _tiny_model()
        proto = SimpleNamespace(text_vocabulary_size=6, done_token_id=7, think_token_id=1,
                                route=SimpleNamespace(allowed_token_ids=[1, 7, 8, 9]),
                                action_schedule=[[8 + 2*i, 9 + 2*i] for i in range(5)])
        header = probe.w.MEM_HDR_TEXT
        tokenizer = SimpleNamespace(encode=lambda s, **kw: [1] * (9 if s == header else 8))
        self.p = SimpleNamespace(protocol=proto, terminal_id=18, terminal_b_id=5, tokenizer=tokenizer)
        self.turns = [_turn(0, [1, 4, 2, 3, 18]), _turn(1, [8, 11, 12, 15, 16, 2, 3, 18]),
                      _turn(2, [1, 3, 2, 3, 18]), _turn(3, [9, 11, 12, 14, 17, 2, 3, 18])]

    def batch(self, z):
        hf = probe.fresh(self.model, self.p, None)
        asyncio.run(hf.open())
        try:
            scores = probe.replay_batch(self.model, self.p, hf, self.turns, z)
            self.assertEqual(hf.resident_tokens, (49 if z is not None else 0) + 12)
            self.assertEqual(hf.turn, 4)
            return scores
        finally:
            asyncio.run(hf.close())

    def test_trajectory_legal_nll_matches_cf_dpo(self):
        ref = probe.cf.replay_episode(self.model, self.p, None, self.turns, window_turns=4,
                                      backward=False, eligible_init=True)
        actual, = self.batch(None)
        for m in ("fsq_nll", "fsq_init_nll"):
            self.assertAlmostEqual(ref[m], actual[m], delta=1e-6)
        self.assertEqual(actual["n_fsq"], 10)

    def test_batched_prefix_matches_single_and_no_cross_lane_leakage(self):
        z = torch.randn(3, 32, 32)
        multiple = self.batch(z)
        single = [self.batch(t[None])[0] for t in z]
        for a, b in zip(multiple, single, strict=True):
            for m in ("fsq_nll", "fsq_init_nll"):
                self.assertAlmostEqual(a[m], b[m], delta=1e-5)
        self.assertNotEqual(single[0]["fsq_nll"], single[1]["fsq_nll"])

    def test_anchored_history_greedy_and_forced(self):
        ora = SimpleNamespace(backend=SimpleNamespace(engine=self.model, policy=self.p, session_cfg=None))
        z = torch.randn(1, 32, 32)
        greedy, ids = probe.anchored(ora, self.turns[:2], z, False)
        fixed, _ = probe.anchored(ora, self.turns[:2], z, True)
        self.assertTrue(torch.equal(greedy[0], fixed[0]))
        expected = [s["token"] for s in probe.slots(greedy, ids)]
        pt = dict(self.turns[1], targets=expected + [2, 3, 18])
        same, _ = probe.anchored(ora, [self.turns[0], pt], z, True)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(greedy, same, strict=True)))


if __name__ == "__main__":
    unittest.main()
