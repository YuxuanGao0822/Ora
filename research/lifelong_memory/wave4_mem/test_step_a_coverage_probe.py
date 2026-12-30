"""CPU invariants including equivalence to the original independent two replays."""
from types import SimpleNamespace
import unittest

import torch

from . import step_a_coverage_probe as a


class CoverageTest(unittest.TestCase):
    def test_sampling(self):
        for i in range(1, 21):
            orig, swap, uniform, early, mask = a.schedules(159, i).values()
            self.assertEqual(orig[:3], [1, 12, 22])
            self.assertEqual(early[:20], list(range(1, 21)))
            self.assertEqual(len(set(uniform)), 32)
            self.assertEqual(len(set(early)), 32)
            self.assertIn(i, swap)
            self.assertEqual(len(set(swap)), 16)
            self.assertEqual(i in mask, i in orig)
            for x, y in ((orig, swap), (early, mask)):
                self.assertEqual(sum(u != v for u, v in zip(x, y, strict=True)), int(i not in orig))
            if i not in orig:
                self.assertEqual(mask[i-1], i-1)
                self.assertEqual(swap.index(i), min(range(16), key=lambda k: abs(orig[k]-i)))

    def test_label_independence(self):
        for i in range(1, 21):
            for g in ("orig16", "early20_tail12", "uniform32"):
                self.assertEqual(a.schedules(159, 1)[g], a.schedules(159, i)[g])
        with self.assertRaises(ValueError):
            a.schedules(24, 1)

    def test_whole_transition(self):
        rich = {k: torch.arange(5) for k in (*a.FIELDS, "task_emb", "cot_segs")}
        rich["transition_chunks"] = [1, 2, 5, 7, 8]
        selected = a.select(rich, [2, 2, 8])
        for k in a.FIELDS:
            self.assertEqual(selected[k].tolist(), [1, 1, 4])
        self.assertTrue(torch.equal(selected["cot_segs"], rich["cot_segs"]))

    @torch.no_grad()
    def test_positions_and_frozen_weights(self):
        e = a.w.RichLatentMemoryFormer(hidden_size=32, d_mem=24, n_heads=4).eval().requires_grad_(False)
        emb = torch.nn.Embedding(8, 32)
        before = {k: v.clone() for k,v in e.state_dict().items()}
        rich = dict(transition_chunks=list(range(1, 33)), vis_views=torch.randn(32,6,32),
                    vis_delta=torch.randn(32,32), act_slots=torch.zeros(32,5,dtype=torch.long),
                    state_norm=torch.randn(32,20), state_delta=torch.randn(32,20),
                    meta=torch.randn(32,4), task_emb=torch.randn(1,32), cot_segs=torch.randn(3,32))
        small = a.select(rich, list(range(1,17)))
        self.assertEqual(a.encode(e, rich, emb).shape, (1,32,32))
        self.assertTrue(torch.equal(a.encode(e, small, emb), e(small, emb)))
        self.assertTrue(all(torch.equal(v, before[k]) for k,v in e.state_dict().items()))

    def test_cache_fork_matches_independent_replay(self):
        from .test_injection_sensitivity_probe import HybridTest
        fixture = HybridTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        ora = SimpleNamespace(backend=SimpleNamespace(engine=fixture.model, policy=fixture.p, session_cfg=None))
        for other, slots in (([8, 10, 12, 14, 16], [1,2,5]), ([9,10,12,14,16], [2,5]),
                             ([9,11,12,14,16], [5])):
            r = dict(seed=1000, fsq_win=fixture.turns[-1]["targets"][:5],
                     fsq_fail=other, slots_different=slots)
            for z in (None, torch.randn(1,32,32)):
                self.assertEqual(a.evaluate(ora, fixture.turns, z, r), a.t.evaluate(ora, fixture.turns, z, r))

    def test_anchor(self):
        d = dict(latent_sha256="same", plus=[1.], minus=[2.])
        a.check_anchor(d, d)
        for k in d:
            with self.assertRaises(ValueError):
                a.check_anchor(dict(d, **{k: None}), d)

    def test_preference_decomposition_and_paired_resampling(self):
        from . import summarize_step_a as s
        import numpy as np
        matrix = {g: {arm: np.array([[-4., -5.], [-3., -5.]]) for arm in s.dose.ARMS}
                  for g in s.a.SCHEMES}
        matrix[s.EARLY]["Relevant"] += np.array([[1., -2.], [0., -3.]])
        matrix[s.EARLY]["Random"][:, 0] += 2.
        stats = s.aggregate(matrix)
        gain = stats["relevant_minus"][s.EARLY]["Random"]
        self.assertEqual((gain["plus"], gain["minus_drop"], gain["pref"]), (-1.5, 2.5, 1.))
        self.assertEqual(gain["ci95"], [1., 1.])
        self.assertEqual(stats["interventions"][s.EARLY+"_minus_"+s.MASK]["paired_gain"]["Random"], gain)
        with self.assertRaises(ValueError):
            s.measure([[1., float("nan")]])
