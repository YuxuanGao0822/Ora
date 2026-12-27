"""CPU tests for the Phase A.2 data split, gradient replay and verification gate."""
from __future__ import annotations

import random
import unittest

import torch

from . import cf_dpo as cf
from .wave4_1_1 import PILOT_TASKS


def pairs():
    task = PILOT_TASKS[0]
    rows = [dict(task_id=task, seed=s, policy_seed=int(win), saved_turns=2, final_success=win)
            for s in [*range(1000, 1025), 1050, 2200, 2400] for win in [False, True]]
    return cf.training_pairs(dict(tasks={task: rows}))


class TestCounterfactual(unittest.TestCase):
    def test_split_and_dropout(self):
        data = pairs()
        plan = cf.epoch_plan(data, random.Random(42))
        self.assertEqual(plan, cf.epoch_plan(data, random.Random(42)))
        self.assertEqual(sum(drop for _, _, drop in plan), 5)
        self.assertEqual({p.seed for p, _, _ in plan}, set(range(1000, 1025)))
        for p, rand, _ in plan:
            self.assertFalse(rand["final_success"])
            self.assertIn(rand["seed"], range(1000, 1025))
            self.assertNotEqual(p.seed, rand["seed"])

    def test_alignment_requires_same_scene_and_executed_action(self):
        pair = pairs()[0]
        obs = {i: dict(images=(b"A",), state=[0.0]) for i in range(1, 18)}
        win = dict(pair.win, prompt="task", obs_by_chunk=obs)
        fail = dict(pair.fail, prompt="task", obs_by_chunk=obs.copy(),
                    turns=[dict(chunk_idx=i, generated=[i] * 5, kind="action") for i in range(1, 17)])
        memory = dict(is_win=False, prompt="task", transition_chunks=list(range(1, 17)),
                      act_slots=torch.arange(1, 17).view(-1, 1).expand(-1, 5).clone())
        cf.check_alignment(pair, win, fail, memory)
        memory["act_slots"][1, 3] = 9
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            cf.check_alignment(pair, win, fail, memory)
        fail["obs_by_chunk"][1] = dict(images=(b"B",), state=[0.0])
        with self.assertRaisesRegex(ValueError, "pair"):
            cf.check_alignment(pair, win, fail, memory)

    def test_replay_matches_direct_autograd(self):
        # Unequal trajectory lengths, shared parameters, both hinge sides and both BC contexts.
        for gamma, drop in [(20, False), (20, True), (-20, False), (-20, True)]:
            with self.subTest(gamma=gamma, drop=drop):
                p = torch.tensor([0.2, 0.5], dtype=torch.float64, requires_grad=True)
                obj = cf.Objective(beta=0.3, lambda_dpo=0.4, lambda_ct=0.7, gamma=gamma)
                offsets = dict(chosen=0.5, rejected=-0.4, random=-0.3, empty=0.7)
                ref = (-9.3, -3.2)

                def nll(k):
                    return (p + offsets[k]).square()

                def replay(k, *, backward, w_motor=0, w_think=0, loss_scale=1):
                    act, txt = nll(k)
                    if backward:
                        (loss_scale * (w_motor * act + w_think * txt)).backward()
                    return dict(act_nll=act.item(), text_nll=txt.item(),
                                n_act=5, n_text=7 if k == "rejected" else 3)

                stats = cf.backward_pair(replay, ref, obj, drop=drop, scale=0.25)
                chosen, rejected, rand = [-sum(nll(k) * torch.tensor([5, n]))
                                          for k, n in [("chosen", 3), ("rejected", 7), ("random", 3)]]
                direct = (nll("empty" if drop else "chosen") * torch.tensor([1, .25])).sum()
                direct -= .4 * torch.nn.functional.logsigmoid(.3 * (chosen - rejected - ref[0] + ref[1]))
                direct += .7 * torch.relu(gamma - chosen + rand)
                self.assertAlmostEqual(stats["loss"], direct.item())
                torch.testing.assert_close(p.grad, torch.autograd.grad(direct / 4, p)[0])

    def test_verification_requires_both_gradients_and_clears_them(self):
        class TinyEngine:
            def __init__(self):
                self.vars = [torch.nn.Parameter(torch.ones(1)) for _ in range(2)]
                self.use_encoder = True

            def groups(self):
                return [dict(params=[p]) for p in self.vars]

            def prepare(self, pair, rand):
                def run(k, *, backward, w_motor=0, w_think=0, loss_scale=1):
                    lora, encoder = self.vars
                    act = lora + (encoder if self.use_encoder else 0)
                    if backward:
                        (loss_scale * w_motor * act).backward()
                    return dict(act_nll=act.item(), text_nll=0., n_act=5, n_text=1)
                return run

        engine = TinyEngine()
        result = cf.verify(engine, pairs(), cf.Objective())
        self.assertGreater(result["norms"]["encoder"], 0)
        self.assertTrue(all(p.grad is None for p in engine.vars))
        engine.use_encoder = False
        with self.assertRaisesRegex(RuntimeError, "encoder"):
            cf.verify(engine, pairs(), cf.Objective())

    def test_score_replay_mismatch_fails_closed(self):
        def inconsistent(k, *, backward, **kwargs):
            return dict(act_nll=1 + backward, text_nll=.1, n_act=5, n_text=3)
        with self.assertRaisesRegex(RuntimeError, "Non-reproducible"):
            cf.backward_pair(inconsistent, None, cf.Objective())


if __name__ == "__main__":
    unittest.main()
