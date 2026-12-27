"""CPU tests for the Phase A.2 data split, gradient replay and verification gate."""
from __future__ import annotations

from itertools import product
import json
import math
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


MODES = ("motor_mean", "weighted_mean")


def branch_means():
    return dict(chosen=dict(act_nll=.95, text_nll=.32, n_act=1721, n_text=225),
                rejected=dict(act_nll=.97, text_nll=.28, n_act=802, n_text=118),
                random=dict(act_nll=.955, text_nll=.32, n_act=1721, n_text=225))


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

    def test_score_gradients_central_difference(self):
        # Probe each branch/channel on both sides of the CT hinge, away from the kink.
        eps = 1e-6
        for mode, drop, active in product(MODES, (False, True), (False, True)):
            with self.subTest(mode=mode, drop=drop, active=active):
                obj = cf.Objective(score_mode=mode, w_motor=.8, w_think=.3)
                s = branch_means()
                if drop:
                    s["empty"] = dict(s["chosen"], act_nll=.99)
                if not active:
                    s["random"]["act_nll"] = 1.
                ref = (-.96, -.96)
                weights, report = cf.score_gradients(s, ref, obj)
                self.assertEqual(report["ct"] > 0, active)
                self.assertEqual(report["grad_channels"], ["act_nll", "text_nll"])
                errors = []
                for branch in s:
                    for i, key in enumerate(report["grad_channels"]):
                        x = s[branch][key]
                        losses = []
                        for dx in (eps, -eps):
                            perturbed = {**s, branch: {**s[branch], key: x + dx}}
                            losses.append(cf.score_gradients(perturbed, ref, obj)[1]["loss"])
                        fd = (losses[0] - losses[1]) / (2 * eps)
                        errors.append(abs(weights[branch][i] - fd))
                        self.assertAlmostEqual(weights[branch][i],
                                               sum(g[branch][i] for g in report["grad_weights"].values()))
                print(f"{mode} drop={drop} active={active} max_abs_fd_error={max(errors):.3g}")
                self.assertLess(max(errors), 1e-8)

    def test_lengths_and_auditable_reference(self):
        s = branch_means()
        for mode in MODES:
            with self.subTest(mode=mode):
                obj = cf.Objective(score_mode=mode, w_motor=.8, w_think=.3)
                record = json.loads(json.dumps(cf.reference_record(s, obj), allow_nan=False))
                self.assertEqual(record["score_mode"], mode)
                for k in ("chosen", "rejected"):
                    expected = -s[k]["act_nll"] if mode == "motor_mean" else -(
                        .8 * s[k]["act_nll"] + .3 * s[k]["text_nll"])
                    self.assertEqual(record[k], dict(s[k], score=expected))
                weights, report = cf.score_gradients(s, record, obj)
                self.assertEqual(report["preference"], 0.)
                for count in ("n_act", "n_text"):
                    changed = {k: {**v, count: (i + 1) * 31} for i, (k, v) in enumerate(s.items())}
                    other, metrics = cf.score_gradients(changed, record, obj)
                    self.assertEqual(other, weights)
                    self.assertNotEqual(report["counts"], metrics["counts"])
                    for key in ("loss", "logp", "preference", "memory_gap", "grad_weights"):
                        self.assertEqual(metrics[key], report[key])

    def test_reject_mismatched_reference(self):
        s = branch_means()
        record = cf.reference_record(s, cf.Objective(score_mode="weighted_mean"))
        for obj in (cf.Objective(), cf.Objective(score_mode="weighted_mean", w_think=.5)):
            with self.assertRaisesRegex(ValueError, "score definitions differ"):
                cf.score_gradients(s, record, obj)

    def test_default_gradient_scale(self):
        obj = cf.Objective()
        self.assertEqual(obj.score_mode, "motor_mean")
        self.assertEqual(obj.gamma, .015)
        for delta in (-.05, -.005, 0., .005, .05):
            s = branch_means()
            s["rejected"].update(act_nll=.95 + delta, text_nll=5.)
            weights, report = cf.score_gradients(s, (-.95, -.95), obj)
            g = report["grad_weights"]
            print(f"preference={delta:+.3f} (act_nll, text_nll) {g}")
            self.assertAlmostEqual(report["preference"], delta)
            self.assertAlmostEqual(report["memory_gap"], .005)
            self.assertEqual(g["fbc"]["chosen"], [1., .25])
            dpo = g["dpo"]["chosen"][0]
            self.assertAlmostEqual(dpo, .8 / (1 + math.exp(20 * delta)))
            self.assertTrue(.2 < dpo < .6)
            self.assertEqual(g["dpo"]["chosen"][1], 0.)
            self.assertEqual(g["dpo"]["rejected"], [-dpo, 0.])
            self.assertEqual(g["ct"]["chosen"], [.2, 0.])
            self.assertEqual(g["ct"]["random"], [-.2, 0.])
            self.assertLess(weights["chosen"][0], 2.)
        s["random"]["act_nll"] = .97
        _, report = cf.score_gradients(s, (-.95, -.95), obj)
        self.assertEqual(report["ct"], 0.)
        self.assertTrue(all(w == [0., 0.] for w in report["grad_weights"]["ct"].values()))

    def test_dropout_only_moves_bc(self):
        for mode in MODES:
            obj = cf.Objective(score_mode=mode)
            s = branch_means()
            ref = (-.95, -.95)
            before = cf.score_gradients(s, ref, obj)[1]["grad_weights"]
            s["empty"] = dict(s["chosen"], act_nll=.99, text_nll=1.2)
            after = cf.score_gradients(s, ref, obj)[1]["grad_weights"]
            print(f"{mode} drop=True (act_nll, text_nll) {after}")
            self.assertEqual(after["fbc"]["chosen"], [0., 0.])
            self.assertEqual(after["fbc"]["empty"], before["fbc"]["chosen"])
            for part in ("dpo", "ct"):
                self.assertEqual(after[part], dict(before[part], empty=[0., 0.]))

    def test_replay_matches_direct_autograd(self):
        # Unequal trajectory lengths, shared parameters, both hinge sides and both BC contexts.
        for mode, random_offset, drop in product(MODES, (-.3, .9), (False, True)):
            with self.subTest(mode=mode, random_offset=random_offset, drop=drop):
                p = torch.tensor([0.2, 0.5], dtype=torch.float64, requires_grad=True)
                obj = cf.Objective(beta=0.3, lambda_dpo=0.4, lambda_ct=0.7, score_mode=mode)
                offsets = dict(chosen=0.5, rejected=-0.4, random=random_offset, empty=0.7)
                ref = (-.5, -.1)

                def nll(k):
                    return (p + offsets[k]).square()

                def replay(k, *, backward, w_motor=0, w_think=0, loss_scale=1):
                    act, txt = nll(k)
                    if backward:
                        (loss_scale * (w_motor * act + w_think * txt)).backward()
                    return dict(act_nll=act.item(), text_nll=txt.item(),
                                n_act=5 if k == "rejected" else 15, n_text=7 if k == "rejected" else 3)

                stats = cf.backward_pair(replay, ref, obj, drop=drop, scale=0.25)
                coeff = torch.tensor([1., .25 if mode == "weighted_mean" else 0.])
                chosen, rejected, rand = [-(nll(k) * coeff).sum() for k in ("chosen", "rejected", "random")]
                direct = (nll("empty" if drop else "chosen") * torch.tensor([1, .25])).sum()
                direct -= .4 * torch.nn.functional.logsigmoid(.3 * (chosen - rejected - ref[0] + ref[1]))
                direct += .7 * torch.relu(obj.gamma - chosen + rand)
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
        for mode, mismatch in product(MODES, (dict(act_nll=.951), dict(text_nll=.33),
                                              dict(act_nll=.96, text_nll=.28),
                                              dict(n_act=23), dict(n_text=19))):
            with self.subTest(mode=mode, mismatch=mismatch):
                def inconsistent(k, *, backward, **kwargs):
                    row = branch_means()[k]
                    return dict(row, **mismatch) if backward else row

                with self.assertRaisesRegex(RuntimeError, "Non-reproducible chosen"):
                    cf.backward_pair(inconsistent, None, cf.Objective(score_mode=mode))

    def test_no_action_mean_fails_closed(self):
        s = branch_means()
        s["rejected"].update(n_act=0, act_nll=0.)
        with self.assertRaisesRegex(ValueError, "token counts"):
            cf.score_gradients(s, (-.95, -.95), cf.Objective())


if __name__ == "__main__":
    unittest.main()
