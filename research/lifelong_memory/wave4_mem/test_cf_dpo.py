"""CPU tests for the Phase A.2 data split, gradient replay and verification gate."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from itertools import product
import json
import math
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from . import cf_dpo as cf
from . import wave4_1_1 as w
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
        plan = make_plan(data)
        self.assertEqual(plan, make_plan(data))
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


def make_plan(data, seed=42, neg=43, mask=44):
    return cf.epoch_plan(data, random.Random(seed), negative_rng=random.Random(neg),
                         dropout_rng=random.Random(mask))


def split_stats(distinct=True):
    def row(fsq, route, init, n):
        return dict(fsq_nll=fsq, route_nll=route, text_nll=.315, fsq_init_nll=init,
                    n_fsq=5*n, n_route=n+2, n_text=25, n_fsq_init=5, eligible_init=distinct,
                    act_nll=(fsq*5*n + route*(n+2))/(5*n+2), n_act=5*n+2)

    return dict(chosen=row(.95, .08, .62, 31), rejected=row(.98, .06, .66, 16),
                random=row(.955, .12, .65, 31))


class TestCleanStart(unittest.TestCase):
    def setUp(self):
        self.args, self.obj = cf.parse_args(["train", "--init-mode", "clean_memless"])

    def test_defaults_and_clean_adapter(self):
        self.assertEqual(self.args.model, "w411_memless_fail")
        self.assertEqual(self.obj.score_mode, "fsq_mean")
        self.assertEqual(self.args.dropout, .2)
        self.assertEqual(self.args.init_out_scale, .02)
        self.assertGreater(self.obj.lambda_dpo_init, 0)
        self.assertEqual(cf.parse_args(["train", "--model", self.args.model])[1], self.obj)
        self.assertEqual(cf.parse_args(["train"])[1], replace(cf.Objective(), bc_mode="motor"))
        state = {str(i): torch.ones(1) for i in range(304)}
        model = torch.nn.Linear(2, 2)
        model.get_input_embeddings = Mock(return_value=torch.nn.Embedding(1, 2))
        policy = SimpleNamespace(hidden_size=32)
        with (patch.object(cf, "adapter_state", return_value=state) as read,
              patch.object(w, "load_trainable_ora", return_value=(model, policy, None)),
              patch("peft.get_peft_model_state_dict", return_value=state),
              patch("peft.set_peft_model_state_dict") as assign,
              patch("research.lifelong_memory.wave4_mem.cf_encoder_audit.audit_encoder", return_value={}),
              patch("torch.load", side_effect=AssertionError("must not load an encoder"))):
            engine = cf.W411Replay(self.args)
        self.assertEqual(read.call_args.args[0], w.ROOT / "checkpoints" / self.args.model / "final")
        assign.assert_called_once_with(model, state)
        self.assertEqual(engine.encoder.k_lat, 32)
        self.assertGreater(list(engine.groups())[1]["lr"], 0.)
        self.assertEqual(w.W411_RUNS[self.args.model]["enc_lr"], 0.)

    def test_fresh_encoder_rng_and_norm(self):
        before = torch.get_rng_state()
        enc = cf.fresh_encoder(42, .02, hidden_size=32)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        other = cf.fresh_encoder(42, .05, hidden_size=32)
        self.assertTrue(torch.equal(enc.queries, other.queries))
        self.assertFalse(torch.equal(enc.queries, cf.fresh_encoder(41, .02, 32).queries))
        rich = dict(vis_views=torch.zeros(16, 6, 32), vis_delta=torch.zeros(16, 32),
                    state_norm=torch.zeros(16, 20), state_delta=torch.zeros(16, 20),
                    meta=torch.zeros(16, 4), cot_segs=torch.zeros(3, 32), task_emb=torch.zeros(1, 32),
                    act_slots=torch.zeros(16, 5, dtype=torch.long))
        for e, scale in [(enc, .02), (other, .05)]:
            with torch.no_grad():
                z = e(rich, torch.nn.Embedding(1, 32))
            self.assertEqual(z.shape, (1, 32, 32))
            torch.testing.assert_close(z.norm(dim=-1), torch.full((1, 32), 32**.5*.02*math.tanh(scale)))
        with self.assertRaises(ValueError):
            cf.fresh_encoder(42, 0.)

    def test_rng_streams(self):
        data = pairs()
        def by_scene(plan):
            return {p.seed: (f["seed"], mask) for p, f, mask in plan}
        one = make_plan(data)
        self.assertNotEqual(one, make_plan(data, seed=100))
        self.assertEqual(by_scene(one), by_scene(make_plan(data, seed=100)))
        self.assertNotEqual(by_scene(one), by_scene(make_plan(data, neg=900)))
        for a, b in zip(one, make_plan(data, neg=900), strict=True):
            self.assertEqual((a[0], a[2]), (b[0], b[2]))
        for a, b in zip(one, make_plan(data, mask=900), strict=True):
            self.assertEqual(a[:2], b[:2])
        rng = random.Random(1)
        with self.assertRaisesRegex(ValueError, "independent"):
            cf.epoch_plan(data, rng, negative_rng=rng, dropout_rng=random.Random(2))

    def test_init_mask_and_first_divergence(self):
        def make(opening, x, y):
            return dict(prompt="task", obs_by_chunk={1: b"scene"}, turns=[
                dict(chunk_idx=1, kind="text", generated=[1, opening]),
                dict(chunk_idx=1, kind="action", generated=[x]*5),
                dict(chunk_idx=2, kind="action", generated=[y]*5)])
        a = make(3, 4, 5)
        self.assertEqual(cf.initial_pair(a, make(3, 4, 8))["first_diff_chunk"], 2)
        self.assertFalse(cf.initial_pair(a, a)["eligible_init"])
        self.assertFalse(cf.initial_pair(a, make(2, 1, 1))["eligible_init"])
        self.assertTrue(cf.initial_pair(a, make(3, 1, 1))["eligible_init"])
        with self.assertRaisesRegex(ValueError, "observation"):
            cf.initial_pair(a, dict(a, obs_by_chunk={1: b"changed"}))

    def test_same_prefix_own_autoregressive_slots(self):
        a = dict(kind="action", chunk_idx=1, n_input=2, targets=[1, 2, 3, 4, 5, 6],
                 full_ids=torch.tensor([8, 9, 1, 2, 3, 4, 5]), vis_feats=object(), obs_pos=object())
        b = dict(a, targets=[1, 2, 3, 7, 0, 6], vis_feats=object(), obs_pos=object())
        opening = dict(kind="text")
        out = cf.share_initial_context([opening, a], [dict(opening), b, "later"])
        self.assertIs(out[0], opening)
        self.assertIs(out[1]["obs_pos"], a["obs_pos"])
        self.assertIs(out[1]["vis_feats"], a["vis_feats"])
        self.assertEqual(out[1]["full_ids"].tolist(), [8, 9, 1, 2, 3, 7, 0])
        self.assertEqual(out[2], "later")
        self.assertEqual(a["full_ids"].tolist(), [8, 9, 1, 2, 3, 4, 5])

    def test_fsq_gradient_finite_differences(self):
        # Central differences on the independent means, including the overlapping
        # first-action readout. Scale the step to keep roundoff below 1e-10.
        errors = []
        for drop, hinge in product((False, True), repeat=2):
            rows = split_stats()
            if drop:
                rows["empty"] = dict(rows["chosen"], fsq_nll=.91)
            if not hinge:
                rows["random"]["fsq_nll"] = .99
            ref = cf.reference_record(rows, self.obj)
            rows["chosen"]["fsq_nll"] -= .004
            rows["rejected"]["fsq_init_nll"] += .12
            weights, report = cf.score_gradients(rows, ref, self.obj)
            self.assertEqual(report["ct"] > 0, hinge)
            g = report["grad_weights"]
            self.assertEqual(g["fbc"]["empty" if drop else "chosen"], [1., 1., .25, 0.])
            self.assertEqual(report["preference_init"], rows["rejected"]["fsq_init_nll"] - .66)
            for name, coeff in weights.items():
                for term in ("ct", "dpo_traj", "dpo_init"):
                    self.assertEqual(g[term][name][1:3], [0., 0.])
                for i, key in enumerate(cf.CHANNELS):
                    val, eps = rows[name][key], 5e-6
                    def loss(h):
                        perturbed = dict(rows, **{name: dict(rows[name], **{key: val + h})})
                        return cf.score_gradients(perturbed, ref, self.obj)[1]["loss"]
                    errors.append(abs(coeff[i] - (loss(eps) - loss(-eps))/(2*eps)))
        print("fsq_mean max_abs_fd_error", max(errors), "weights", g)
        self.assertLess(max(errors), 1e-10)

    def test_init_term_is_independent_and_masked(self):
        for distinct in (True, False):
            rows = split_stats(distinct)
            if not distinct:
                rows["rejected"]["fsq_init_nll"] = rows["chosen"]["fsq_init_nll"]
            ref = cf.reference_record(rows, self.obj)
            obj = replace(self.obj, lambda_dpo=0., lambda_ct=0.)
            weights, m = cf.score_gradients(rows, ref, obj)
            self.assertEqual(m["init_active"], distinct)
            self.assertAlmostEqual(m["dpo_init"], math.log(2) if distinct else 0.)
            self.assertAlmostEqual(weights["chosen"][3], .02 if distinct else 0.)
            self.assertAlmostEqual(weights["rejected"][3], -.02 if distinct else 0.)
            self.assertEqual(weights["rejected"][:3], [0., 0., 0.])
            self.assertEqual(weights["random"], [0.]*4)
            baseline = replace(obj, lambda_dpo_init=0)
            self.assertAlmostEqual(cf.score_gradients(rows, ref, baseline)[1]["loss"], m["fbc"])
            self.assertAlmostEqual(m["loss"], m["fbc"] + .02*m["dpo_init"])
            rows["rejected"]["eligible_init"] = not distinct
            with self.assertRaisesRegex(ValueError, "mask"):
                cf.score_gradients(rows, ref, obj)

    def test_replay_checks_each_split_channel(self):
        for field in (*cf.CHANNELS, *cf.COUNTS, "eligible_init"):
            def run(k, *, backward, **kwargs):
                row = split_stats()[k]
                if backward:
                    row[field] += 1
                return row
            with self.assertRaisesRegex(RuntimeError, "Non-reproducible chosen"):
                cf.backward_pair(run, None, self.obj)

    def test_split_chain_rule_including_overlapping_first_chunk(self):
        p = torch.tensor([.02, .08, .15], dtype=torch.float64, requires_grad=True)
        base = split_stats()
        base["empty"] = dict(base["chosen"])

        def means(k):
            sign = -1 if k == "rejected" else 1
            init = (p[0] + sign * .6).square()
            fsq = (init + 15 * (p[1] + base[k]["fsq_nll"]).square()) / 16
            return torch.stack([fsq, p[1].square(), p[2].square(), init])

        def run(k, *, backward, loss_scale=1., **kw):
            x = means(k)
            if backward:
                coeff = [kw[key] for key in ("w_fsq", "w_route", "w_think", "w_init")]
                (x @ x.new_tensor(coeff) * loss_scale).backward()
            return dict(base[k], **dict(zip(cf.CHANNELS, x.detach().tolist(), strict=True)))

        ref = cf.reference_record(base, self.obj)
        report = cf.backward_pair(run, ref, self.obj, drop=True, scale=.25)
        c, r, m, e = [means(k) for k in base]
        traj = r[0] - c[0] - ref["chosen"]["score"] + ref["rejected"]["score"]
        init = r[3] - c[3] - ref["chosen"]["init_score"] + ref["rejected"]["init_score"]
        direct = e[0] + e[1] + .25*e[2] + .2*torch.relu(.015 + c[0] - m[0])
        direct += .04*torch.nn.functional.softplus(-20*traj) + .02*torch.nn.functional.softplus(-2*init)
        self.assertAlmostEqual(report["loss"], direct.item())
        torch.testing.assert_close(p.grad, torch.autograd.grad(.25 * direct, p)[0], atol=1e-12, rtol=1e-12)

    def test_clean_manifest_frozen_refs_and_epoch_hook(self):
        # A one-parameter CPU fixture exercises the training loop's artifact contract.
        param = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        data = pairs()[:2]
        for pair in data:
            for entry in (pair.win, pair.fail):
                entry["traj_dir"] = f"{pair.seed}-{entry['policy_seed']}"
        args = self.args
        args.epochs = 2
        engine = SimpleNamespace(cfg=dict(rep="latent", k_lat=32, grad_accum=1),
                                 groups=lambda: [dict(params=[param], lr=1e-3)],
                                 encoder=True, initial_geometry={"n_train": 25})

        def prepare(pair, other=None):
            def run(k, *, backward, loss_scale=1, **kw):
                r = split_stats()[k]
                if backward:
                    (param * kw["w_fsq"] * loss_scale).backward()
                return dict(r, fsq_nll=r["fsq_nll"] + param.detach().item())
            return run

        def save(folder):
            folder.mkdir()
            torch.save(dict(p=param.detach()), folder / "rich_encoder.pt")

        def audit(folder, epoch):
            self.assertTrue((folder / f"epoch_{epoch}/rich_encoder.pt").exists())
            return dict(epoch=epoch)

        engine.prepare, engine.save = prepare, save
        engine.reference = lambda p, obj: cf.reference_record(split_stats(), obj)
        with (tempfile.TemporaryDirectory() as tmp, patch.object(w, "ROOT", Path(tmp)),
              patch.object(cf, "audit_pairs", return_value=dict(n_distinct_init=2, n_eligible_init=2)),
              patch("research.lifelong_memory.wave4_mem.cf_encoder_audit.append_epoch", side_effect=audit) as hook,
              patch("subprocess.check_output", return_value="sha")):
            cf.train(engine, data, self.obj, args, {})
            self.assertEqual(hook.call_count, 2)
            out = Path(tmp) / "checkpoints" / f"cf_dpo_{args.model}_{args.run_id}"
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["n_distinct_init"], 2)
            self.assertEqual(manifest["regularizers"], [])
            self.assertEqual(manifest["eval"]["k_lat"], 32)
            refs = json.loads((out / "reference.json").read_text())
            self.assertEqual(refs["1000"]["chosen"]["init_score"], -.62)
            self.assertEqual(len((out / "updates.jsonl").read_text().splitlines()), 4)
            self.assertTrue((out / "final/rich_encoder.pt").exists())
            with self.assertRaises(FileExistsError):
                cf.train(engine, data, self.obj, args, {})

    def test_legacy_scores_and_length_invariance(self):
        rows = split_stats()
        for mode in (*MODES, "fsq_mean"):
            obj = replace(self.obj, score_mode=mode)
            ref = cf.reference_record(rows, obj)
            weights, metrics = cf.score_gradients(rows, ref, obj)
            for key in rows:
                self.assertAlmostEqual(metrics["logp"][key], cf.logp(rows[key], obj))
            longer = {k: dict(v, **{n: v[n]*3 for n in ("n_fsq", "n_route", "n_act", "n_text")})
                      for k, v in rows.items()}
            other, m = cf.score_gradients(longer, ref, obj)
            self.assertAlmostEqual(m["loss"], metrics["loss"])
            for key in rows:
                torch.testing.assert_close(torch.tensor(other[key]), torch.tensor(weights[key]))

    def test_original_motor_recipe_on_split_inputs(self):
        for mode in MODES:
            _, obj = cf.parse_args(["train", "--score-mode", mode, "--w-motor", ".75"])
            rows = split_stats()
            old = {name: {k: r[k] for k in ("act_nll", "text_nll", "n_act", "n_text")}
                   for name, r in rows.items()}
            ref = cf.reference_record(old, obj)
            legacy, before = cf.score_gradients(old, ref, obj)
            split, after = cf.score_gradients(rows, ref, obj)
            self.assertAlmostEqual(after["loss"], before["loss"])
            for k, (a, t) in legacy.items():
                nf, nr, na = (rows[k][c] for c in ("n_fsq", "n_route", "n_act"))
                self.assertAlmostEqual(split[k][0], a * nf / na)
                self.assertAlmostEqual(split[k][1], a * nr / na)
                self.assertAlmostEqual(split[k][2], t)


class TestSplitReplay(unittest.TestCase):
    def setUp(self):
        self.route = torch.tensor([1, 7, 8, 9])
        self.slots = [torch.tensor([8 + 2*i, 9 + 2*i]) for i in range(5)]
        self.proto = SimpleNamespace(text_vocabulary_size=6, done_token_id=7, think_token_id=1,
                                     route=SimpleNamespace(allowed_token_ids=self.route.tolist()),
                                     action_schedule=[s.tolist() for s in self.slots])
        self.act = dict(kind="action", forced_opening=False, chunk_idx=1,
                        targets=[8, 11, 12, 15, 16, 2, 3, 18])
        self.model = SimpleNamespace(get_base_model=lambda: SimpleNamespace(lm_head=torch.nn.Identity()))

    def nll(self, h, pt):
        return cf.turn_nll(self.model, h, pt, self.proto, self.route, self.slots, 5)

    def test_factorization_and_support(self):
        h = torch.linspace(-.8, .9, 8*19).reshape(8, 19).requires_grad_()
        (fsq, route, text), counts = self.nll(h, self.act)
        self.assertEqual(counts, (5, 1, 0))
        self.assertEqual(text, 0)
        old = w._legal_turn_nll(self.model, h, self.act, self.proto, self.route, self.slots, 5)
        self.assertEqual(old[3], 5)
        torch.testing.assert_close(fsq + route, old[2])
        grad, = torch.autograd.grad(fsq, h, retain_graph=True)
        self.assertEqual(grad[0, [1, 7]].abs().sum(), 0)
        self.assertEqual(grad[5:].abs().sum(), 0)
        self.assertTrue(all(grad[i, t] < 0 for i,t in enumerate(self.act["targets"][:5])))
        # Act family mass changes, P(slot 1 | Act) must not.
        shifted = h.detach().clone()
        shifted[0, self.slots[0]] += 1.
        (again, new_route, _), _ = self.nll(shifted, self.act)
        torch.testing.assert_close(again, fsq)
        self.assertLess(new_route.item(), route.item())
        self.assertGreater(torch.autograd.grad(route, h)[0][0, 1], 0)

    def test_forced_opening_text_done_and_truncation(self):
        for kind, forced, targets, expected in [
                ("text", True, [1, 4, 2, 3, 18], (0, 0, 2)),
                ("text", False, [1, 4, 2, 3, 18], (0, 1, 2)),
                ("truncated", False, [1, 4, 3], (0, 1, 2)),
                ("done", False, [7], (0, 1, 0)),
                ("done", False, [1, 7], (0, 1, 1))]:
            h = torch.zeros(len(targets), 19, requires_grad=True)
            pt = dict(kind=kind, forced_opening=forced, targets=targets)
            (fsq, route, text), counts = self.nll(h, pt)
            self.assertEqual(counts, expected)
            self.assertEqual(fsq, 0.)
            self.assertAlmostEqual(route.item(), expected[1]*math.log(4), places=6)
            self.assertAlmostEqual(text.item(), expected[2]*math.log(6), places=6)

    def test_window_replay_gradients_and_initial_readout(self):
        # Real checkpointed turns and legal supports, with a small CPU logits
        # table replacing the LM. A late FSQ token must never see w_init.
        class Session:
            def __init__(self, *args):
                self._route, self._slots = self_route, self_slots
                self.cache = SimpleNamespace(layers=[])
                self.device = torch.device("cpu")
                self._kv = []

            async def open(self):
                pass

            async def close(self):
                pass

        self_route, self_slots = self.route, self.slots
        policy = SimpleNamespace(protocol=self.proto, terminal_id=18, terminal_b_id=5)
        turns = [dict(kind="text", forced_opening=True, targets=[1, 4, 2, 3, 18], chunk_idx=1),
                 self.act, dict(self.act, chunk_idx=2)]
        param = torch.linspace(-1., 1., 3*8*19).reshape(3, 8, 19).requires_grad_()
        def forward(model, cursor, pt):
            return param[turns.index(pt)].sin()

        def call(backward, **kw):
            return cf.replay_episode(self.model, policy, None, turns, window_turns=2,
                                     backward=backward, eligible_init=True, **kw)

        with (patch("research.ora_sim.hf_session.HFSession", Session),
              patch.object(w, "_fork", lambda src, **kw: src),
              patch.object(w, "_private_writes", lambda br: nullcontext()),
              patch.object(w, "_forward_turn", forward)):
            stats = call(False)
            self.assertEqual([stats[k] for k in cf.COUNTS], [10, 2, 2, 5])
            self.assertEqual(stats["n_act"], 10)
            again = call(True, w_fsq=.8, w_route=.3, w_think=.25, w_init=-.2, loss_scale=.5)
            self.assertEqual(stats, again)
            (_, _, t), _ = self.nll(param[0].sin(), turns[0])
            (f1, r1, _), _ = self.nll(param[1].sin(), turns[1])
            (f2, r2, _), _ = self.nll(param[2].sin(), turns[2])
            direct = .5 * (.8*(f1+f2)/10 + .3*(r1+r2)/2 + .25*t/2 - .2*f1/5)
            torch.testing.assert_close(param.grad, torch.autograd.grad(direct, param)[0])
            param.grad = None
            call(True, w_init=1.)
            self.assertEqual(param.grad[0].abs().sum(), 0)
            self.assertEqual(param.grad[2].abs().sum(), 0)
            self.assertGreater(param.grad[1].abs().sum(), 0)

    def test_cpu_hybrid_cache_and_late_reattachment(self):
        # Keep all 24 recurrent / 8 full-attention layers but shrink the
        # hidden dimension. Use native CPU reference kernels, no serving GPU.
        from research.ora_followup.rl_native.timing import kernels
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qm

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = qm.Qwen3_5TextConfig(
                    vocab_size=32, hidden_size=32, intermediate_size=64,
                    num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                    linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
                    linear_num_value_heads=4, rope_parameters=dict(
                        rope_type="default", rope_theta=10000., partial_rotary_factor=1., mrope_section=[4, 2, 2]))
                self.net = qm.Qwen3_5TextModel(self.config)
                self.model = SimpleNamespace(language_model=self.net)
                self.lm_head = torch.nn.Linear(32, 32, bias=False)

            def get_base_model(self):
                return self

            def get_input_embeddings(self):
                return self.net.embed_tokens

        def turn(i, targets):
            return dict(full_ids=torch.tensor([19, 20] + targets[:-1]), n_input=2,
                        obs_pos=torch.arange(2).expand(3, -1), targets=targets, evicted=i != 0,
                        image_token_id=31, vis_feats=torch.empty(0, 32), forced_opening=i == 0,
                        kind="text" if i == 0 else "action", chunk_idx=max(1, i))

        tokenizer = SimpleNamespace(encode=lambda s, **kw: [19] * (10 if s == w.MEM_HDR_TEXT else 7))
        policy = SimpleNamespace(protocol=self.proto, terminal_id=18, terminal_b_id=5, tokenizer=tokenizer)
        with torch.random.fork_rng(devices=[]), kernels("baseline_eager", False):
            torch.random.default_generator.manual_seed(7)
            model = Model().eval()
            z = torch.nn.Parameter(.02 * torch.randn(1, 32, 32))

            def run(k, **kw):
                turns = [turn(0, [1, 4, 2, 3, 18]),
                         turn(1, [8, 11, 12, 14 if k == "rejected" else 15, 16, 2, 3, 18]),
                         turn(2, [9, 11, 12, 14, 17, 2, 3, 18])]
                ctx = {} if k == "empty" else dict(encoder=lambda rich, emb: z + rich,
                                                   rich_exp=.001 if k == "random" else .0)
                return cf.replay_episode(model, policy, None, turns, window_turns=2,
                                         eligible_init=True, **ctx, **kw)

            _, obj = cf.parse_args(["verify", "--init-mode", "clean_memless"])
            with patch.object(w, "_reattach_mem_kv", wraps=w._reattach_mem_kv) as reattach:
                metrics = cf.backward_pair(run, None, obj, drop=True)
            self.assertGreaterEqual(reattach.call_count, 2)
            self.assertTrue(metrics["init_active"])
            self.assertEqual(metrics["branches"]["chosen"]["n_fsq"], 10)
            for grad in (z.grad, model.lm_head.weight.grad):
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.norm().item(), 0)


if __name__ == "__main__":
    unittest.main()
