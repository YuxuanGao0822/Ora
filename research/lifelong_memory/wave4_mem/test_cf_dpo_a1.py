"""CPU checks for A1's representation objective and CF-DPO integration."""
from __future__ import annotations

from contextlib import redirect_stderr
from dataclasses import replace
import io
import json
import math
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import cf_dpo as cf, cf_dpo_a1 as a1, wave4_1_1 as w
from .test_cf_dpo import split_stats


def shared_slots(residual):
    """Unit slots with balanced, orthogonal batch signs and uniform coordinate variance."""
    signs = torch.tensor([[1 if b & bit else -1 for bit in (1, 2, 4)] for b in range(8)],
                         dtype=torch.float64)
    direction = torch.tensor([1., -1.] * 4, dtype=torch.float64)
    return (math.sqrt(1 - residual) + math.sqrt(residual) * signs[..., None] * direction) / math.sqrt(8)


class TestAntiMath(unittest.TestCase):
    def test_shared_information_has_zero_hinge_and_gradient(self):
        u = shared_slots(.08).requires_grad_()
        loss, stats = a1.anti_loss(u, tau_var=.25, lambda_var=.1, lambda_cov=.05)
        self.assertAlmostEqual(stats["batch_residual_energy"], .08)
        self.assertAlmostEqual(stats["batch_pairwise_cos"], 1 - .08 * 8 / 7)
        self.assertEqual(stats["anti_var"], 0.)
        self.assertLess(stats["anti_cov"], 1e-16)
        self.assertLess(torch.autograd.grad(loss, u)[0].norm().item(), 1e-12)

    def test_five_projected_steps_recover_diversity(self):
        u = shared_slots(.005)
        # Optimize slots directly. Undo the B*K mean to set a per-slot step.
        for step in range(5):
            loss, stats = a1.anti_loss(u.requires_grad_(), tau_var=.25, lambda_var=1., lambda_cov=0.)
            if step == 0:
                self.assertAlmostEqual(stats["batch_residual_energy"], .005)
                self.assertAlmostEqual(stats["anti_var"], .25 - math.sqrt(.005 + 1e-8))
            grad, = torch.autograd.grad(loss, u)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0.)
            with torch.no_grad():
                tangent = grad - (grad * u).sum(dim=-1, keepdim=True) * u
                u = torch.nn.functional.normalize(u - .04 * u.size(0) * u.size(1) * tangent, dim=-1)
                energy = (u - u.mean(0)).square().sum(-1).mean().item()
            self.assertGreater(energy, stats["batch_residual_energy"])
        self.assertGreater(energy, .05)
        self.assertLess(energy, .10)
        self.assertEqual(a1.anti_loss(u, tau_var=.25)[1]["anti_var"], 0.)
        print(f"Toy residual after five projected steps: {energy:.8f}")

    def test_duplicate_slot_cost_excludes_diagonal(self):
        u = shared_slots(.08)[:, [0, 0, 2]]
        _, stats = a1.anti_loss(u, lambda_var=.1, lambda_cov=.05)
        self.assertAlmostEqual(stats["anti_cov"], 1 / 3, places=6)
        self.assertAlmostEqual(stats["anti_loss"], .05 / 3, places=6)

    def test_cov_gradient_central_difference(self):
        def objective(x):
            u = torch.nn.functional.normalize(x, dim=-1)
            return a1.anti_loss(u, lambda_var=0., lambda_cov=1.)[0]

        x = torch.randn(8, 3, 4, generator=torch.Generator().manual_seed(54), dtype=torch.float64)
        grad, = torch.autograd.grad(objective(x.requires_grad_()), x)
        self.assertGreater(grad.norm().item(), 1e-4)
        delta = torch.zeros_like(x)
        errors = []
        with torch.no_grad():
            for i, analytic in enumerate(grad.flatten().tolist()):
                delta.view(-1)[i] = 1e-6
                diff = (objective(x + delta) - objective(x - delta)) / 2e-6
                errors.append(abs(diff.item() - analytic))
                delta.view(-1)[i] = 0.
        self.assertLess(max(errors), 1e-6)
        print(f"Slot correlation gradient maximum absolute error: {max(errors):.3g}")

    def test_exact_collapse_is_finite(self):
        # A perfectly symmetric collapse is stationary for the smoothed variance.
        u = shared_slots(0.).requires_grad_()
        loss, stats = a1.anti_loss(u, tau_var=.25, lambda_var=.1, lambda_cov=.05)
        self.assertAlmostEqual(stats["anti_var"], .25 - 1e-4)
        self.assertAlmostEqual(stats["anti_cov"], 0.)
        self.assertAlmostEqual(loss.item(), .1 * stats["anti_var"])
        self.assertTrue(torch.isfinite(torch.autograd.grad(loss, u)[0]).all())

    def test_energy_concentrated_in_few_coordinates_still_activates_floor(self):
        u = shared_slots(.08)
        u = torch.nn.functional.pad(u, (0, 8))
        _, stats = a1.anti_loss(u)
        self.assertAlmostEqual(stats["batch_residual_energy"], .08)
        self.assertAlmostEqual(stats["anti_var"], .5 * (.25 - 1e-4))
        with self.assertRaises(ValueError):
            a1.anti_loss(u * 0)


def tiny_bank(n=25):
    gen = torch.Generator().manual_seed(751)

    def rand(*dims):
        return torch.randn(*dims, generator=gen)

    return {s: dict(vis_views=rand(16, 6, 24), vis_delta=rand(16, 24), state_norm=rand(16, 20),
                    state_delta=rand(16, 20), meta=rand(16, 4), cot_segs=rand(3, 24),
                    task_emb=rand(1, 24), act_slots=torch.randint(32, (16, 5), generator=gen))
            for s in range(1000, 1000 + n)}


class TestA1(unittest.TestCase):
    def setUp(self):
        self.args, self.obj = a1.parse_args(["train"])
        self.bank = tiny_bank()
        self.pairs = [cf.Pair(dict(seed=s, task_id="task", traj_dir=f"win{s}"),
                              dict(seed=s, task_id="task", traj_dir=f"fail{s}")) for s in self.bank]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(103)
            self.enc = w.RichLatentMemoryFormer(hidden_size=24, d_mem=24, n_heads=4, k_lat=32)
            self.embed = torch.nn.Embedding(32, 24)

    def test_defaults_cli_and_a0_channel_masks(self):
        ref_args, ref_obj = cf.parse_args(["train", "--init-mode", "clean_memless"])
        self.assertEqual(self.obj, replace(ref_obj, lambda_ct=.4))
        for k in ("model", "init_mode", "init_out_scale", "dropout", "seed", "epochs"):
            self.assertEqual(getattr(self.args, k), getattr(ref_args, k))
        custom, obj = a1.parse_args(["verify", "--lambda-ct", ".2", "--lambda-cov", "0",
                                     "--lambda-var", ".05", "--tau-var", ".22"])
        self.assertEqual(obj, ref_obj)
        self.assertEqual((custom.lambda_cov, custom.lambda_var, custom.tau_var), (0., .05, .22))
        for flag, value in (("--tau-var", "nan"), ("--lambda-cov", "-1"), ("--run-id", "../x"),
                            ("--model", "w411_raw_fail"), ("--score-mode", "motor_mean")):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                a1.parse_args(["train", flag, value])
        for distinct in (True, False):
            rows = split_stats(distinct)
            rows["empty"] = dict(rows["chosen"])
            ref = cf.reference_record(rows, self.obj)
            weights, stats = cf.score_gradients(rows, ref, self.obj)
            self.assertEqual(weights["empty"], [1., 1., .25, 0.])
            self.assertEqual(stats["init_active"], distinct)
            self.assertEqual(weights["chosen"][3], .02 if distinct else 0.)
            self.assertAlmostEqual(weights["chosen"][0], .8)
            self.assertAlmostEqual(weights["random"][0], -.4)
            for k in ("chosen", "rejected", "random"):
                self.assertEqual(weights[k][1:3], [0., 0.])

    def test_four_streams_tail_and_train_only(self):
        order, neg, drop = map(random.Random, (42, 43, 44))
        plan = list(a1.batches(self.args, self.pairs, self.bank))
        self.assertEqual(len(plan), 28)
        self.assertEqual(plan, list(a1.batches(self.args, self.pairs[::-1], self.bank)))
        for epoch in range(1, 5):
            expected = cf.epoch_plan(self.pairs, order, .2, negative_rng=neg, dropout_rng=drop)
            self.assertEqual([x for e, batch, _, _ in plan if e == epoch for x in batch], expected)
        for _, batch, seeds, last in plan:
            self.assertEqual(len(batch), 1 if last else 4)
            self.assertEqual(seeds[:len(batch)], [p.seed for p, _, _ in batch])
            self.assertTrue(set(seeds) <= self.bank.keys())
            self.assertEqual((len(seeds), len(set(seeds))), (8, 8))
        for invalid in ([1000, 1000], [1050]):
            with self.assertRaises(ValueError):
                a1.anti_seeds(invalid, self.bank, order)
        with self.assertRaises(ValueError):
            a1.failure_bank([cf.Pair(dict(seed=1050), dict(task_id="task", policy_seed=1))])

    def test_batched_directions_and_gradient_match_singletons(self):
        enc, embed, rows = self.enc, self.embed, list(self.bank.values())[:8]
        actual = a1.unit_features(enc, rows, embed)
        single = torch.cat([enc(m, embed) for m in rows])
        ref = torch.nn.functional.normalize(single, dim=-1)
        torch.testing.assert_close(actual, ref)
        params = [p for p in enc.parameters() if p is not enc.out_scale]
        # A fixed linear readout tests the Jacobian independently of the hinge.
        readout = torch.linspace(-1, 1, actual.numel()).view_as(actual)
        grads = [torch.autograd.grad((u * readout).mean(), params) for u in (actual, ref)]
        for g, expected in zip(*grads, strict=True):
            torch.testing.assert_close(g, expected, rtol=1e-4, atol=1e-7)
        with torch.no_grad():
            enc.out_scale.zero_()
        torch.testing.assert_close(a1.unit_features(enc, rows, embed), actual, atol=0., rtol=0.)

    def test_anti_added_once_no_scale_or_embedding_gradient(self):
        enc, embed, rows = self.enc, self.embed, list(self.bank.values())[:8]
        loss, _ = a1.anti_loss(a1.unit_features(enc, rows, embed))
        params = [p for p in enc.parameters() if p is not enc.out_scale]
        grads = torch.autograd.grad(loss, params)
        enc.out_scale.grad = torch.tensor(.3)
        enc.queries.grad = torch.full_like(enc.queries, .001)
        before = enc.queries.grad.clone()
        metrics = a1.anti_pass(enc, embed, rows, self.args, accumulate=True)
        self.assertGreater(metrics["enc_grad_norm_anti"], 0.)
        self.assertAlmostEqual(metrics["enc_grad_norm_policy"], math.hypot(.3, before.norm().item()), places=6)
        self.assertIsNone(embed.weight.grad)
        self.assertAlmostEqual(enc.out_scale.grad.item(), .3)
        for p, g in zip(params, grads, strict=True):
            torch.testing.assert_close(p.grad, g + before if p is enc.queries else g)
        enc.zero_grad(set_to_none=True)
        with torch.no_grad():
            enc.out_scale.fill_(-.5)
        other = a1.anti_pass(enc, embed, rows, self.args, accumulate=True)
        self.assertIsNone(enc.out_scale.grad)
        self.assertEqual(metrics["enc_grad_norm_anti"], other["enc_grad_norm_anti"])
        self.assertEqual(metrics["anti_loss"], other["anti_loss"])

    def test_gate_and_training_contract(self):
        # Exercise real CF score gradients, replay, regularizer and AdamW on a
        # tiny encoder. Replace only the policy rollout and artifact I/O.
        lora = torch.nn.Parameter(torch.zeros(()))
        enc = self.enc
        initial = {k: v.clone() for k, v in enc.state_dict().items()}
        refs = []
        engine = SimpleNamespace(
            clean=True, encoder=enc, initial_geometry={}, cfg=dict(grad_accum=4, rep="latent", k_lat=32),
            model=SimpleNamespace(get_input_embeddings=lambda: self.embed),
            groups=lambda: [dict(params=[lora], lr=1e-4), dict(params=list(enc.parameters()), lr=1e-4)])

        def prepare(pair, other):
            def run(k, *, backward, initial_only=False, loss_scale=1., **kw):
                row = split_stats()[k if k != "empty" else "chosen"]
                value = lora if k == "empty" else lora + enc.out_scale
                if backward:
                    (value * kw["w_fsq"] * loss_scale).backward()
                return dict(row, fsq_nll=row["fsq_nll"] + value.detach().item())
            return run

        def reference(p, obj):
            self.assertEqual(lora.item(), 0.)
            refs.append(p.seed)
            return cf.reference_record(split_stats(), obj)

        def save(path):
            path.mkdir()
            torch.save(enc.state_dict(), path / "rich_encoder.pt")

        engine.prepare, engine.reference, engine.save = prepare, reference, save
        args, obj = self.args, self.obj
        args.epochs = 1
        with (patch.object(cf, "checked_pair", return_value=({}, {})),
              patch.object(cf, "initial_pair", return_value=dict(eligible_init=True))):
            gate = a1.verify(engine, self.pairs, obj, args, self.bank)
        self.assertGreater(gate["enc_grad_norm_anti"], 0.)
        self.assertTrue(gate["init_active"])
        self.assertTrue(all(p.grad is None for p in [lora, *enc.parameters()]))
        for key, value in enc.state_dict().items():
            torch.testing.assert_close(value, initial[key], rtol=0., atol=0.)
        with (tempfile.TemporaryDirectory() as tmp, patch.object(w, "ROOT", Path(tmp)),
              patch.object(w.native, "log"), patch.object(cf, "audit_pairs",
                  return_value=dict(n_distinct_init=25, n_eligible_init=25)),
              patch.object(a1.cf_encoder_audit, "append_epoch", return_value={}) as hook,
              patch.object(a1, "unit_features", wraps=a1.unit_features) as forward,
              patch("subprocess.check_output", return_value="sha")):
            a1.train(engine, self.pairs, obj, args, gate, self.bank)
            out = Path(tmp) / "checkpoints" / "cf_dpo_a1_w411_memless_fail_a1_fsq_mean"
            hook.assert_called_once_with(out, 1)
            self.assertEqual(forward.call_count, 7)
            self.assertTrue(all(len(c.args[1]) == 8 for c in forward.call_args_list))
            self.assertEqual(refs, list(self.bank))
            self.assertEqual(len(w.native.read(out / "reference.json")), 25)
            self.assertEqual(w.native.read(out / "train_summary.json")["opt_steps"], 7)
            self.assertTrue((out / "epoch_1/rich_encoder.pt").is_file())
            self.assertTrue((out / "final/rich_encoder.pt").is_file())
            rows = [json.loads(s) for s in (out / "updates.jsonl").read_text().splitlines()]
            self.assertEqual([len(r["pairs"]) for r in rows], [4] * 6 + [1])
            self.assertEqual(sum(p["empty_bc"] for r in rows for p in r["pairs"]), 5)
            for r in rows:
                self.assertEqual(len(set(r["anti_seeds"])), 8)
                self.assertAlmostEqual(r["loss"], r["policy_loss"] + r["anti_loss"])
                self.assertAlmostEqual(r["anti_loss"], args.lambda_var * r["anti_var"]
                                       + args.lambda_cov * r["anti_cov"])
                self.assertGreater(r["enc_grad_norm_anti"], 0.)
                self.assertEqual(r["enc_grad_norm_policy_features"], 0.)
                self.assertGreater(r["batch_residual_energy"], 0.)
                self.assertLess(r["batch_pairwise_cos"], 1.)
            with self.assertRaises(FileExistsError):
                a1.train(engine, self.pairs, obj, args, gate, self.bank)

    def test_real_train_bank_cpu_calibration(self):
        pairs = cf.training_pairs(w.native.read(w.ROOT / "bank_index.json"))
        bank = a1.failure_bank(pairs)
        result = a1.calibrate(self.args, pairs, bank)
        self.assertFalse(torch.cuda.is_initialized())
        fresh, collapsed = [result[name]["all_train"] for name in ("fresh", "w411_latent_fail")]
        self.assertAlmostEqual(fresh["batch_residual_energy"], .093859, places=5)
        self.assertAlmostEqual(collapsed["batch_residual_energy"], .005236, places=5)
        self.assertLess(fresh["anti_var"], .01)
        self.assertGreater(collapsed["anti_var"], .15)
        for name, reports in result.items():
            self.assertEqual(len(reports["epoch_1_batches"]), 7)
            for metrics in [reports["all_train"], *reports["epoch_1_batches"]]:
                self.assertTrue(0. < metrics["enc_grad_norm_anti"] < .02)
                self.assertGreater(metrics["residual_descent_slope"], 0.)
            print(name, json.dumps(reports["all_train"], allow_nan=False))


if __name__ == "__main__":
    unittest.main()
