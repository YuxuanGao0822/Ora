"""CPU-only checks of the actual Qwen3.5 cache and W411 validation arithmetic."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
import math
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import raw_interference_ablation as raw


def _tiny_model():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qm

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = qm.Qwen3_5TextConfig(
                vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=32,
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

        def forward(self, logits_to_keep, **kw):
            return self.net(**kw)

    return Model().eval()


def _turn(i, targets):
    return dict(full_ids=torch.tensor([19, 20] + targets[:-1]), n_input=2,
                obs_pos=torch.arange(2).expand(3, -1), targets=targets, evicted=i in (1, 3),
                image_token_id=31, vis_feats=torch.empty(0, 32), forced_opening=i == 0,
                kind="text" if i in (0, 2) else "action", chunk_idx=max(1, i))


class CacheTest(unittest.TestCase):
    def setUp(self):
        from research.ora_followup.rl_native.timing import kernels

        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(torch.random.fork_rng(devices=[]))
        stack.enter_context(torch.no_grad())
        stack.enter_context(kernels("baseline_eager", False))
        torch.random.default_generator.manual_seed(7)
        self.model = _tiny_model()
        self.assertEqual(self.model.get_input_embeddings().weight.device.type, "cpu")
        proto = SimpleNamespace(text_vocabulary_size=6, done_token_id=7, think_token_id=1,
                                route=SimpleNamespace(allowed_token_ids=[1, 7, 8, 9]),
                                action_schedule=[[8 + 2*i, 9 + 2*i] for i in range(5)])
        self.policy = SimpleNamespace(protocol=proto, terminal_id=18, terminal_b_id=5)
        self.hf = raw.HFSession(self.model, None, proto, None, (18, 5), "test", 0)
        asyncio.run(self.hf.open())
        self.addCleanup(lambda: asyncio.run(self.hf.close()))
        # Compressed M-RoPE triples. Span 5 is deliberately different from length 7.
        self.prep = dict(input_ids=torch.arange(19, 26), position_ids=torch.tensor([
            [0, 1, 1, 1, 1, 3, 4], [0, 1, 1, 2, 2, 3, 4], [0, 1, 2, 1, 2, 3, 4]]))
        self.turns = [_turn(0, [1, 4, 2, 3, 18]), _turn(1, [8, 11, 12, 15, 16, 2, 3, 18]),
                      _turn(2, [1, 3, 2, 3, 18]), _turn(3, [9, 11, 12, 14, 17, 2, 3, 18])]
        self.full = raw.w._fork(self.hf)
        raw.w.prefill_raw_experience(self.model, self.full, self.prep, with_grad=False)

    def test_five_arms_and_private_storage(self):
        raw.check_cache(self.hf, "empty", 0, 0)
        for arm, keep_gdn, keep_kv in (("pos_shift_only", False, False), ("kv_only_gdn_reset", False, True),
                                       ("gdn_only_kv_evict", True, False), ("full_32l", True, True)):
            with self.subTest(arm=arm):
                cursor, audit = raw.intervene(self.full, arm, 7, 5)
                self.assertEqual((cursor.next_position, cursor.resident_tokens), (5, 7 if keep_kv else 0))
                self.assertEqual((audit["gdn_layers"], audit["kv_layers"]), (24, 8))
                for layer, ref in zip(raw._gdn(cursor), raw._gdn(self.full), strict=True):
                    self.assertEqual(layer.has_previous_state[0], keep_gdn)
                    for attr in ("conv_states", "recurrent_states"):
                        t, src = getattr(layer, attr)[0], getattr(ref, attr)[0]
                        self.assertNotEqual(t.data_ptr(), src.data_ptr())
                        self.assertGreater(src.norm().item(), 0.)
                        self.assertTrue(torch.equal(t, src if keep_gdn else torch.zeros_like(src)))
                for layer, ref in zip(cursor._kv, self.full._kv, strict=True):
                    self.assertEqual(layer.get_seq_length(), 7 if keep_kv else 0)
                    if keep_kv:
                        for t, src in ((layer.keys, ref.keys), (layer.values, ref.values)):
                            self.assertNotEqual(t.data_ptr(), src.data_ptr())
                            self.assertTrue(torch.equal(t, src))

    def test_fresh_shift_matches_and_gdn_is_consumed_without_kv(self):
        fresh = raw.w._fork(self.hf)
        fresh.next_position = 5
        shifted, _ = raw.intervene(self.full, "pos_shift_only", 7, 5)
        gdn, _ = raw.intervene(self.full, "gdn_only_kv_evict", 7, 5)
        pristine, _ = raw.intervene(self.full, "full_32l", 7, 5)
        def forward(cursor):
            return raw.w._forward_turn(self.model, cursor, self.turns[0])

        h = forward(shifted)
        self.assertTrue(torch.equal(forward(fresh), h))
        self.assertFalse(torch.equal(forward(gdn), h))
        self.assertEqual((gdn.resident_tokens, gdn.next_position), (6, 11))
        raw.check_cache(self.full, "full_32l", 7, 5, reference=pristine)

    def test_reject_corrupted_cache(self):
        with self.assertRaises(RuntimeError):
            raw.intervene(self.full, "pos_shift_only", 7, 7)
        for attr in ("conv_states", "recurrent_states"):
            branch, _ = raw.intervene(self.full, "gdn_only_kv_evict", 7, 5)
            getattr(raw._gdn(branch)[-1], attr)[0].neg_()  # same norm, different elements
            with self.assertRaises(RuntimeError):
                raw.check_cache(branch, "gdn_only_kv_evict", 7, 5, reference=self.full)
        branch, _ = raw.intervene(self.full, "kv_only_gdn_reset", 7, 5)
        raw._gdn(branch)[0].has_previous_state[0] = True
        with self.assertRaisesRegex(RuntimeError, "stale GDN flag"):
            raw.check_cache(branch, "kv_only_gdn_reset", 7, 5)
        branch, _ = raw.intervene(self.full, "kv_only_gdn_reset", 7, 5)
        branch._kv[-1].crop(-1)
        self.assertEqual(branch._kv[-1].get_seq_length(), 6)
        with self.assertRaisesRegex(RuntimeError, "KV length"):
            raw.check_cache(branch, "kv_only_gdn_reset", 7, 5)

    def test_real_replay_parity_and_one_prefill_per_source(self):
        common = self.model, self.policy, None, self.turns
        other = dict(input_ids=torch.arange(20, 24), position_ids=torch.arange(4).expand(3, -1))
        with patch.object(raw.w, "prefill_raw_experience", wraps=raw.w.prefill_raw_experience) as prefill:
            rows = raw.replay_win(*common, {"rand_fail": self.prep, "same_scene_fail": other})
        self.assertEqual(prefill.call_count, 2)
        self.assertEqual(rows["same_scene_fail"]["pos_span"], 4)
        self.assertEqual(rows["rand_fail"]["pos_span"], 5)
        for name, prep in (("rand_fail", self.prep), ("same_scene_fail", other)):
            arms = rows[name]["arms"]
            self.assertEqual(tuple(arms), raw.ARMS)
            for arm, prefix in (("empty", None), ("full_32l", prep)):
                kw = dict(prep_raw=prefix, backward=False, window_turns=4)
                split = raw.cf.replay_episode(*common, **kw, eligible_init=False)
                legacy = raw.w.run_w411_episode_bptt(*common, **kw)
                for channel in raw.CHANNELS:
                    self.assertEqual(arms[arm][channel], split[channel])
                self.assertEqual(arms[arm]["n_act"], 11)
                self.assertEqual(arms[arm]["n_route"], 3)
                self.assertAlmostEqual(arms[arm]["act_nll"], legacy["act_nll"], delta=1e-6)
            for effects in rows[name]["decomposition"].values():
                parts = [effects[k] for k in ("pos_shift", "gdn", "kv", "gdn_x_kv")]
                self.assertAlmostEqual(math.fsum(parts), effects["full_minus_empty"], places=14)


def _arms(values):
    return {a: dict.fromkeys(raw.CHANNELS, v) for a, v in zip(raw.ARMS, values, strict=True)}


class ValidationTest(unittest.TestCase):
    def test_fixed_plan_and_random_failure_pool(self):
        task, = raw.w.PILOT_TASKS

        def entry(s, p, win):
            return dict(task_id=task, seed=s, policy_seed=p, saved_turns=200, final_success=win,
                        traj_dir=f"{s}-p{p}")

        pool = [entry(s, p, False) for s in range(1000, 1050) for p in range(2 if s < 1003 else 1)]
        val = [entry(s, p, (s, p) in raw.VAL_WINS) for s in range(1050, 1060) for p in (0, 1)]
        rows = pool + val + [entry(2000, 0, True), entry(2000, 1, False)]
        index = {"tasks": {task: list(reversed(rows))}}
        plan = raw.validation_plan(index)
        self.assertEqual(len(plan), 10)
        self.assertEqual([src["same_scene_fail"]["traj_dir"] for _, src in plan if "same_scene_fail" in src],
                         ["1058-p0", "1059-p1"])
        for win, src in plan:
            self.assertEqual(src["rand_fail"], random.Random(win["seed"] * 17 + 3).choice(pool))
        val[-1]["saved_turns"] = 1
        with self.assertRaises(ValueError):
            raw.validation_plan(index)

    def test_signed_interaction_identity(self):
        table = raw.decompose(_arms([1., 1.25, 1., 2., 1.5]))
        for channel in raw.CHANNELS:
            self.assertEqual(table[channel], dict(pos_shift=.25, kv=-.25, gdn=.75,
                                                  gdn_x_kv=-.25, full_minus_empty=.5))
        with self.assertRaises(RuntimeError):
            raw.decompose(_arms([1., 2., math.nan, 3., 4.]))

    def test_paired_utility_and_log_rounding(self):
        rows = [{"rand_fail": dict(arms=_arms([2.] * 5))} for _ in range(8)]
        for x in (0., 1.):
            rows.append({"win": str(1058 + int(x)), "rand_fail": dict(arms=_arms([1.+x, 1., 2., 3., 1.25+x])),
                         "same_scene_fail": dict(arms=_arms([1.+x, 1., 2., 2., 1.5+x]))})
        summary = raw.summarize(rows)
        self.assertEqual(summary["paired"]["n"], 2)
        self.assertEqual(set(summary["paired"]["by_win"]), {"1058", "1059"})
        for channel in raw.CHANNELS:
            u = summary["paired"]["arms"]["full_32l"][channel]
            self.assertEqual(u, dict(u_fail_vs_empty=-.5, u_fail_vs_rand_fail=-.25))
            self.assertEqual(summary["paired"]["arms"]["gdn_only_kv_evict"][channel]["u_fail_vs_rand_fail"], 1.)
        ref = dict(run="raw", metrics=dict(tag="epoch4", empty_act=1.9, rand_fail_act=1.95,
                                           same_scene_fail_act=2., u_fail_vs_empty=-.5, u_fail_vs_rand_fail=-.25))
        self.assertEqual(raw.compare_val(summary, ref)["status"], "pass")
        ref["metrics"]["rand_fail_act"] += .0001
        self.assertEqual(raw.compare_val(summary, ref)["status"], "fail")
        self.assertEqual(raw.compare_val(summary, None)["status"], "not_applicable")

    def test_checkpoint_reference(self):
        with patch.object(raw.w.native, "read") as read:
            read.return_value = dict(run_name="w411_raw_fail", config=dict(video_budget=512), n_val=10,
                                     history=[dict(tag="epoch0_init"), dict(tag="epoch4")])
            self.assertEqual(raw.validation_reference("base", 512)["metrics"]["tag"], "epoch0_init")
            self.assertEqual(raw.validation_reference("w411_raw_fail", 512)["metrics"]["tag"], "epoch4")
            self.assertIsNone(raw.validation_reference("w411_raw_matched_fail", 512))

    def test_launcher_only_via_run_card_no_overwrite(self):
        with patch.object(raw.subprocess, "run") as call, patch.object(Path, "exists", return_value=False):
            for model, budget in (("base", 72), ("w411_raw_matched_fail", 72), ("w411_raw_fail", 512)):
                argv = ["--model", model, "--video-budget", str(budget), "--gpu", "3"]
                raw.main(argv)
                self.assertEqual(call.call_args.args[0], ["python3", "followup-01/run_card.py", "3",
                                 str(raw.w.native.NATIVE), "-Bu", "-m", raw.MODULE, "_worker", *argv])
            self.assertEqual(call.call_count, 3)
        with patch.object(raw.subprocess, "run") as call, patch.object(Path, "exists", return_value=True):
            with self.assertRaises(FileExistsError):
                raw.main(argv)
            call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
