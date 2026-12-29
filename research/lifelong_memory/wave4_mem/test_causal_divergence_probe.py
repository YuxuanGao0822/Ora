"""CPU checks for first differences, replay controls and private state swaps."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

import torch

from . import causal_divergence_probe as p
from . import raw_interference_ablation as raw
from .test_raw_interference_ablation import _tiny_model


class SuiteTest(unittest.TestCase):
    def test_legacy_preflight_and_output(self):
        legacy = {2205: ("Relevant", "Mean", "Rand-1", "Rand-3"), 2200: ("Relevant", "Rand-1")}
        checks = json.loads(json.dumps({"plan": legacy}, sort_keys=True))
        self.assertEqual(list(p.checked_plan(checks).items()), list(legacy.items()))
        self.assertEqual(p.output_dir("abc", "default"), p.ROOT / "abc" / p.st.MODEL)

    def test_cohort_order_after_sorted_json_and_isolation(self):
        suite = "v1_mean_cohort"
        checks = json.loads(json.dumps({"suite": suite, "plan": p.SUITES[suite]}, sort_keys=True))
        self.assertEqual(list(p.checked_plan(checks).items()),
                         [(seed, ("Relevant", "Mean")) for seed in (2201, 2204, 2202)])
        self.assertEqual(p.output_dir("abc", suite), p.output_dir("abc", "default") / suite)

    def test_reject_changed_plan_or_suite(self):
        suite = "v1_mean_cohort"
        plan = json.loads(json.dumps(p.SUITES[suite]))
        for name, saved in (("unknown", plan), ("default", plan),
                            (suite, {**plan, "2202": ["Mean", "Relevant"]}),
                            (suite, {k: v for k, v in plan.items() if k != "2202"})):
            with self.subTest(name=name, plan=saved), self.assertRaises(ValueError):
                p.checked_plan({"suite": name, "plan": saved})


def _trajectory():
    rows = []
    for i in range(1, 5):
        slots = [8, 10, 12, 14, 16]
        rows.append(dict(chunk=i, images=[f"{3*i+j:064x}" for j in range(3)],
                         state=[0.] * 20, fsq=slots,
                         actions=[[0.] * 20 for _ in range(5)],
                         turns=[dict(kind="text", ids=[1, 4, 2], fired=False),
                                dict(kind="action", ids=slots.copy(), fired=False)]))
    return rows


class DivergenceTest(unittest.TestCase):
    def setUp(self):
        self.left, self.right = _trajectory(), _trajectory()
        # Chunk 3, third action slot. First physical difference is right gripper.
        row = self.right[2]
        row["fsq"][2] = row["turns"][1]["ids"][2] = 13
        row["actions"][2][19] = 0.25
        self.right[3]["state"][19] = 0.2
        self.right[3]["images"][1] = "a" * 64

    def test_fsq_slot_and_observation_boundary(self):
        result = p.compare_chunks(self.left, self.right)
        token = result["first_token"]
        self.assertEqual(tuple(token[k] for k in ("chunk", "turn_in_chunk", "index", "left", "right")),
                         (3, 1, 2, 12, 13))
        self.assertEqual(result["first_fsq"]["chunk"], 3)
        self.assertEqual(result["first_fsq"]["slot"], 3)
        self.assertEqual(result["first_physical"]["chunk"], 3)
        self.assertEqual(result["max_abs_diff"], 0.)

    def test_earlier_think_token_does_not_move_action_boundary(self):
        self.right[1]["turns"][0]["ids"][1] = 3
        result = p.compare_chunks(self.left, self.right)
        token = result["first_token"]
        self.assertEqual(tuple(token[k] for k in ("chunk", "turn_in_chunk", "index", "left", "right")),
                         (2, 0, 1, 4, 3))
        self.assertEqual(result["first_fsq"]["chunk"], 3)
        self.assertEqual(result["first_physical"]["chunk"], 3)

    def test_camera_drift_including_input_to_divergent_chunk(self):
        for chunk in (1, 3):
            for camera in range(3):
                with self.subTest(chunk=chunk, camera=camera):
                    rows = deepcopy(self.right)
                    rows[chunk - 1]["images"][camera] = "b" * 64
                    with self.assertRaises(ValueError):
                        p.compare_chunks(self.left, rows)

    def test_proprioception_requires_bitwise_equality(self):
        for value in (-0., 1e-12):
            with self.subTest(value=value):
                self.right[2]["state"][19] = value
                with self.assertRaises(ValueError):
                    p.compare_chunks(self.left, self.right)

    def test_history_drift_in_each_field(self):
        expected = dict(reset=True, total_chunks=768, final_success=True,
                        first_action_tokens=[8, 10, 12, 14, 16], opening_think="sweep",
                        first_success_chunk=256, sustained_success_chunk=300,
                        termination="chunk_budget", mem_info=dict(l_mem=49, k_lat=32),
                        motion=dict(arm_path_m=[4.5, 3.5], closes=[2, 3]))
        p.check_history(deepcopy(expected), expected)
        for key, value in (("total_chunks", 767), ("final_success", False),
                           ("first_action_tokens", [8, 10, 13, 14, 16]), ("opening_think", "sweep "),
                           ("arm_path_m", [4.6, 3.4]), ("closes", [1, 4])):
            with self.subTest(field=key):
                actual = deepcopy(expected)
                target = actual["motion"] if key in actual["motion"] else actual
                target[key] = value
                with self.assertRaises(ValueError):
                    p.check_history(actual, expected)


class StateSwapTest(unittest.TestCase):
    """Use all 32 real Qwen3.5 layers with a small hidden dimension on CPU."""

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
        self.proto = SimpleNamespace(route=SimpleNamespace(allowed_token_ids=[1, 8, 9]),
                                     action_schedule=[[8 + 2*i, 9 + 2*i] for i in range(5)])
        self.a, self.b = self._prefix(19), self._prefix(20)

    def _prefix(self, start):
        hf = raw.HFSession(self.model, None, self.proto, None, (18, 5), "test", 0)
        asyncio.run(hf.open())
        self.addCleanup(lambda: asyncio.run(hf.close()))
        prep = dict(input_ids=torch.arange(start, start + 7), position_ids=torch.arange(7).expand(3, -1))
        raw.w.prefill_raw_experience(self.model, hf, prep, with_grad=False)
        return hf.cache

    def _logits(self, cache):
        out = self.model.net(input_ids=torch.tensor([[9]]), position_ids=torch.full((3, 1, 1), 7),
                             past_key_values=cache, use_cache=True, return_dict=True)
        return self.model.lm_head(out.last_hidden_state[0, -1])

    def test_all_four_tensor_types_and_layer_counts(self):
        rows = p.state_metrics(self.a, self.a)
        self.assertEqual(len(rows), 32)
        self.assertEqual(sum(row["kind"] == "gdn" for row in rows), 24)
        self.assertEqual(sum(row["kind"] == "kv" for row in rows), 8)
        for row in rows:
            fields = ("keys", "values") if row["kind"] == "kv" else ("conv_states", "recurrent_states")
            for field in fields:
                metric = row[field]
                self.assertEqual(metric["l2"], 0.)
                self.assertEqual(metric["relative_l2"], 0.)
                self.assertAlmostEqual(metric["cosine"], 1., delta=1e-5)
        # A sign reversal preserves the norm, yet must change the distance.
        other = p.mix_cache(self.a, self.a)
        other.layers[0].conv_states[0].neg_()
        metric = p.state_metrics(self.a, other)[0]["conv_states"]
        self.assertAlmostEqual(metric["l2"], 2 * self.a.layers[0].conv_states[0].norm().item(), delta=1e-5)
        self.assertAlmostEqual(metric["cosine"], -1., delta=1e-5)

    def test_both_hybrids_and_identity_replay_without_mutating_donors(self):
        original = [self._logits(p.mix_cache(x, x)) for x in (self.a, self.b)]
        hybrids = []
        for gdn, kv in ((self.a, self.b), (self.b, self.a)):
            mixed = p.mix_cache(gdn, kv)
            for i, layer in enumerate(mixed.layers):
                linear = isinstance(layer, raw.LinearAttentionLayer)
                source = (gdn if linear else kv).layers[i]
                for field in (("conv_states", "recurrent_states") if linear else ("keys", "values")):
                    t, ref = getattr(layer, field), getattr(source, field)
                    if linear:
                        t, ref = t[0], ref[0]
                    self.assertTrue(torch.equal(t, ref))
                    self.assertNotEqual(t.data_ptr(), ref.data_ptr())
            logits = self._logits(mixed)
            self.assertTrue(torch.isfinite(logits).all())
            hybrids.append(logits)
        self.assertFalse(torch.equal(*hybrids))
        for cache, baseline in zip((self.a, self.b), original, strict=True):
            self.assertTrue(torch.equal(self._logits(cache), baseline))

    def test_reject_misaligned_kv(self):
        self.b.layers[-1].crop(-1)
        with self.assertRaises(ValueError):
            p.mix_cache(self.a, self.b)

    def test_reject_incomplete_layout(self):
        self.b.layers.pop()
        with self.assertRaises(ValueError):
            p.mix_cache(self.a, self.b)

    def test_native_step_and_chunk_replay_and_negative_control(self):
        from threading import Event

        def engine(**kwargs):
            kwargs.pop("logits_to_keep")
            result = self.model.net(**kwargs)
            return SimpleNamespace(logits=self.model.lm_head(result.last_hidden_state),
                                   past_key_values=result.past_key_values)

        hf = SimpleNamespace(engine=engine, _closed=Event())
        calls = [(torch.tensor([i]), torch.full((3, 1), j), {}) for i, j in [(8, 7), (10, 8)]]
        observed = [p.replay(hf, x, x, calls)[1] for x in (self.a, self.b)]

        def sample(logits, ids, rule, **kw):
            return int(logits.argmax()), False

        def run():
            return p.intervene(hf, (self.a, self.b), calls, observed, sample, [8, 10],
                               (0., 1, 0., 1), dict(guard=None, chat=False))

        event = run()
        self.assertTrue(event["native_logits_exact"])
        for key in ("chunk_swap", "single_step_swap"):
            self.assertEqual(len(event[key]), 4)
            self.assertEqual(event[key]["GDN_Relevant__KV_Relevant"]["chosen"], int(observed[0].argmax()))
            self.assertEqual(event[key]["GDN_Other__KV_Other"]["chosen"], int(observed[1].argmax()))
        observed[0][0] += 1
        with self.assertRaisesRegex(ValueError, "replay drift"):
            run()


if __name__ == "__main__":
    unittest.main()
