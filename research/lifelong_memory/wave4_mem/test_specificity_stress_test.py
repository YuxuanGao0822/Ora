"""CPU contracts for the six-condition memory specificity stress test."""
import asyncio
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import torch

from . import specificity_stress_test as st
from .test_mean_prefix_probe import source


def tied_matrix():
    return {s: {"Empty": 0, "Relevant": 0, "Rand-1": 0, "Rand-2": 0, "Rand-3": 0, "Mean": 0}
            for s in st.SEEDS}


class ClusterStatsTests(unittest.TestCase):
    def test_thirds_preserved_and_only_nine_signs(self):
        matrix = tied_matrix()
        for row in matrix.values():
            row.update({"Relevant": 1, "Rand-1": 1, "Rand-2": 1, "Mean": 1})
        result = st.cluster_stats(matrix)
        specific = result["delta_specific"]
        self.assertEqual(specific["n_clusters"], 9)
        self.assertAlmostEqual(specific["delta_pp"], 100 / 3, places=3)
        self.assertAlmostEqual(specific["p_sign_flip"], 2 / 2**9, places=6)
        self.assertAlmostEqual(specific["p_sign"], 2 / 2**9, places=6)
        self.assertAlmostEqual(specific["overall_delta_pp"], 15., places=3)
        for ci, expected in (("ci95_pp", 100 / 3), ("overall_ci95_pp", 15.)):
            for bound in specific[ci]:
                self.assertAlmostEqual(bound, expected, places=3)
        mean = result["delta_mean"]
        self.assertEqual((mean["delta_pp"], mean["p_sign"], mean["p_sign_flip"]), (0., 1., 1.))

    def test_sign_flip_preserves_magnitudes_and_ignores_ties(self):
        matrix = tied_matrix()
        a, b, c = st.SEEDS[:3]
        matrix[a]["Relevant"] = matrix[b]["Relevant"] = matrix[c]["Rand-3"] = 1
        result = st.cluster_stats(matrix)
        self.assertEqual(result, st.cluster_stats(matrix))
        specific = result["delta_specific"]
        # Tripled differences (+3, +3, -1) have |sum| >= 5 under four of eight flips.
        self.assertAlmostEqual(specific["delta_pp"], 500 / 27, places=3)
        self.assertEqual((specific["p_sign_flip"], specific["p_sign"]), (.5, 1.))
        self.assertEqual(result["delta_mean"]["p_sign"], .5)
        for stat in (specific, result["delta_mean"]):
            low, high = stat["ci95_pp"]
            self.assertLess(low, high)
            for bound, overall in zip((low, high), stat["overall_ci95_pp"], strict=True):
                self.assertAlmostEqual(overall, bound * 9 / 20, places=3)

    def test_incomplete_or_invalid_clusters_are_rejected(self):
        for fault in ("missing_seed", "foreign_seed", "missing_draw", "nonbinary"):
            matrix = tied_matrix()
            seed = st.SEEDS[0]
            if fault == "missing_seed":
                del matrix[seed]
            elif fault == "foreign_seed":
                matrix[2219] = matrix.pop(seed)
            elif fault == "missing_draw":
                del matrix[seed]["Rand-2"]
            else:
                matrix[seed]["Relevant"] = 2
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                st.cluster_stats(matrix)


def original(seed):
    row = dict(source(), seed=seed, model_name=st.MODEL, sha="710d09e")
    for key in st.mp.BASELINES:
        row[key]["termination"] = "chunk_budget"
        row[key]["final_success"] = seed not in st.SEEDS or (
            key == st.audit.FAIL and seed in (2201, 2203, 2204, 2205, 2209)) or (
            key == st.audit.RAND and seed in (2200, 2209))
    return row


class StressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.rows = {s: original(s) for s in st.SEEDS}
        self.manifest = dict(sha="revision", model=st.MODEL)

    def test_arena_order_and_global_no_reuse_except_historical_collision(self):
        pool = [dict(seed=s, policy_seed=i) for s in range(1000, 1050) for i in range(2)]
        import random
        observed = [random.Random(s*97+13).choice(pool) for s in st.SEEDS]
        with patch.object(st, "RAND1", [(x["seed"], x["policy_seed"]) for x in observed]):
            plan = st.draw_sources(pool)
            self.assertEqual(plan, st.draw_sources(pool))
            self.assertEqual([row["Rand-1"] for row in plan.values()], observed)
            new = [row[key]["seed"] for row in plan.values() for key in st.NEW[:2]]
            self.assertEqual(len(set(new)), 18)
            self.assertFalse(set(new) & {x["seed"] for x in observed})
            with self.assertRaisesRegex(ValueError, "Rand-1 drift"):
                st.draw_sources(pool[::-1])
        self.assertEqual(st.RAND1[0], st.RAND1[-1])

    def test_donor_cache_and_consumption_hash(self):
        entry = dict(seed=1000, policy_seed=1, role="train", prompt="clean", final_success=False,
                     task_id=st.arena.TASK, traj_dir=f"trajs/{st.arena.TASK}/seed-1000-p1")
        path = self.out / entry["traj_dir"] / "rich_exp_v3.pt"
        path.parent.mkdir(parents=True)
        torch.save(dict(schema="rich_exp_v3_exact_1chunk", is_win=False, prompt="clean",
                        act_slots=torch.zeros(16, 5), transition_chunks=list(range(1, 152, 10))), path)
        with patch.object(st.arena, "ROOT", self.out):
            info = st.source_info(entry)
            self.assertEqual(info["chunk_span"], [1, 152])
            self.assertEqual(info["rich_exp_sha256"], st.digest(path))
            with self.assertRaises(ValueError):
                st.source_info(dict(entry, role="dev"))
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "cache changed"):
                st.load_rich(info)

    def test_immutable_manifest_and_mean_bytes(self):
        prefix, diag = st.mp.matched_mean(torch.ones(2, 32, 4))
        manifest = dict(self.manifest, mean=diag)
        fp = st.freeze(self.out, manifest, prefix)
        self.assertEqual(st.freeze(self.out, manifest, prefix), fp)
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            st.freeze(self.out, dict(manifest, sha="other"), prefix)
        (self.out / "mean.bf16").write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            st.freeze(self.out, manifest, prefix)

    def test_complete_cohort_and_original_control_validation(self):
        with patch.object(st.arena, "ARENA_ROOT", self.out):
            for s in st.arena.DEV_SEEDS:
                st.native.write(st.arena.result_path(st.MODEL, "dev", s), original(s))
            rows, hashes = st.controls()
            self.assertEqual((tuple(rows), len(hashes)), (st.SEEDS, 20))
            self.assertEqual(st.baseline_check(rows)["relevant_vs_rand1"]["p_sign"], .375)
            bad = original(2201)
            bad[st.audit.RAND]["mem_info"] = dict(skipped="missing")
            st.native.write(st.arena.result_path(st.MODEL, "dev", 2201), bad)
            with self.assertRaises(ValueError):
                st.controls()
            st.native.write(st.arena.result_path(st.MODEL, "dev", 2201), original(2201))
            bad = original(2206)
            bad[st.audit.FIRST]["final_success"] = False
            st.native.write(st.arena.result_path(st.MODEL, "dev", 2206), bad)
            with self.assertRaisesRegex(ValueError, "cohort changed"):
                st.controls()

    def test_single_retry_reset_and_no_dev_pack(self):
        spec = st.spec_for(2200, "Rand-2", self.manifest)
        first = dict(self.rows[2200][st.audit.FIRST], fail_pack_path="forbidden")
        world, wire = Mock(), Mock()
        world.suite.budget.return_value = 768
        wire.recv.return_value = (spec, st.mp.PREFIX_INFO)
        attempt = dict(first, attempt_tag=st.tag_for("Rand-2"))
        world._run_one_attempt.return_value = attempt.copy()
        retry = st.retry_one(world, wire, spec, first)
        self.assertEqual(retry["mem_info"], st.mp.PREFIX_INFO)
        self.assertIsNone(world._run_one_attempt.call_args.args[3]["fail_pack_path"])
        world._run_one_attempt.assert_called_once()
        for fault in (dict(initial_state=[1.]*20), dict(initial_image_sha256=["other"]*3),
                      dict(reset=False), dict(mem_info=st.mp.PREFIX_INFO), dict(total_chunks=160)):
            world._run_one_attempt.return_value = dict(attempt, **fault)
            with self.assertRaises(ValueError):
                st.retry_one(world, wire, spec, first)
        for s, k in ((2206, "Mean"), (2201, "Rand-1"), (2201, "Relevant")):
            with self.assertRaises(ValueError):
                st.spec_for(s, k, self.manifest)

    def test_policy_routes_frozen_prefixes_and_exactly_one_ack(self):
        # Simulate all three requests on a single persistent worker. No GPU or real model.
        folder = self.out
        prefix, diag = st.mp.matched_mean(torch.ones(2, 32, 4096))
        st.freeze(folder, dict(self.manifest, mean=diag), prefix)
        donors = {"Rand-2": 2, "Rand-3": 3}
        manifest = dict(self.manifest, checkpoint_sha256={}, mean=diag, random_sources={"2200": donors})
        specs = [st.spec_for(2200, key, manifest) for key in st.NEW]
        msgs = [dict(spec=s, attempt_tag=st.tag_for(s["condition"]), fail_pack_path=None) for s in specs]
        ora, peft, enc = Mock(), Mock(), Mock()
        engine = peft.from_pretrained.return_value.eval.return_value
        embed = engine.get_base_model.return_value.get_input_embeddings.return_value
        embed.weight.device = torch.device("cpu")
        enc.side_effect = lambda rich, emb: rich
        factory = Mock()
        factory.return_value.to.return_value.eval.return_value.requires_grad_.return_value = enc
        modules = {"peft": SimpleNamespace(PeftModel=peft),
                   "research.lifelong_memory.icl.cot_injector": SimpleNamespace(FrozenOra=lambda _: ora)}
        seen = []

        async def interact(wrapped, encoder, cfg, pool, wire, msg):
            self.assertNotIn(msg["attempt_tag"], st.mp.BASELINES)
            self.assertNotEqual(msg["attempt_tag"], "attempt1_empty")
            self.assertIsNone(encoder)
            self.assertEqual(pool, [])
            seen.append(wrapped.prefix)
            wrapped.info = st.mp.PREFIX_INFO

        with (patch.dict(sys.modules, modules), patch.object(st, "read_manifest", return_value=manifest),
              patch.object(st, "Connection") as connection, patch.object(st, "load_rich", side_effect=lambda x: x),
              patch.object(st.arena.infra, "receive", side_effect=[*msgs, None]),
              patch.object(st.arena, "interact_arena", new=AsyncMock(side_effect=interact)),
              patch("research.lifelong_memory.wave4_mem.wave4_1_1.RichLatentMemoryFormer", factory),
              patch.object(torch, "load", return_value={}) as load):
            asyncio.run(st.policy(42, folder, "fingerprint"))
        self.assertEqual(seen[:2], [2, 3])
        torch.testing.assert_close(seen[-1], prefix.bfloat16())
        self.assertEqual(enc.call_count, 2)
        self.assertEqual(load.call_args.args[0], st.checkpoint() / "rich_encoder.pt")
        self.assertEqual(peft.from_pretrained.call_args.args[1], str(st.checkpoint()))
        sent = connection.return_value.__enter__.return_value.send.call_args_list
        self.assertEqual([x.args[0] for x in sent], ["fingerprint", *((s, st.mp.PREFIX_INFO) for s in specs)])
        ora.shutdown.assert_called_once()

    def test_resume_and_export_six_arms(self):
        plan = st.remaining(self.out, self.rows, self.manifest, "fp")
        self.assertEqual(list(map(len, plan)), [9]*3)
        self.assertEqual({tuple(job) for lane in plan for job in lane},
                         {(s, k) for s in st.SEEDS for k in st.NEW})
        for lane in plan:
            for seed, key in lane:
                attempt = dict(self.rows[seed][st.audit.FAIL], attempt_tag=st.tag_for(key),
                               opening_think="plan</think>move", motion=dict(arm_path_m=[.2, .3], closes=[1, 1]))
                st.native.write(st.result_file(self.out, seed, key),
                                dict(spec=st.spec_for(seed, key, self.manifest), manifest_sha256="fp", retry=attempt))
        with self.assertRaises(ValueError):
            st.remaining(self.out, self.rows, self.manifest, "other")
        result = st.export(self.out, self.rows, self.manifest, "fp")
        self.assertEqual(result["rates"]["Relevant"]["overall_sr"], .8)
        self.assertEqual(result["paths"]["Mean"]["shorter_than_relevant"], 9)
        self.assertEqual(result["delta_mean"]["delta_pp"], 0.)
        with (self.out / "outcomes.csv").open() as f:
            table = list(csv.DictReader(f))
        self.assertEqual((len(table), list(table[0])), (9, ["Seed", *st.COLUMNS]))
        telemetry = st.native.read(self.out / "behavior.json")["2200"]["Mean"]
        self.assertEqual(telemetry["total_path_m"], .5)
        self.assertEqual(telemetry["vs"]["Relevant"]["fsq_overlap"], 1.)
        self.assertLess(telemetry["vs"]["Empty"]["opening_similarity"], 1.)
        st.result_file(self.out, 2201, "Mean").unlink()
        pending = st.remaining(self.out, self.rows, self.manifest, "fp")
        self.assertEqual([job for lane in pending for job in lane], [(2201, "Mean")])

    def test_check_only_never_leases_and_live_mode_calls_run_card_once(self):
        prefix, diag = st.mp.matched_mean(torch.ones(2, 32, 4))
        manifest = dict(self.manifest, mean=diag, historical_collisions=[], unique_random_sources=26)
        with (patch.dict(os.environ, {}), patch.object(st, "ROOT", self.out),
              patch.object(st, "controls", return_value=(self.rows, {})), patch.object(st.native, "log"),
              patch.object(st, "source_manifest", return_value=(manifest, prefix)),
              patch.object(st.subprocess, "check_output", return_value="revision"),
              patch.object(st.subprocess, "run") as run, patch.object(st, "export", return_value={})):
            st.main(["--check-only"])
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
            run.assert_not_called()
            st.main(["--gpu", "4"])
            run.assert_called_once()
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[:4], ["python3", "followup-01/run_card.py", "4", str(st.native.STATION)])
            self.assertEqual(list(map(len, json.loads(cmd[-1]))), [9]*3)


if __name__ == "__main__":
    unittest.main()
