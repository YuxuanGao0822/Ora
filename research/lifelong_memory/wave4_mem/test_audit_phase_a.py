"""Small CPU fixtures for deterministic Arena A logs, including incomplete runs."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from . import audit_phase_a as aa


def attempt(won, changed=False):
    return dict(reset=True, initial_state=[0], initial_image_sha256=["same"], final_success=won,
                ever_success=won or changed, total_chunks=3, termination="chunk_budget",
                motion=dict(arm_path_m=[1 + changed, 2 - changed], closes=[0, 1]),
                first_action_tokens=[1, 2, 3, 4, 5 + changed], mem_info=None,
                opening_think="a" * 200 + str(changed), opening_new_before_close="a" * 200)


class TestAuditPhaseA(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def seed(self, name, seed, first, empty=False, fail=False, rand=False):
        path = self.root / "arena_a_retry" / f"{name}_dev" / f"seed-{seed}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        row = dict(task_id=aa.TASK, split="dev", seed=seed, model_name=name, sha="fixture",
                   decoding="deterministic", reset=True, attempt1=attempt(first))
        if not first:
            row[aa.EMPTY] = attempt(empty)
            if name in aa.REQUIRED[2:]:
                row[aa.FAIL] = dict(attempt(fail, True), mem_info={"l_mem": 49})
                row[aa.RAND] = dict(attempt(rand), mem_info={"l_mem": 49})
        path.write_text(json.dumps(row))
        return path

    def test_partial_paired_estimands_and_telemetry(self):
        self.seed("base", 2200, False)
        self.seed("base", 2201, True)
        self.seed("base", 2213, True)
        self.seed(aa.LATENT, 2200, True)
        self.seed(aa.LATENT, 2201, False, fail=True)
        self.seed(aa.LATENT, 2202, False, rand=True)
        report = aa.audit(self.root)
        self.assertEqual((report["status"], len(report["excluded"])), ("interim", 1))
        rates = {(r["model"], r["metric"]): r for r in report["rates"]}
        self.assertNotIn(("base", "J11"), rates)
        rate = rates[aa.LATENT, "J11"]
        self.assertEqual((rate["wins"], rate["n"], rate["full20_pct"]), (2, 3, None))
        self.assertEqual((rate["conditional"]["pct"], rate["ever_but_not_final"]), (50, 1))
        self.assertEqual(rates[aa.MEMLESS, "J10"]["pct"], None)
        comparisons = {(r["model"], r["lhs"], r["reference"], r["rhs"], r["scope"]): r
                       for r in report["contrasts"]}
        c = comparisons[aa.LATENT, "J10", "base", "J00", "overall"]
        self.assertEqual((c["n"], c["delta_pp"], c["ties"]), (2, 0, 0))
        c = comparisons[aa.LATENT, "J11", aa.LATENT, "empty_retry", "first_failure"]
        self.assertEqual((c["n"], c["delta_pp"]), (2, 50))
        delta = next(r for r in report["changes"] if r["attempt"] == aa.FAIL)
        self.assertTrue(delta["first_action_changed"] and delta["opening_think_changed"])
        self.assertFalse(delta["preclose_changed"])
        self.assertEqual((delta["path_abs_delta_m"], delta["path_delta_m"]), (2, 0))

    def test_complete_export_preserves_distinct_cohorts(self):
        for name in aa.REQUIRED:
            for seed in aa.DEV:
                self.seed(name, seed, True)
        for name, n in (("pilot_memless", 47), (aa.LATENT, 25)):
            path = self.root / "checkpoints" / name / "train_summary.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(run_name=name, n_train=n, history=[{"tag": "epoch1"}])))
        report = aa.audit(self.root)
        self.assertEqual(report["status"], "complete")
        self.assertTrue(all(r["full20_pct"] == 100 for r in report["rates"]))
        self.assertTrue(all(r["conditional"]["pct"] is None for r in report["rates"] if r["conditional"]))
        out = self.root / "evidence"
        aa.export(report, out)
        with (out / "epochs.csv").open() as f:
            self.assertEqual({r["cohort"] for r in csv.DictReader(f)}, {"stage_4.1_47_wins", "phase_a_25_pairs"})
        self.assertEqual(len(json.loads((out / "audit.json").read_text())["attempts"]), 120)

    def test_exact_sign_flip_and_missing_data(self):
        self.assertIsNone(aa.contrast({}, {})["p_sign_flip"])
        self.assertEqual(aa.contrast({1: 0}, {1: 0})["p_sign_flip"], 1)
        c = aa.contrast(dict.fromkeys(range(7), 1), dict.fromkeys(range(6), 0))
        self.assertEqual((c["n"], c["p_sign_flip"], c["ci95_pp"]), (6, 2 / 64, (100, 100)))

    def test_missing_retry_vs_skipped_prefill(self):
        path = self.seed(aa.LATENT, 2200, False)
        row = json.loads(path.read_text())
        row[aa.FAIL] = None
        path.write_text(json.dumps(row))
        path = self.seed(aa.LATENT, 2201, False)
        row = json.loads(path.read_text())
        row[aa.FAIL]["mem_info"] = {"skipped": "no transitions"}
        path.write_text(json.dumps(row))
        report = aa.audit(self.root)
        rate = next(r for r in report["rates"] if r["metric"] == "J11" and r["model"] == aa.LATENT)
        self.assertEqual((rate["n"], rate["memory_applied"], rate["memory_skipped"]), (1, 0, 1))
        self.assertEqual(len(report["excluded"]), 1)

    def test_reject_unpaired_scene(self):
        path = self.seed(aa.LATENT, 2200, False)
        row = json.loads(path.read_text())
        row[aa.FAIL]["initial_state"] = [1]
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "unmatched reset"):
            aa.audit(self.root)
