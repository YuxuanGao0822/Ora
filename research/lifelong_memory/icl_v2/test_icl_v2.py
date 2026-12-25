"""CPU unit tests for V2.1 Fact-Grounded Writer, Spatial-Grid Retriever, B1 Control, and Audit."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .audit_v2 import audit
from .bank import ExperienceBank
from .retriever import (
    _pool_spatial_grid,
    format_card,
    leave_one_out_stats,
    pack_vec,
    retrieve,
    score_bank,
)
from .writer import (
    clean_text,
    factual_outcome_header,
    format_motion_facts,
    parse_writer_output,
    summarize_chunk_log,
)


class DummyTok:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


class WriterTests(unittest.TestCase):
    def test_v21_schema_separates_facts_plan_final_view_and_inferred_lesson(self):
        raw = json.dumps({
            "stage": "release",
            "context": 'Two red mugs beside the rack; right gripper approached `{"bbox_2d": [1,2,3,4]}` by its handle.',
            "intended_action": "The robot planned to lift the red mug with the right arm and hang it on the peg.",
            "observed_final_state": "The red mug rests on the tabletop while the white mug hangs on the rack.",
            "inferred_lesson": "Verify the handle hooks over the peg before opening the right gripper and re-grasp if detached.",
            "applicability": "Hanging a mug onto a rack peg.",
        })
        parsed = parse_writer_output(raw)
        self.assertEqual(parsed["stage"], "release")
        self.assertIn("red mugs", parsed["context"])
        self.assertNotIn("bbox_2d", parsed["context"])
        self.assertIn("right arm", parsed["intended_action"])
        self.assertIn("tabletop", parsed["observed_final_state"])
        self.assertIn("re-grasp", parsed["inferred_lesson"])
        self.assertNotIn("<think>", clean_text("<think> hello <|im_end|>"))

    def test_chunk_log_progress_regression_and_motion_facts(self):
        clog = [
            dict(chunk=1, success=False, progress={"num_mugs_hanging": 0}),
            dict(chunk=180, success=False, progress={"num_mugs_hanging": 2}),
            dict(chunk=768, success=False, progress={"num_mugs_hanging": 1}),
        ]
        summary = summarize_chunk_log(clog)
        self.assertTrue(summary["regressed"])
        self.assertEqual(summary["peak_value"], 2)
        self.assertEqual(summary["end_value"], 1)
        hdr = factual_outcome_header(dict(success=False, first_success_chunk=None, total_chunks=768, progress_summary=summary))
        self.assertIn("peaked 2@180->ended 1", hdr)
        self.assertEqual(format_motion_facts(dict(arm_path_m=[6.68, 7.07], closes=[0, 3])), "L 6.7m/0c, R 7.1m/3c")


class RetrieverTests(unittest.TestCase):
    def _make_bank(self, tmp):
        bank = ExperienceBank("hang_mug_on_mug_rack", f"{tmp}/hang.jsonl")
        bg = np.ones(16, dtype=np.float32) * 10.0
        deltas = [
            np.array([1.0, 1.0, 0.0, 0.0] + [0.0] * 12, dtype=np.float32),
            np.array([1.0, 1.0, 0.2, -0.2] + [0.0] * 12, dtype=np.float32),
            np.array([-1.0, -1.0, 0.2, -0.2] + [0.0] * 12, dtype=np.float32),
            np.array([-1.0, -1.0, -0.4, 0.4] + [0.0] * 12, dtype=np.float32),
        ]
        for i, d in enumerate(deltas):
            bank.add(dict(
                schema_version="v2.1",
                experience_id=f"support/hang_mug_on_mug_rack/B0-{1000+i}/1",
                task_id="hang_mug_on_mug_rack",
                task="hang the mug on the mug rack",
                source_episode=f"support/hang_mug_on_mug_rack/B0-{1000+i}",
                outcome_type="failure",
                stage="release",
                context=f"Scene {i} with two mugs beside wooden rack.",
                intended_action=f"Robot planned right-arm grasp and hang attempt {i}.",
                motion_facts="L 1.2m/0c, R 5.4m/3c",
                verified_terminal_outcome="Failure (0/768 chunks; mugs_hanging=1).",
                observed_final_state="One mug hangs on rack, second mug rests on table.",
                inferred_lesson="Seat handle firmly over peg before releasing gripper.",
                lesson="Seat handle firmly over peg before releasing gripper.",
                applicability="Mug hanging.",
                key=dict(k_task=pack_vec(np.ones(8, dtype=np.float32)), k_vis_grid=pack_vec(bg + 0.2 * d)),
            ))
        return bank, bg

    def test_direct_top2_no_mmr_b1_b2_b3_and_b3_always(self):
        tok = DummyTok()
        with TemporaryDirectory() as tmp:
            bank, bg = self._make_bank(tmp)
            # B1 Generic Advice works cleanly
            hit_b1 = retrieve(bank, {}, tok, "B1")
            self.assertFalse(hit_b1.abstained)
            self.assertEqual(hit_b1.injected_count, 1)
            self.assertIn("General Guidance", hit_b1.suffix)

            # Matching layout retrieves BOTH top-2 cards even with identical lessons (MMR disabled by default)
            q_near = dict(
                k_task=pack_vec(np.ones(8, dtype=np.float32)),
                k_vis_grid=pack_vec(bg + 0.2 * np.array([1, 1, 0, 0] + [0] * 12, dtype=np.float32)),
            )
            hit_b3 = retrieve(bank, q_near, tok, "B3", top_k=2, min_score=0.25, use_mmr=False)
            self.assertEqual(hit_b3.injected_count, 2)
            self.assertIsNotNone(hit_b3.top1_score)
            self.assertIsNotNone(hit_b3.top2_score)
            self.assertIn("Attempted (L 1.2m/0c, R 5.4m/3c):", hit_b3.suffix)
            self.assertIn("Lesson (inferred):", hit_b3.suffix)

            # Orthogonal layout -> B3 & B2 abstain, B3_always still retrieves 2 cards
            q_far = dict(
                k_task=pack_vec(np.ones(8, dtype=np.float32)),
                k_vis_grid=pack_vec(bg + 0.2 * np.array([0, 0, 0, 0, 1, 1, 0, 0] + [0] * 8, dtype=np.float32)),
            )
            hit_abs = retrieve(bank, q_far, tok, "B3", top_k=2, min_score=0.25)
            hit_b2_abs = retrieve(bank, q_far, tok, "B2", seed=2200, top_k=2, min_score=0.25)
            hit_always = retrieve(bank, q_far, tok, "B3_always", top_k=2, min_score=0.25)
            self.assertTrue(hit_abs.abstained)
            self.assertTrue(hit_b2_abs.abstained)
            self.assertFalse(hit_always.abstained)
            self.assertEqual(hit_always.injected_count, 2)

            loo = leave_one_out_stats(bank)
            self.assertIn("p35", loo)
            self.assertIn("Attempted (L 1.2m/0c, R 5.4m/3c):", format_card(bank.cards[0], 1))

    def test_spatial_grid_pooling_and_audit_five_arms(self):
        tokens = np.arange(4 * 4 * 6, dtype=np.float32).reshape(16, 6)
        self.assertEqual(_pool_spatial_grid(tokens, 4, 4, bins=2).shape, (24,))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm in ("B0", "B1", "B2", "B3", "B3_always"):
                for seed in (2200, 2201):
                    p = root / "eval" / "hang_mug_on_mug_rack" / f"{arm}-{seed}.json"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    win = arm == "B3"
                    p.write_text(json.dumps(dict(
                        task_id="hang_mug_on_mug_rack", arm=arm, seed=seed,
                        final_success=win, ever_success=win,
                        first_success_chunk=120 if win else None,
                        abstained=(arm in ("B2", "B3") and seed == 2201),
                        injected_count=0 if (arm == "B0" or (arm in ("B2", "B3") and seed == 2201)) else 2,
                        top1_score=0.72 if arm not in ("B0", "B1") else None,
                        top2_score=0.65 if arm not in ("B0", "B1") else None,
                        suffix_tokens=0 if arm == "B0" else 185,
                        opening_clean=True, chars_preclose=140, boxes_preclose=1,
                    )))
            rep = audit(root, root / "evidence")
            self.assertEqual(rep["total_files"], 10)
            self.assertEqual(len(rep["arms"]), 5)
            self.assertTrue((root / "evidence" / "summary.csv").exists())
            self.assertTrue((root / "evidence" / "contrasts.csv").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
