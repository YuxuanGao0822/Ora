"""CPU unit tests for V2 Action-Outcome Writer, Spatial-Grid Centered Retriever, and Abstention Gate."""
from __future__ import annotations

import json
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .bank import ExperienceBank
from .retriever import (
    _pool_spatial_grid,
    format_card,
    leave_one_out_stats,
    pack_vec,
    retrieve,
    score_bank,
)
from .writer import clean_text, factual_outcome_header, parse_writer_output


class DummyTok:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


class WriterTests(unittest.TestCase):
    def test_preserves_concrete_details_and_strips_only_special_and_bbox(self):
        raw = json.dumps({
            "stage": "release",
            "context": 'Two red mugs beside the rack; right gripper approached `{"bbox_2d": [1,2,3,4], "label": "red mug"}` by its handle.',
            "executed_action": "Lifted the red mug with the right arm and released before hooking the peg.",
            "observed_outcome": "The red mug slipped off the peg and fell onto the tabletop.",
            "lesson": "Confirm the handle hooks solidly over the peg before opening the right gripper, and re-grasp if it slips.",
            "applicability": "Hanging a mug onto a rack peg.",
        })
        parsed = parse_writer_output(raw)
        self.assertEqual(parsed["stage"], "release")
        self.assertIn("red mugs", parsed["context"])
        self.assertIn("right gripper", parsed["context"])
        self.assertNotIn("bbox_2d", parsed["context"])
        self.assertIn("right arm", parsed["executed_action"])
        self.assertIn("re-grasp", parsed["lesson"])
        self.assertNotIn("<think>", clean_text("<think> hello <|im_end|>"))

    def test_factual_outcome_header_separates_lost_success(self):
        self.assertIn("Success", factual_outcome_header(dict(success=True, first_success_chunk=80, total_chunks=768)))
        self.assertIn("lost it", factual_outcome_header(dict(success=False, first_success_chunk=120, total_chunks=768)))
        self.assertIn("did not reach", factual_outcome_header(dict(success=False, first_success_chunk=None, total_chunks=768)))


class RetrieverTests(unittest.TestCase):
    def _make_bank(self, tmp):
        bank = ExperienceBank("hang_mug_on_mug_rack", f"{tmp}/hang.jsonl")
        bg = np.ones(16, dtype=np.float32) * 10.0  # dominant studio background
        deltas = [
            np.array([1, 1, 0, 0] + [0] * 12, dtype=np.float32),
            np.array([-1, -1, 0, 0] + [0] * 12, dtype=np.float32),
            np.array([0, 0, 1, 1] + [0] * 12, dtype=np.float32),
            np.array([0, 0, -1, -1] + [0] * 12, dtype=np.float32),
        ]
        lessons = [
            "Seat the mug handle securely over the left peg before releasing.",
            "Seat the mug handle securely over the left peg before releasing.",  # duplicate lesson to test MMR dedup
            "Re-grasp any mug that falls onto the tabletop before moving to the next mug.",
            "Rotate wrist outward so the handle aligns perpendicular to the peg before lowering.",
        ]
        for i, (d, les) in enumerate(zip(deltas, lessons)):
            bank.add(dict(
                experience_id=f"support/hang_mug_on_mug_rack/B0-{1000+i}/1",
                task_id="hang_mug_on_mug_rack",
                task="hang the mug on the mug rack",
                source_episode=f"support/hang_mug_on_mug_rack/B0-{1000+i}",
                outcome_type="failure",
                stage="release",
                context=f"Scene layout {i} with mug beside rack.",
                executed_action=f"Attempted grasp and hang motion {i}.",
                observed_outcome="Failure (did not reach goal within 768 chunks).",
                lesson=les,
                applicability="Mug hanging.",
                key=dict(k_task=pack_vec(np.ones(8, dtype=np.float32)), k_vis_grid=pack_vec(bg + 0.2 * d)),
            ))
        return bank, bg

    def test_centered_cosine_breaks_background_collapse(self):
        with TemporaryDirectory() as tmp:
            bank, bg = self._make_bank(tmp)
            q = dict(
                k_task=pack_vec(np.ones(8, dtype=np.float32)),
                k_vis_grid=pack_vec(bg + 0.2 * np.array([1, 1, 0, 0] + [0] * 12, dtype=np.float32)),
            )
            scores = score_bank(bank, q)
            self.assertGreater(float(scores[0]), 0.9)
            self.assertLess(float(scores[1]), -0.8)
            loo = leave_one_out_stats(bank)
            self.assertEqual(loo["n"], 4)

    def test_abstention_gate_and_action_outcome_rendering(self):
        tok = DummyTok()
        with TemporaryDirectory() as tmp:
            bank, bg = self._make_bank(tmp)
            # Orthogonal layout -> centered score near 0 -> abstains at min_score=0.25
            q_far = dict(
                k_task=pack_vec(np.ones(8, dtype=np.float32)),
                k_vis_grid=pack_vec(bg + 0.2 * np.array([0, 0, 0, 0, 1, 1, 0, 0] + [0] * 8, dtype=np.float32)),
            )
            hit_abs = retrieve(bank, q_far, tok, "B3", min_score=0.25)
            self.assertTrue(hit_abs.abstained)
            self.assertEqual(hit_abs.suffix, "")
            self.assertEqual(hit_abs.ids, [])

            # Matching layout -> retrieves card 0 with full Action-Outcome fields
            q_near = dict(
                k_task=pack_vec(np.ones(8, dtype=np.float32)),
                k_vis_grid=pack_vec(bg + 0.2 * np.array([1, 1, 0, 0] + [0] * 12, dtype=np.float32)),
            )
            hit = retrieve(bank, q_near, tok, "B3", min_score=0.25, top_k=2)
            self.assertFalse(hit.abstained)
            self.assertEqual(hit.ids[0], "support/hang_mug_on_mug_rack/B0-1000/1")
            self.assertIn("Context:", hit.suffix)
            self.assertIn("Action tried:", hit.suffix)
            self.assertIn("Outcome:", hit.suffix)
            self.assertIn("Lesson:", hit.suffix)
            self.assertIn("Context:", format_card(bank.cards[0], 1))

    def test_spatial_grid_pooling_shape(self):
        tokens = np.arange(4 * 4 * 6, dtype=np.float32).reshape(16, 6)
        pooled = _pool_spatial_grid(tokens, 4, 4, bins=2)
        self.assertEqual(pooled.shape, (24,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
