"""CPU-only tests for paired inference and fail-closed ceiling evidence checks."""
from copy import deepcopy
import itertools
import unittest

import numpy as np

from .audit_ceiling import (ARMS, SEEDS, TASKS, contrast, effect, exact_sign_flip,
                            paired_matrix, validate_row, weights)
from .lifelong_runner import completion
from .opening_probe_spec import injection


def fixture():
    trace = [dict(chunk=i, success=s, wall_s=float(i), physical_s=float(i))
             for i, s in enumerate((False, True, False, True), 1)]
    opened = dict(fresh=True, kv_layers=8, kv_lengths=[0] * 8, gdn_layers=24,
                  turn=0, resident_tokens=0, next_position=0, conv_initialized=0,
                  recurrent_initialized=0, previous_state=0, previous_action=False,
                  repeat_slot=4, next_temperature=None, last_base_temperature=None)
    row = dict(task_id=TASKS[0], seed=2100, arm="C2", sha="a" * 40, policy_seed=0,
               split="episodes", budget=768, termination="task_done", total_chunks=4,
               reset=True, reset_open=opened,
               reset_close=dict(released=True, final=dict(gdn_layers=24, kv_layers=8)),
               prompt="Task.", initial_state=[0.] * 20, initial_image_sha256=["0" * 64] * 3,
               opening_think="bbox_2d first </think> after", opening_kind="text",
               opening_new_before_close="bbox_2d first ", opening_after_close=" after",
               chars_preclose=14, boxes_preclose=1, opening_clean=True, immediate_close=False,
               closed_think=True, truncated=False, first_action=[1, 2, 3, 4, 5],
               motion=dict(closes=[1, 2]), regrasp_count=3, wall_s=5., prefill_ms=40.)
    row.update(injection(TASKS[0], "P5", "Task."), **completion(trace))
    return row, trace


class PairedInference(unittest.TestCase):
    def test_exact_sign_enumeration_including_ties(self):
        values = [0., .1, -.2, .4]
        brute = [sum(x * sign for x, sign in zip(values, signs))
                 for signs in itertools.product((-1, 1), repeat=len(values))]
        expected = sum(abs(x) >= abs(sum(values)) - 1e-12 for x in brute) / len(brute)
        self.assertEqual(exact_sign_flip(values), expected)
        self.assertEqual(exact_sign_flip([0., 0.]), 1.)
        self.assertEqual(exact_sign_flip([1., 1., 1., 1.]), .125)

    def test_bootstrap_shared_seed_columns(self):
        # Opposite task effects cancel in every shared-column resample.
        x = np.vstack((np.arange(20), -np.arange(20)))
        result = effect(x)
        self.assertEqual(result["n"], 40)
        self.assertEqual((result["delta"], result["lo"], result["hi"]), (0., 0., 0.))
        self.assertEqual(result["p_sign_flip"], 1.)

    def test_mask_kept_inside_bootstrap_and_empty_draws_counted(self):
        x = np.full((2, 20), np.nan)
        x[0, 0], x[1, 1] = 3., 9.
        result = effect(x)
        draws = weights(20)
        n = draws[:, 0] + draws[:, 1]
        expected = (3 * draws[n > 0, 0] + 9 * draws[n > 0, 1]) / n[n > 0]
        np.testing.assert_equal([result["lo"], result["hi"]], np.quantile(expected, [.025, .975]))
        self.assertEqual(result["delta"], 6.)
        self.assertEqual(result["bootstrap_empty"], int((n == 0).sum()))
        self.assertGreater(result["bootstrap_empty"], 0)
        blank = effect(np.full((1, 20), np.nan))
        self.assertEqual(blank["n"], 0)
        self.assertIsNone(blank["p_sign_flip"])

    def test_efficiency_pairs_use_joint_final_success(self):
        cells = {}
        for seed in SEEDS:
            for arm in ARMS:
                cells[TASKS[0], seed, arm] = dict(final_success=False, ever_success=False,
                                                 first_success_chunk=None)
        cells[TASKS[0], 2100, "C0"].update(final_success=True, first_success_chunk=10)
        cells[TASKS[0], 2100, "C2"].update(final_success=True, first_success_chunk=8)
        cells[TASKS[0], 2101, "C2"].update(final_success=True, first_success_chunk=1)
        values = paired_matrix(cells, [TASKS[0]], "C2", "C0", "first_success_chunk", True)
        self.assertEqual(np.isfinite(values).sum(), 1)
        self.assertEqual(effect(values)["delta"], -2.)

    def test_nonfinite_values_rejected(self):
        with self.assertRaises(RuntimeError):
            effect([[np.inf]])
        with self.assertRaises(RuntimeError):
            exact_sign_flip([np.nan])


class EvidenceChecks(unittest.TestCase):
    def test_native_completion_and_reset_pass(self):
        row, trace = fixture()
        validate_row(row, trace, row["sha"])
        self.assertEqual(row["first_success_chunk"], 2)
        self.assertEqual(row["sustained_success_chunk"], 4)

    def test_tampered_completion_sha_literal_and_reset_rejected(self):
        original, trace = fixture()
        changes = (("first_success_chunk", 3), ("sha", "b" * 40), ("suffix", "extra"),
                   ("reset", False), ("total_chunks", 3), ("budget", 767), ("chars_preclose", 13))
        for key, value in changes:
            with self.subTest(key=key):
                row = deepcopy(original)
                row[key] = value
                with self.assertRaises(RuntimeError):
                    validate_row(row, trace, original["sha"])
        row = deepcopy(original)
        row["reset_open"]["kv_lengths"][0] = 1
        with self.assertRaises(RuntimeError):
            validate_row(row, trace, original["sha"])

    def test_token_limit_forces_final_failure_but_preserves_ever(self):
        row, trace = fixture()
        row.update(completion(trace, limit=True), termination="token_limit")
        validate_row(row, trace, row["sha"])
        self.assertTrue(row["ever_success"])
        self.assertFalse(row["final_success"])
        self.assertIsNone(row["sustained_success_chunk"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
