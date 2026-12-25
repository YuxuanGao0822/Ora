"""Offline unit tests. Run only on Amax's native Python, with no GPU lease."""
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from .opening_probe_spec import ARMS, CUE, GENERIC, ORACLE, TASKS, injection, opening_metrics, token_audit


class Formats(unittest.TestCase):
    def test_literal_sample_preserves_generated_boundary_whitespace(self):
        from .audit_opening_probe import opening_sample

        tok = SimpleNamespace(decode=lambda ids, **kwargs: "".join({41: " sort", 42: " nuts\n"}[i] for i in ids))
        row = dict(task_id=TASKS[0], seed=2100, arm="P1", prefix=CUE,
                   trace=[dict(ids=[21, 41, 42, 98])])
        sample = opening_sample(row, tok, 98)
        self.assertEqual(sample["generated_first250"], " sort nuts\n")
        self.assertEqual(sample["actual_think_first250"], CUE + " sort nuts\n")

    def test_station_initialization_is_serialized_across_processes(self):
        from . import opening_probe as probe

        ctx = mp.get_context("fork")
        active, peak = ctx.Value("i", 0), ctx.Value("i", 0)
        barrier = ctx.Barrier(6)

        def cold_station():
            with active.get_lock():
                active.value += 1
                peak.value = max(peak.value, active.value)
            sleep(.05)  # Simulate the interval with incomplete cached JPEGs.
            with active.get_lock():
                active.value -= 1

        def worker():
            barrier.wait(timeout=10)
            probe.make_station()

        probe.ROOT.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=probe.ROOT, prefix="test-station-lock-") as tmp:
            with patch.object(probe, "ROOT", Path(tmp)), patch.object(probe, "Station", cold_station):
                processes = [ctx.Process(target=worker) for _ in range(6)]
                try:
                    for process in processes:
                        process.start()
                    for process in processes:
                        process.join(timeout=15)
                        self.assertEqual(process.exitcode, 0)
                finally:
                    for process in processes:
                        if process.is_alive():
                            process.terminate()
                        if process.pid is not None:
                            process.join(timeout=5)
        self.assertEqual(peak.value, 1)
        self.assertEqual(active.value, 0)

    def test_six_exact_arms(self):
        for task in TASKS:
            prompt = "Native task instruction."
            forms = {a: injection(task, a, prompt) for a in ARMS}
            self.assertEqual(forms["P0"], dict(note="", prefix="", suffix="", effective_prompt=prompt))
            self.assertEqual(forms["P1"]["prefix"], CUE)
            for think, user, note in (("P2", "P4", GENERIC), ("P3", "P5", ORACLE[task])):
                self.assertEqual(forms[think]["prefix"], note + "\n")
                self.assertEqual(forms[think]["effective_prompt"], prompt)
                self.assertEqual(forms[user]["prefix"], "")
                self.assertEqual(forms[user]["effective_prompt"], prompt + "\nPrior note: " + note)
                self.assertEqual(forms[think]["note"], forms[user]["note"])
                for forbidden in (CUE, "Notes from earlier attempts", "|", "</think>"):
                    self.assertNotIn(forbidden, forms[think]["prefix"])
        with self.assertRaises(ValueError):
            injection(TASKS[0], "B3", "task")

    def test_frozen_tokenizer_lengths(self):
        from transformers import AutoTokenizer
        model = Path("/data1/workspace/gaoyuxuan2/ora-runtime/models/bf16-88b95839")
        tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        audit = token_audit(tok)
        self.assertEqual(len(audit), 30)
        for row in audit:
            self.assertTrue(row["note_in_28_36"], row)
            self.assertLessEqual(row["prefix_tokens"], 260)
        for task in TASKS:
            rows = {r["arm"]: r for r in audit if r["task_id"] == task}
            self.assertLessEqual(abs(rows["P2"]["note_tokens"] - rows["P3"]["note_tokens"]), 8)
            self.assertEqual(rows["P2"]["note_tokens"], rows["P4"]["note_tokens"])
            self.assertEqual(rows["P3"]["note_tokens"], rows["P5"]["note_tokens"])
        print("TOKEN_AUDIT", audit, flush=True)

    def test_extend_boundary_and_input_immutability(self):
        import torch
        from .cot_injector import extend_opening

        @dataclass
        class Prepared:
            input_ids: object
            position_ids: object
            pixel_values: object

        prepared = Prepared(torch.tensor([11, 12, 13]),
                            torch.tensor([[0, 1, 2], [0, 3, 4], [0, 5, 6]]), object())
        for prefix in ([31], [31, 32], [31, 32, 33]):
            out = extend_opening(prepared, 21, prefix)
            # Prefill plus forced first token equals native prompt + think +
            # the exact entire prefix, without duplicates or lost final token.
            self.assertEqual(out.input_ids.tolist() + [prefix[-1]], [11, 12, 13, 21, *prefix])
            self.assertEqual(out.position_ids[:, 3:].tolist(),
                             [list(range(7, 7 + len(prefix)))] * 3)
            self.assertIs(out.pixel_values, prepared.pixel_values)
            self.assertEqual(out.input_ids.numel() * 3, out.position_ids.numel())
        self.assertEqual(prepared.input_ids.tolist(), [11, 12, 13])
        self.assertEqual(prepared.position_ids.tolist(), [[0, 1, 2], [0, 3, 4], [0, 5, 6]])
        with self.assertRaises(ValueError):
            extend_opening(prepared, 21, [])

    def test_opening_count_boundary(self):
        class Tokenizer:
            def decode(self, ids, **kwargs):
                return "".join({1: "   bbox_2d x ", 2: "</think>", 3: " bbox_2d later", 4: "  "}[i]
                               for i in ids)
        def measure(kind, ids):
            return opening_metrics([dict(kind=kind, ids=[99, *ids, 98]),
                                    dict(kind="action", ids=[10, 11, 12, 13, 14])], Tokenizer(), 98)
        row = measure("text", [1, 2, 3])
        self.assertEqual(row["boxes_preclose"], 1)
        self.assertEqual(row["chars_preclose"], len("bbox_2d x "))
        self.assertTrue(row["opening_clean"])
        self.assertTrue(measure("text", [4, 2])["immediate_close"])
        truncated = measure("truncated", [1])
        self.assertTrue(truncated["truncated"])
        self.assertIsNone(truncated["chars_preclose"])
        self.assertEqual(truncated["raw_boxes_preclose"], 1)
        self.assertFalse(measure("text", [1])["opening_clean"])


class Continuation(unittest.IsolatedAsyncioTestCase):
    async def test_forced_prefix_token_is_not_counted_as_new_text(self):
        import torch
        from serving.sglang.serve import PreparedTurn
        from research.ora_sim.hf_session import HFSession
        from .cot_injector import OpeningSession

        session = object.__new__(OpeningSession)
        session.turn, session.prefix_ids, session.trace = 0, [31, 32], []
        session.protocol = SimpleNamespace(think_token_id=21)
        prepared = PreparedTurn(torch.tensor([11, 12]), torch.tensor([[0, 1]] * 3), None, None)
        mock = AsyncMock(return_value=("text", [32, 41, 42], False))
        with patch.object(HFSession, "generate", mock):
            result = await session.generate(prepared, [0, 1, 0, 1], force=21)
        self.assertEqual(mock.call_args.kwargs["force"], 32)
        self.assertEqual(mock.call_args.args[0].input_ids.tolist(), [11, 12, 21, 31])
        self.assertEqual(result, ("text", [21, 41, 42], False))
        self.assertEqual(session.trace[0]["ids"][1:], [41, 42])
        # The second text/action turn must have no injected prefix or forced token.
        session.turn = 1
        mock = AsyncMock(return_value=("action", [51, 52, 53, 54, 55], False))
        with patch.object(HFSession, "generate", mock):
            await session.generate(prepared, [0, 1, 0, 1], force=None)
        self.assertIs(mock.call_args.args[0], prepared)
        self.assertIsNone(mock.call_args.kwargs["force"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
