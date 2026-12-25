"""CPU-only checks: fixed design, native completion and actual relay behavior."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import ceiling_test as ceiling
from . import lifelong_runner as native
from .opening_probe_spec import injection


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return "Opening </think>" if ids else ""


class MockOra:
    def __init__(self):
        self.backend = SimpleNamespace(policy=SimpleNamespace(tokenizer=Tokenizer()))
        self.native = SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)))
        self.stream = SimpleNamespace(session=SimpleNamespace(
            protocol=SimpleNamespace(stop_token_id=90, done_token_id=91), prefill_ms=12,
            trace=[dict(kind="text", ids=[1, 2], prefill=False),
                   dict(kind="action", ids=[3, 4, 5, 6, 7], prefill=False)]))
        self.done = False
        self.calls = []

    async def open_motor(self, *args):
        self.calls.append(args)
        return dict(fresh=True, kv_layers=8, gdn_layers=24)

    async def step(self, **frame):
        return dict(actions=[[0]*20])

    async def relay(self, update, frame):
        self.calls.append(update)

    async def close_episode(self):
        return dict(released=True, peak_allocated_gib=1)


class Wire:
    def __init__(self, frame):
        self.replies = iter([dict(frame=frame, update="new"), dict(outcome=None, last=frame)])
        self.sent = []

    def send(self, value):
        self.sent.append(value)

    def poll(self, timeout):
        return True

    def recv(self):
        return next(self.replies)


class CeilingTests(unittest.TestCase):
    def test_design_and_exact_literals(self):
        rows = ceiling.design("sha")
        self.assertEqual(len(rows), 180)
        self.assertEqual(len({(r['task_id'], r['seed'], r['arm']) for r in rows}), 180)
        self.assertFalse(set(ceiling.SEEDS) & set(range(1000, 1020)))
        self.assertFalse(set(ceiling.SEEDS) & set(range(2000, 2020)))
        self.assertEqual(set(ceiling.PROBE_ARMS.values()), {'P0', 'P4', 'P5'})
        for arm, probe in ceiling.PROBE_ARMS.items():
            form = injection(ceiling.TASKS[0], probe, 'task')
            self.assertEqual(form['prefix'], '')
            self.assertEqual(form['effective_prompt'], 'task'+form['suffix'])

    def test_completion_loss_and_limit(self):
        trace = [dict(success=s, physical_s=i, wall_s=i*2) for i, s in enumerate([False, True, False, True], 1)]
        result = native.completion(trace)
        self.assertEqual((result['first_success_chunk'], result['sustained_success_chunk']), (2, 4))
        self.assertEqual(result['time_to_first_success_s'], 4)
        self.assertFalse(native.completion(trace, True)['final_success'])
        self.assertTrue(native.completion(trace[:-1])['ever_success'])
        self.assertFalse(native.completion(trace[:-1])['final_success'])

    def test_closed_loop_suffix_and_reset(self):
        frame = dict(state=[0.]*20, images=[b'a', b'b', b'c'])
        for arm, probe in ceiling.PROBE_ARMS.items():
            ora, wire = MockOra(), Wire(frame)
            asyncio.run(ceiling.interact(ora, wire, dict(task_id=ceiling.TASKS[0], arm=arm), 'task', frame))
            result = wire.sent[-1]
            self.assertEqual(ora.calls[0], (injection(ceiling.TASKS[0], probe, 'task')['effective_prompt'], '', 'think'))
            self.assertEqual(ora.calls[1], 'new')
            self.assertEqual(len(wire.sent), 3)
            self.assertTrue(result['reset'])
            self.assertTrue(result['opening_clean'])
            self.assertEqual(result['reasoning_turns'], 1)
            self.assertEqual(result['initial_state'], frame['state'])
            self.assertEqual(len(result['initial_image_sha256']), 3)

    def test_resume_skips_only_complete_matching_cells(self):
        ceiling.ROOT.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=ceiling.ROOT) as tmp, patch.object(ceiling, 'ROOT', Path(tmp)):
            rows = ceiling.design('sha')[:2]
            self.assertEqual(ceiling.pending(rows), rows)
            row = dict(rows[0], reset=True, budget=768, total_chunks=1)
            path = ceiling.destination(row)
            native.write(path, row)
            with self.assertRaises(RuntimeError):
                ceiling.pending(rows)
            native.write(ceiling.ROOT / 'chunk_log' / path.relative_to(ceiling.ROOT), [dict(success=False)])
            self.assertEqual(ceiling.pending(rows), rows[1:])
            row['sha'] = 'other'
            native.write(path, row)
            with self.assertRaises(RuntimeError):
                ceiling.pending(rows)


if __name__ == '__main__':
    unittest.main(verbosity=2)
