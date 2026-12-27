"""CPU tests using the native HFSession generator with a scripted model."""
import unittest
from types import SimpleNamespace

import torch

from research.ora_sim.hf_session import HFSession
from .cfg_probe import PairedDecode, guided_logits


class Layer:
    def __init__(self, size):
        self.size = size

    def get_seq_length(self):
        return self.size

    def crop(self, delta):
        self.size += delta


class Engine:
    def get_input_embeddings(self):
        return SimpleNamespace(weight=torch.empty(0))

    def __call__(self, input_ids, position_ids, past_key_values, **kwargs):
        cache = past_key_values
        cache.layer.size += input_ids.numel()
        cache.events.append((input_ids.tolist(), position_ids.tolist()))
        logits = torch.full((1, 1, 18), -7.0)
        # Both branches prefer the first token of every FSQ slot. The
        # weaker margin of the memory branch lets CFG flip all five.
        logits[..., 8::2] = 1 if cache.memory else 4
        logits[..., 9::2] = 0
        # Applying CFG to text would incorrectly suppress the stop token.
        logits[..., 2] = 10 if cache.memory else 40
        return SimpleNamespace(logits=logits, past_key_values=cache)


def session(engine, memory):
    cfg = SimpleNamespace(max_context_tokens=128, max_text_tokens=20, newline_token_id=4)
    protocol = SimpleNamespace(vocabulary_size=18, text_vocabulary_size=5, stop_token_id=2,
                               done_token_id=3, action_schedule=[(i, i + 1) for i in range(8, 18, 2)])
    hf = HFSession(engine, cfg, protocol, None, (5, 6), str(memory), 0)
    hf._rng = torch.Generator()
    hf._route = torch.tensor([1, 3, 8, 9])
    hf._slots = [torch.tensor(s) for s in protocol.action_schedule]
    # Raw video consumes more KV rows than M-RoPE positions.
    hf.next_position, hf.resident_tokens = (3, 7) if memory else (0, 0)
    hf.cache = SimpleNamespace(layer=Layer(hf.resident_tokens), memory=memory, events=[])
    hf._kv = [hf.cache.layer]
    return hf


class TestCfgProbe(unittest.IsolatedAsyncioTestCase):
    def test_support(self):
        mem, empty = torch.tensor([2., 3., 8.]), torch.tensor([9., 1., 2.])
        legal = torch.tensor([1, 2])
        self.assertIs(guided_logits(mem, empty, legal, 0), mem)
        self.assertEqual(guided_logits(mem, empty, legal, 0.5).tolist(), [2., 4., 11.])
        self.assertEqual(mem.tolist(), [2., 3., 8.])

    async def test_two_sessions_native_sampling(self):
        engine = Engine()
        mem, empty = session(engine, True), session(engine, False)
        obs = SimpleNamespace(input_ids=torch.tensor([6, 7]), position_ids=torch.arange(2).expand(3, -1),
                              pixel_values=None)
        rule = (0., 1, 0., 1)
        original = mem._sample
        with PairedDecode(mem, empty, 1.).attached() as pair:
            self.assertEqual(await mem.generate(obs, rule, force=1), ("text", [1, 2], False))
            self.assertEqual(pair.rows, [])
            guard = [4, 9, 11, 13, 15, 17]
            action = await mem.generate(obs, rule, guard=guard)
            self.assertEqual(action, ("action", [9, 11, 13, 15, 16], True))
            self.assertEqual(pair.diagnostics()["cfg_mem_flips"], 5)
            self.assertTrue(pair.rows[-1]["guard_fired"])
            self.assertEqual((mem.turn, empty.turn), (2, 2))
            self.assertEqual((mem.resident_tokens, empty.resident_tokens), (12, 5))
            self.assertEqual((mem.next_position, empty.next_position), (8, 5))
            for (ids, pos), (other_ids, other_pos) in zip(mem.cache.events, empty.cache.events, strict=True):
                self.assertEqual(ids, other_ids)
                self.assertEqual((torch.tensor(pos) - 3).tolist(), other_pos)
        self.assertEqual(mem._sample, original)
        await mem.close()
        self.assertIsNotNone(empty.cache)
        await empty.close()

    def test_reject_cache_alias(self):
        engine = Engine()
        mem, empty = session(engine, True), session(engine, False)
        empty.cache = mem.cache
        with self.assertRaises(ValueError):
            PairedDecode(mem, empty, 1.)
