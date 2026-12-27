"""CPU tests using the native HFSession generator with a scripted model."""
import random
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import torch

from research.ora_sim.hf_session import HFSession
from . import cfg_probe as cfg
from . import eval_arena_a as arena
from . import wave4_1_1 as w
from .cfg_probe import PairedDecode, guided_logits


OBS = SimpleNamespace(input_ids=torch.tensor([6, 7]), position_ids=torch.arange(2).expand(3, -1),
                      pixel_values=None)
RULE = (0., 1, 0., 1)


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


def prefill(hf, tokens, shift):
    hf.resident_tokens, hf.next_position = tokens, shift
    hf.cache.layer.size = tokens


def session(engine, memory, prefix=(0, 0)):
    cfg = SimpleNamespace(max_context_tokens=128, max_text_tokens=20, newline_token_id=4)
    protocol = SimpleNamespace(vocabulary_size=18, text_vocabulary_size=5, stop_token_id=2,
                               done_token_id=3, action_schedule=[(i, i + 1) for i in range(8, 18, 2)])
    hf = HFSession(engine, cfg, protocol, None, (5, 6), str(memory), 0)
    hf._rng = torch.Generator()
    hf._route = torch.tensor([1, 3, 8, 9])
    hf._slots = [torch.tensor(s) for s in protocol.action_schedule]
    hf.cache = SimpleNamespace(layer=Layer(0), memory=memory, events=[])
    hf._kv = [hf.cache.layer]
    prefill(hf, *prefix)
    return hf


class TestCfgProbe(unittest.IsolatedAsyncioTestCase):
    def test_cli(self):
        args = ["--model", "w411_raw_fail", "--seed", "2201", "--alpha", "0", "--gpu"]
        self.assertEqual(cfg._parse([*args, "1"]).contrast, "empty")
        for gpu in (1, 3, 4, 5, 6):
            parsed = cfg._parse([*args, str(gpu), "--contrast", "rand"])
            self.assertEqual((parsed.gpu, parsed.contrast), (gpu, "rand"))

    def test_support(self):
        mem, empty = torch.tensor([2., 3., 8.]), torch.tensor([9., 1., 2.])
        legal = torch.tensor([1, 2])
        self.assertIs(guided_logits(mem, empty, legal, 0), mem)
        self.assertEqual(guided_logits(mem, empty, legal, 0.5).tolist(), [2., 4., 11.])
        self.assertEqual(mem.tolist(), [2., 3., 8.])

    async def test_two_sessions_native_sampling(self):
        engine = Engine()
        # (KV rows, M-RoPE span). Latent prefixes match, raw offsets can
        # have either sign and must be kept separate from the KV difference.
        cases = [("empty", 7, 3, 0, 0), ("rand", 7, 7, 7, 7),
                 ("rand", 7, 3, 11, 5), ("rand", 7, 3, 6, 4)]
        for contrast, n, p, ns, ps in cases:
            with self.subTest(contrast=contrast, tokens=ns, shift=ps):
                mem, shadow = session(engine, True), session(engine, False, (ns, ps))
                original = mem._sample
                with PairedDecode(mem, shadow, 1., contrast=contrast).attached() as pair:
                    prefill(mem, n, p)  # Arena prefills after opening both sessions.
                    self.assertEqual(await mem.generate(OBS, RULE, force=1), ("text", [1, 2], False))
                    self.assertEqual(pair.rows, [])
                    action = await mem.generate(OBS, RULE, guard=[4, 9, 11, 13, 15, 17])
                    self.assertEqual(action, ("action", [9, 11, 13, 15, 16], True))
                    trace = pair.diagnostics()
                    self.assertEqual(trace["contrast"], contrast)
                    self.assertEqual((trace["prefix_tokens"], trace["position_shift"]), (n, p))
                    self.assertEqual((trace["shadow_prefix_tokens"], trace["shadow_position_shift"]), (ns, ps))
                    self.assertEqual((trace["prefix_diff"], trace["offset"]), (n - ns, p - ps))
                    self.assertEqual(trace["cfg_mem_flips"], 5)
                    self.assertEqual(trace[f"mem_{contrast}_flips"], 0)
                    self.assertGreater(trace["slots"][0][f"kl_mem_{contrast}_nats"], 0)
                    self.assertTrue(pair.rows[-1]["guard_fired"])
                    self.assertEqual((mem.turn, shadow.turn), (2, 2))
                    self.assertEqual((mem.resident_tokens, shadow.resident_tokens), (n + 5, ns + 5))
                    self.assertEqual((mem.next_position, shadow.next_position), (p + 5, ps + 5))
                    for (ids, pos), (sids, spos) in zip(mem.cache.events, shadow.cache.events, strict=True):
                        self.assertEqual(ids, sids)
                        self.assertEqual((torch.tensor(pos) - (p - ps)).tolist(), spos)
                self.assertEqual(mem._sample, original)
                await mem.close()
                self.assertIsNotNone(shadow.cache)
                await shadow.close()

    async def test_alpha_zero_matches_unguided_history(self):
        async def decode(hf):
            return [await hf.generate(OBS, RULE, force=1),
                    await hf.generate(OBS, RULE, guard=[4, 8, 10, 12, 14, 16])]

        engine = Engine()
        baseline = session(engine, True, (7, 3))
        expected = await decode(baseline)
        for contrast, prefix in [("empty", (0, 0)), ("rand", (11, 5))]:
            mem, shadow = session(engine, True, (7, 3)), session(engine, False, prefix)
            with PairedDecode(mem, shadow, 0., contrast=contrast).attached() as pair:
                self.assertEqual(await decode(mem), expected)
                self.assertEqual(mem.cache.events, baseline.cache.events)
                self.assertEqual(mem.tokens, baseline.tokens)
                self.assertEqual(pair.diagnostics()["cfg_mem_flips"], 0)

    async def test_reject_alignment_drift_and_shadow_overflow(self):
        engine = Engine()
        for field in ("next_position", "resident_tokens"):
            mem, shadow = session(engine, True, (7, 3)), session(engine, False, (11, 5))
            with PairedDecode(mem, shadow, 1., contrast="rand").attached():
                await mem.generate(OBS, RULE, force=1)
                setattr(shadow, field, getattr(shadow, field) + 1)
                with self.assertRaisesRegex(RuntimeError, "alignment"):
                    await mem.generate(OBS, RULE)
        mem, shadow = session(engine, True, (7, 3)), session(engine, False, (127, 5))
        with PairedDecode(mem, shadow, 1., contrast="rand").attached():
            with self.assertRaisesRegex(RuntimeError, "shadow exceeds"):
                await mem.generate(OBS, RULE)
            self.assertEqual(mem.cache.events, [])

    async def test_rand_retry_uses_arena_pool_seed_and_prefill(self):
        eligible = [dict(seed=s, policy_seed=1, saved_turns=2, final_success=False, traj_dir=f"train/{s}")
                    for s in (1049, 1001, 1002)]
        rows = [dict(eligible[0], seed=1050), dict(eligible[0], saved_turns=1),
                dict(eligible[0], final_success=True), *eligible]
        index = {"tasks": {arena.TASK: rows}}
        cfg._rand_fail_pool.cache_clear()
        self.addCleanup(cfg._rand_fail_pool.cache_clear)
        with patch.object(arena.native, "read", return_value=index):
            self.assertEqual(cfg._rand_fail_pool(), eligible)

        async def interact(ora, *args):
            await ora.start("prompt", 0)
            prefill(ora.stream.session, 7, 3)
            await ora.stream.session.generate(OBS, RULE)
            await ora.close_episode()

        async def close():
            await ora.stream.session.close()
            ora.stream = None

        for seed, rep in [(2201, "latent"), (2202, "raw_full")]:
            engine = Engine()
            mem, shadow = session(engine, True), session(engine, False)
            stream = SimpleNamespace(session=shadow, opened=True, _open=AsyncMock())
            backend = SimpleNamespace(engine=engine, policy=object(), open_session=AsyncMock(return_value=stream))
            start = AsyncMock()
            ora = SimpleNamespace(start=start, stream=SimpleNamespace(context=None, session=mem),
                                  backend=backend, close_episode=close)
            encoder = Mock(return_value="z")
            msg = dict(attempt_tag="attempt2_failmem", spec=dict(seed=seed, contrast="rand", alpha=0))
            with (patch.object(arena, "interact_arena", interact),
                  patch.object(w, "load_or_build_rich_experience", return_value="rich") as load,
                  patch.object(w, "prepare_raw_experience_prefix", return_value="raw") as prepare,
                  patch.object(w, "prefill_latent_memory", side_effect=lambda *a, **kw: prefill(a[2], 7, 7)) as lat,
                  patch.object(w, "prefill_raw_experience", side_effect=lambda *a, **kw: prefill(a[1], 11, 5)) as raw):
                trace = await cfg.run_retry(ora, encoder, dict(rep=rep, video_budget=512), None, msg)
            pick = random.Random(seed * 97 + 13).choice(eligible)
            load.assert_called_once_with(engine, backend.policy, pick)
            self.assertEqual((trace["rand_seed"], trace["rand_source_traj"]), (pick["seed"], pick["traj_dir"]))
            if rep == "latent":
                lat.assert_called_once_with(engine, backend.policy, shadow, "z", with_grad=False)
            else:
                prepare.assert_called_once_with(backend.policy, "rich", video_budget=512)
                raw.assert_called_once_with(engine, shadow, "raw", with_grad=False)
            self.assertIs(ora.start, start)
            self.assertIsNone(mem.cache)
            self.assertIsNone(shadow.cache)

    def test_reject_cache_alias(self):
        engine = Engine()
        mem, empty = session(engine, True), session(engine, False)
        empty.cache = mem.cache
        with self.assertRaises(ValueError):
            PairedDecode(mem, empty, 1.)

    def test_reject_missing_or_unexpected_shadow_prefix(self):
        engine = Engine()
        mem = session(engine, True)
        with self.assertRaises(ValueError):
            PairedDecode(mem, session(engine, False), 1., contrast="rand")
        with self.assertRaises(ValueError):
            PairedDecode(mem, session(engine, False, (7, 3)), 1.)
