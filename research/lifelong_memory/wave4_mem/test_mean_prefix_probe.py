"""CPU tests for the fixed Train mean and the Arena A one-retry protocol."""
import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from multiprocessing.connection import Pipe
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import torch
from safetensors.torch import save_file

from . import eval_arena_a as arena
from . import mean_prefix_probe as probe
from . import wave4_1_1 as w


IMAGES = [b"left", b"right", b"base"]
MODEL = "w411_latent_fail"


def source():
    row = dict(model_name=MODEL, task_id=arena.TASK, seed=2210, split="dev", sha="original",
               decoding="deterministic", reset=True)
    for key in probe.BASELINES:
        row[key] = dict(attempt_tag="attempt1_empty" if key == "attempt1" else key,
                        reset=True, initial_image_sha256=[hashlib.sha256(x).hexdigest() for x in IMAGES],
                        initial_state=[0.] * 20, first_action_tokens=[1, 2, 3, 4, 5],
                        final_success=key == "attempt2_randfail", opening_think="plan</think>lift",
                        opening_new_before_close="plan", total_chunks=768,
                        motion=dict(arm_path_m=[1., 2.], closes=[3, 1]),
                        mem_info=dict(l_mem=49, k_lat=32) if key in probe.BASELINES[2:] else None)
    return row


class TestMean(unittest.TestCase):
    def test_direction_and_average_norm_per_slot(self):
        z = torch.tensor([[[3., 0.], [0., -2.]], [[0., 4.], [6., 0.]]])
        prefix, d = probe.matched_mean(z)
        self.assertEqual(prefix.dtype, torch.float64)
        self.assertEqual(prefix.shape, (1, 2, 2))
        self.assertEqual(d["target_norms"], [3.5, 4.])
        self.assertEqual(d["raw_mean_norms"][0], 2.5)
        expected = torch.tensor([[[2.1, 2.8], [12 / 10**.5, -4 / 10**.5]]], dtype=torch.float64)
        torch.testing.assert_close(prefix, expected, rtol=1e-14, atol=1e-14)
        self.assertAlmostEqual(d["slot_cosine_to_mean"][0][0], .6)
        self.assertAlmostEqual(d["slot_cosine_to_mean"][1][0], .8)
        for sample, value in zip(z.double(), d["cosine_to_mean"], strict=True):
            self.assertAlmostEqual(value, float((expected * sample).sum() / (expected.norm() * sample.norm())))
        self.assertLess(d["max_abs_norm_error"], 1e-14)
        self.assertEqual(d["bf16_norms"], prefix.bfloat16().double().norm(dim=-1)[0].tolist())
        self.assertEqual(probe.matched_mean(z.flip(0))[1]["bf16_sha256"], d["bf16_sha256"])

    def test_accumulation_is_double(self):
        # The middle value vanishes if the sum is computed in float32.
        z = torch.tensor([1e8, 1., -1e8]).reshape(3, 1, 1)
        prefix, d = probe.matched_mean(z)
        self.assertEqual(d["raw_mean_norms"], [1 / 3])
        self.assertAlmostEqual(prefix.item(), 200000001 / 3)

    def test_reject_undefined_slots(self):
        for values in ([1., -1.], [0., 1.], [float("nan"), 1.], [1., float("inf")], []):
            with self.subTest(values=values), self.assertRaises(ValueError):
                probe.matched_mean(torch.tensor(values).view(-1, 1, 1))

    def test_train_pairs_only_and_frozen_embedding_slice(self):
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("gain", torch.ones(()))

            def forward(self, rich, embed):
                self_check.assertFalse(self.training or torch.is_grad_enabled())
                return self.gain * embed(rich["act_slots"])[0, 0].expand(1, 32, -1)

        self_check = self
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for s in [*range(1000, 1025), 1040, 1050, 2200, 2400]:
                for win in (False, True):
                    if win and s == 1040:  # a Train failure without a paired win
                        continue
                    traj = f"trajs/{arena.TASK}/seed-{s}-p{int(win)}"
                    rows.append(dict(task_id=arena.TASK, seed=s, policy_seed=int(win), role="train",
                                     saved_turns=2, final_success=win, prompt="task", traj_dir=traj))
                    if not win and s < 1025:
                        (root / traj).mkdir(parents=True)
                        torch.save(dict(is_win=False, prompt="task", act_slots=torch.full((16, 5), 2)),
                                   root / traj / "rich_exp_v3.pt")
            arena.native.write(root / "bank_index.json", dict(tasks={arena.TASK: rows}))
            save_file({"model.language_model.embed_tokens.weight": torch.arange(3.)[:, None].repeat(1, 4096)},
                      root / "model.safetensors")
            hashes = {}
            for gain, model in enumerate(probe.MODELS, 1):
                cfg = arena.ARENA_MODELS[model]
                folder = root / "checkpoints" / cfg["ckpt"] / cfg.get("subdir", "final")
                folder.mkdir(parents=True)
                torch.save({"gain": torch.tensor(float(gain))}, folder / "rich_encoder.pt")
                with (patch.object(arena, "ROOT", root), patch.object(arena.native, "MODEL", root),
                      patch.object(w, "RichLatentMemoryFormer", return_value=Encoder())):
                    prefix, d = probe.build_prefix(model)
                self.assertEqual([s["seed"] for s in d["sources"]], list(range(1000, 1025)))
                self.assertEqual(d["shape"], [1, 32, 4096])
                self.assertTrue((prefix == 2. * gain).all())
                self.assertEqual(d["checkpoint"], str(folder / "rich_encoder.pt"))
                hashes[model] = d["bf16_sha256"]
            self.assertNotEqual(hashes["cf_dpo_v1_ep1"], hashes[MODEL])
            self.assertNotEqual(hashes["cf_dpo_v1_ep1"], hashes["cf_dpo_v1_final"])

    def test_registered_latents_only_and_no_final_fallback(self):
        for name in ("cf_dpo_v1_ep1", "cf_dpo_v1_final", "cf_dpo_a0_ep1", "cf_dpo_a0_final"):
            self.assertEqual(probe._parse(["--model", name, "--check-only"]).model, name)
        for name in ("base", "w411_memless_fail", "w411_raw_fail"):
            with self.assertRaises(ValueError):
                probe.build_prefix(name)
        with tempfile.TemporaryDirectory() as tmp, patch.object(arena, "ROOT", Path(tmp)):
            final = arena.checkpoint_dir(arena.ARENA_MODELS["cf_dpo_v1_final"])
            final.mkdir(parents=True)
            torch.save({}, final / "rich_encoder.pt")
            with patch.object(w, "RichLatentMemoryFormer"), self.assertRaises(FileNotFoundError):
                probe.build_prefix("cf_dpo_v1_ep1")

    def test_policy_uses_adapter_from_prefix_checkpoint(self):
        model = "cf_dpo_v1_ep1"
        folder = arena.ROOT / "checkpoints/cf_dpo_w411_latent_fail_v1_motor_mean/epoch_1"
        diag = {"checkpoint": str(folder / "rich_encoder.pt")}
        ora, peft = Mock(), Mock()
        base = ora.backend.engine
        engine = peft.from_pretrained.return_value.eval.return_value
        engine.get_input_embeddings.return_value.weight.device = torch.device("cpu")
        modules = {"peft": SimpleNamespace(PeftModel=peft),
                   "research.lifelong_memory.icl.cot_injector": SimpleNamespace(FrozenOra=Mock(return_value=ora))}
        with (patch.dict(sys.modules, modules), patch.object(probe, "Connection"),
              patch.object(probe, "build_prefix", return_value=(torch.zeros(1, 32, 2), diag)),
              patch.object(arena.infra, "receive", return_value=None)):
            asyncio.run(probe._policy(42, model))
        peft.from_pretrained.assert_called_once_with(base, str(folder), is_trainable=False)
        ora.shutdown.assert_called_once()


class TestRetry(unittest.TestCase):
    def test_cli_check_only_never_leases_card(self):
        out = io.StringIO()
        with (patch.dict(os.environ), patch.object(probe, "build_prefix", return_value=(None, {"n_train": 25})),
              patch.object(probe.subprocess, "run") as lease, redirect_stdout(out)):
            probe.main(["--model", MODEL, "--check-only"])
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
            lease.assert_not_called()
        self.assertEqual(json.loads(out.getvalue())["n_train"], 25)

    def test_cli_rejects_repeated_seeds_or_missing_gpu(self):
        for flags in (["--seed", "2210"], ["--gpu", "1"], ["--seed", "2210", "2210", "--gpu", "1"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                probe._parse(["--model", MODEL, *flags])

    def test_source_rejects_unpaired_or_incomplete_dev(self):
        for seed in (1058, 2213, 2400):
            with self.assertRaisesRegex(ValueError, "Dev"):
                probe.source_row(MODEL, seed)
        row = source()
        with patch.object(arena.native, "read", return_value=row):
            self.assertIs(probe.source_row(MODEL, 2210), row)
            for key, changes in [("attempt1", dict(final_success=True)), ("attempt2_empty", dict(reset=False)),
                                 ("attempt2_randfail", dict(attempt_tag="attempt2_failmem")),
                                 ("attempt2_failmem", dict(final_success=None)),
                                 ("attempt2_randfail", dict(initial_state=[1.] * 20)),
                                 ("attempt2_failmem", dict(mem_info={"skipped": "bad"}))]:
                with patch.dict(row[key], changes), self.assertRaises(ValueError):
                    probe.source_row(MODEL, 2210)
            for changes in (dict(attempt2_randfail=None), dict(decoding="sample"), dict(model_name="base")):
                with patch.dict(row, changes), self.assertRaises(ValueError):
                    probe.source_row(MODEL, 2210)

    def test_outputs_separate_and_no_repeat(self):
        args = probe._parse(["--seed", "2210", "--model", MODEL, "--gpu", "1"])
        with (tempfile.TemporaryDirectory() as tmp, patch.object(probe, "ROOT", Path(tmp)),
              patch.object(probe, "source_row", return_value=source())):
            _, _, out = next(probe._jobs(args, "sha"))
            self.assertEqual(out, Path(tmp) / "sha" / MODEL / "seed-2210.json")
            arena.native.write(out, {})
            with self.assertRaises(FileExistsError):
                list(probe._jobs(args, "sha"))

    def test_overlapping_batches_cannot_lease_twice(self):
        first = SimpleNamespace(model=MODEL, seed=[2210, 2211])
        second = SimpleNamespace(model=MODEL, seed=[2215, 2211])
        with (tempfile.TemporaryDirectory() as tmp, patch.object(probe, "ROOT", Path(tmp)),
              patch.object(probe, "source_row", return_value=source())):
            with probe._claim_jobs(first, "sha"):
                with self.assertRaises(BlockingIOError), probe._claim_jobs(second, "sha"):
                    self.fail("overlap accepted")
            with probe._claim_jobs(second, "sha"):
                pass

    def test_missing_action_is_not_a_match(self):
        ref = source()["attempt1"]
        result = probe.compare(dict(ref, first_action_tokens=None, opening_think=None), ref)
        self.assertIsNone(result["fsq_overlap"])
        self.assertIsNone(result["opening_similarity"])

    def test_prefill_failure_releases_session(self):
        ora = SimpleNamespace(stream=SimpleNamespace(session=object()), backend=SimpleNamespace(engine=1, policy=2),
                              start=AsyncMock(return_value={"fresh": True}), close_episode=AsyncMock())

        async def interact(policy, *args):
            await policy.start("task", 0)

        msg = dict(attempt_tag=probe.TAG, spec=dict(model_name=MODEL, decoding="deterministic"))
        with (patch.object(arena, "interact_arena", interact),
              patch.object(w, "prefill_latent_memory", side_effect=RuntimeError("prefill failed")),
              self.assertRaisesRegex(RuntimeError, "prefill failed")):
            asyncio.run(probe.run_retry(ora, None, None, msg))
        ora.close_episode.assert_awaited_once()

    def test_one_native_arena_attempt_with_scripted_cpu_model(self):
        # Real ArenaStation + interact_arena + W411 prefill, with one synthetic
        # chunk, a frozen CPU embedding and no simulator or CUDA calls.
        row = source()
        world = arena.ArenaStation.__new__(arena.ArenaStation)
        world.jpeg = None
        world.suite = SimpleNamespace(cfg={}, resolve_prompt=lambda *a: "task", budget=lambda task: 1)
        world.station = Mock(clock=0.)
        world.station.reset.return_value = dict(prompt="task")
        world.station.capture.return_value = dict(images=IMAGES, state=[0.] * 20)
        done = Future()
        done.set_result({"success": True})
        world.station.submit.return_value = SimpleNamespace(done=done)

        prefix = torch.arange(64.).reshape(1, 32, 2).bfloat16()
        hf = SimpleNamespace(cache=object(), turn=0, _kv=[SimpleNamespace(get_seq_length=lambda: 49)],
                             protocol=SimpleNamespace(stop_token_id=0), trace=[])
        tok = Mock()
        tok.encode.side_effect = lambda text, **kw: [1] * {w.MEM_HDR_TEXT: 10, w.MEM_FTR_TEXT: 7}[text]
        tok.decode.return_value = "plan</think>lift"
        lm = Mock(return_value=SimpleNamespace(past_key_values=hf.cache))
        embedding = torch.nn.Embedding(2, 2, dtype=torch.bfloat16)
        engine = SimpleNamespace(get_input_embeddings=lambda: embedding, model=SimpleNamespace(language_model=lm))
        backend = SimpleNamespace(engine=engine, policy=SimpleNamespace(tokenizer=tok))
        fake_native = SimpleNamespace(torch=SimpleNamespace(cuda=Mock()))
        ora = SimpleNamespace(native=fake_native, backend=backend, stream=None)

        async def start(prompt, seed):
            self.assertEqual((prompt, seed, fake_native.SIM), ("task", 0, (0., 1, 0., 1)))
            ora.stream = SimpleNamespace(session=hf)
            return {"fresh": True}

        async def step(**frame):
            self.assertEqual((hf.turn, hf.resident_tokens, hf.next_position), (0, 49, 49))
            self.assertFalse(backend.adaptive_action_temperature)
            hf.trace.extend([dict(kind="text", ids=[6, 7]), dict(kind="action", ids=[1, 9, 3, 4, 5])])
            return dict(actions=[[0.]], token_ids=hf.trace[1]["ids"])

        async def close():
            ora.stream = None
            return dict(released=True, peak_allocated_gib=0.)

        ora.start, ora.step, ora.close_episode = start, step, close
        parent, child = Pipe()

        def policy():
            with child:
                msg = child.recv()
                self.assertIsNone(msg["fail_pack_path"])
                child.send(asyncio.run(probe.run_retry(ora, prefix, child, msg)))

        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(policy)
            try:
                with parent:
                    result = probe._retry_one(world, parent, row, {}, "sha")
            finally:
                future.result(timeout=5)
        world.station.reset.assert_called_once_with(2210, arena.TASK)
        world.station.submit.assert_called_once()
        lm.assert_called_once()
        torch.testing.assert_close(lm.call_args.kwargs["inputs_embeds"][:, 10:42], prefix)
        self.assertIsNone(ora.stream)
        self.assertTrue(result["recovered"] and result["retry"]["reset"])
        self.assertEqual(result["retry"]["mem_info"], probe.PREFIX_INFO)
        self.assertEqual(result["retry"]["motion"]["arm_path_m"], [0., 0.])
        self.assertEqual(set(result["comparisons"]), set(probe.BASELINES))
        self.assertEqual(result["comparisons"]["attempt1"]["matching_slots"], [1, 3, 4, 5])
        self.assertEqual(result["comparisons"]["attempt1"]["opening_similarity"], 1.)
        self.assertEqual(result["comparisons"]["attempt2_failmem"]["recovery_delta"], 1)
        self.assertEqual(result["comparisons"]["attempt2_randfail"]["recovery_delta"], 0)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
