"""CPU control tests, plus opt-in Amax checkpoint integration without a GPU."""
from __future__ import annotations

import math
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch

from . import cf_dpo as cf, memless_dpo as md, eval_arena_a as arena, wave4_1_1 as w
from .test_raw_interference_ablation import _tiny_model, _turn


def short_pair(engine):
    policy = engine.policy
    opening = _turn(0, [1, 4, 2, 3, 18])
    actions = [[8, 11, 12, i, 16, 2, 3, 18] for i in (14, 15)]
    packs = [dict(prompt="cpu", obs_by_chunk={1: b"shared"},
                  turns=[dict(kind="text", chunk_idx=1, generated=opening["targets"]),
                         dict(kind="action", chunk_idx=1, generated=ids)]) for ids in actions]
    chosen, rejected = [[opening, _turn(1, ids)] for ids in actions]
    with patch.object(cf, "checked_pair", return_value=packs), \
            patch.object(w, "precompute_episode_inputs", side_effect=[chosen, rejected]), \
            patch.object(w, "prepare_raw_experience_prefix", side_effect=AssertionError), \
            patch.object(w, "prefill_latent_memory", side_effect=AssertionError), \
            patch.object(w, "prefill_raw_experience", side_effect=AssertionError):
        replay = engine.prepare(cf.Pair(dict(seed=1000), {}))
        assert engine.policy is policy
        return md.run_pair(replay)


def policy_stub():
    proto = SimpleNamespace(text_vocabulary_size=6, done_token_id=7, think_token_id=1,
                            route=SimpleNamespace(allowed_token_ids=[1, 7, 8, 9]),
                            action_schedule=[[8 + 2*i, 9 + 2*i] for i in range(5)])
    return SimpleNamespace(protocol=proto, terminal_id=18, terminal_b_id=5)


class ControlTest(unittest.TestCase):
    def test_order_schedule(self):
        pairs = [cf.Pair(dict(seed=i, task_id="sweep"), dict(seed=i, task_id="sweep")) for i in range(25)]
        import random
        a, b, c = [random.Random(i) for i in (42, 43, 44)]
        plan = list(md.batches(pairs))
        self.assertEqual(len(plan), 28)
        for e in range(1, 5):
            native = cf.epoch_plan(pairs, a, negative_rng=b, dropout_rng=c)
            self.assertEqual([p for epoch, batch in plan if epoch == e for p in batch],
                             [p for p, _, _ in native])

    def test_only_two_branches(self):
        seen = []
        def run(branch, *, backward, **kwargs):
            seen.append((branch, backward))
            return dict(fsq_nll=1., route_nll=.02, text_nll=.05, fsq_init_nll=1.1,
                        act_nll=1., n_fsq=10, n_route=2, n_text=3, n_fsq_init=5,
                        n_act=10, eligible_init=True)
        res = md.run_pair(run)
        self.assertEqual(seen, [(b, v) for v in (False, True) for b in md.BRANCHES])
        self.assertEqual(res["grad_weights"]["fbc"]["chosen"], [1., 1., .25, 0.])
        self.assertEqual(res["grad_weights"]["dpo_traj"]["chosen"], [.4, 0., 0., 0.])
        self.assertEqual(res["grad_weights"]["dpo_init"]["chosen"], [0., 0., 0., .02])
        self.assertAlmostEqual(res["loss"], 1.0325 + .06 * math.log(2))
        self.assertFalse({"memory_gap", "ct"} & res.keys())
        with self.assertRaises(ValueError):
            cf.backward_pair(run, None, cf.Objective(), memless=True)
        with self.assertRaises(ValueError):
            cf.backward_pair(run, None, md.OBJ, memless=True, drop=True)

    def test_cpu_hybrid_empty(self):
        from research.ora_followup.rl_native.timing import kernels
        with torch.random.fork_rng(devices=[]), kernels("baseline_eager", False):
            torch.random.default_generator.manual_seed(21)
            engine = cf.W411Replay.__new__(cf.W411Replay)
            engine.model, engine.policy, engine.session = _tiny_model(), policy_stub(), None
            engine.encoder, engine.cfg = None, md.CFG
            metrics = short_pair(engine)
            self.assertTrue(math.isfinite(metrics["loss"]) and metrics["init_active"])
            norm = torch.nn.utils.clip_grad_norm_(engine.model.parameters(), math.inf, error_if_nonfinite=True)
            self.assertGreater(float(norm), 0.)

    def test_eval_paths(self):
        for i in [1, 2, 3, 4, None]:
            cfg = arena.ARENA_MODELS[f"memless_dpo_ep{i}" if i else "memless_dpo_final"]
            self.assertEqual(cfg["rep"], "none")
            self.assertEqual(arena.checkpoint_dir(cfg), arena.ROOT / "checkpoints" / md.RUN /
                             (f"epoch_{i}" if i else "final"))

    @unittest.skipUnless(os.environ.get("ORA_MEMLESS_CPU_CHECK") == "1", "Amax checkpoint check")
    def test_real_adapter_replay_and_arena_reload(self):
        from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
        from transformers import Qwen3_5ForConditionalGeneration
        from research.ora_followup.rl_native.timing import kernels
        from .train import projection_names
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")

        def base():
            return Qwen3_5ForConditionalGeneration.from_pretrained(
                str(w.native.MODEL), local_files_only=True, token=False, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False,
            ).requires_grad_(False).eval()

        def loader(arm, *, dropout):
            self.assertEqual((arm, dropout), ("all_lm", 0.))
            model = base()
            names = projection_names(model, arm)
            self.assertEqual(len(names), 152)
            cfg = LoraConfig(r=16, lora_alpha=32, target_modules=names, lora_dropout=dropout,
                             bias="none", task_type="CAUSAL_LM")
            return get_peft_model(model, cfg, autocast_adapter_dtype=True).eval(), policy_stub(), None

        with patch.object(w, "load_trainable_ora", loader), kernels("baseline_eager", False):
            engine = cf.W411Replay(SimpleNamespace(model=md.SOURCE, init_mode="checkpoint"))
            self.assertIsNone(engine.encoder)
            params, = list(engine.groups())
            self.assertEqual(sum(p.numel() for p in params["params"]), 18_112_512)
            src = cf.adapter_state(w.ROOT / "checkpoints" / md.SOURCE / "final")
            got = get_peft_model_state_dict(engine.model, save_embedding_layers=False)
            self.assertEqual(src.keys(), got.keys())
            self.assertTrue(all(torch.equal(v, got[k]) for k, v in src.items()))
            metrics = short_pair(engine)
            norm = float(torch.nn.utils.clip_grad_norm_(params["params"], math.inf, error_if_nonfinite=True))
            self.assertGreater(norm, 0)
            self.assertTrue(math.isfinite(metrics["loss"]))
            print("CPU 9B synthetic two-turn pair", metrics["loss"], "LoRA grad norm", norm, flush=True)
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "epoch_1"
                engine.save(path)
                self.assertFalse((path / "rich_encoder.pt").exists())
                loaded = PeftModel.from_pretrained(base(), str(path), is_trainable=False).eval()
                state = get_peft_model_state_dict(loaded, save_embedding_layers=False)
                self.assertEqual(state.keys(), src.keys())
                self.assertTrue(all(torch.equal(src[k], state[k].float()) for k in src))
                self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
