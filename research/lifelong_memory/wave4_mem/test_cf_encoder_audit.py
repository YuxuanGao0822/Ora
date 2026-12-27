"""CPU tests of the encoder audit and persisted epoch history."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from . import cf_dpo, cf_encoder_audit as audit, wave4_1_1 as w
from . import eval_arena_a as arena


class TinyEncoder(torch.nn.Module):
    def __init__(self, k_lat=32):
        super().__init__()
        self.k_lat = k_lat
        self.out_scale = torch.nn.Parameter(torch.randn(()))

    def forward(self, rich, embed):
        if self.training or torch.is_grad_enabled():
            raise AssertionError("Expected inference mode")
        slot = embed(rich["act_slots"])[0, 0] * self.out_scale
        return slot.expand(1, self.k_lat, -1)


class TestEncoderAudit(unittest.TestCase):
    def test_pairwise_cosine_and_arithmetic_centering(self):
        z = torch.tensor([[[3., 0.]], [[0., 4.]]])
        d = audit.collapse_metrics(z)
        self.assertAlmostEqual(d["mean_slot_l2"], 3.5)
        self.assertAlmostEqual(d["pairwise_cosine_mean"], 0.)
        self.assertAlmostEqual(d["cosine_to_mean"], .7)
        self.assertAlmostEqual(d["residual_energy_fraction"], .5)
        # Three unordered pairs, with exactly one match.
        d = audit.collapse_metrics(z[[0, 0, 1]])
        self.assertEqual(d["n_pairs"], 3)
        self.assertAlmostEqual(d["pairwise_cosine_mean"], 1 / 3)

    def test_bf16_rounding_and_degenerate_directions(self):
        d = audit.collapse_metrics(torch.tensor([[[1.001]], [[1.003]]]))
        self.assertGreater(d["residual_energy_fraction"], 0.)
        self.assertEqual(d["bf16"]["residual_energy_fraction"], 0.)
        d = audit.collapse_metrics(torch.tensor([[[1.]], [[-1.]]]))
        self.assertEqual(d["pairwise_cosine_mean"], -1.)
        self.assertEqual(d["residual_energy_fraction"], 1.)
        self.assertIsNone(d["cosine_to_mean"])
        d = audit.collapse_metrics(torch.zeros(25, 2, 3))
        self.assertIsNone(d["pairwise_cosine_mean"])
        self.assertIsNone(d["residual_energy_fraction"])
        json.dumps(d, allow_nan=False)
        with self.assertRaises(ValueError):
            audit.collapse_metrics(torch.full((2, 3, 4), float("nan")))

    def test_frozen_fsq_token_frequency_and_encoder_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Unit-norm action row 1 occurs four times as often as row 2 (norm 3).
            weights = torch.tensor([0., 1., 3.])[:, None].repeat(1, 4096) / 64
            save_file({"model.language_model.embed_tokens.weight": weights}, root / "model.safetensors")
            pairs = [SimpleNamespace(seed=s, fail=dict(
                task_id=arena.TASK, role="train", policy_seed=7, prompt="task",
                traj_dir=f"trajs/{arena.TASK}/seed-{s}-p7")) for s in range(1000, 1025)]
            rich = dict(prompt="task", is_win=False, act_slots=torch.tensor([[1, 1, 1, 1, 2]] * 16))
            encoder = TinyEncoder()
            with torch.no_grad():
                encoder.out_scale.fill_(.02)
            with (patch.object(arena.native, "MODEL", root), patch.object(arena.native, "read", return_value={}),
                  patch.object(cf_dpo, "training_pairs", return_value=pairs), patch.object(torch, "load", return_value=rich)):
                row = audit.audit_encoder(encoder)
            self.assertTrue(encoder.training)
            self.assertIsNone(encoder.out_scale.grad)
            self.assertAlmostEqual(row["frozen_fsq_token_l2"], 1.4)
            self.assertAlmostEqual(row["mean_slot_l2"], .02)
            self.assertAlmostEqual(row["slot_to_fsq_l2_ratio"], .02 / 1.4)
            self.assertEqual(row["n_pairs"], 300)
            self.assertAlmostEqual(row["pairwise_cosine_mean"], 1.)
            self.assertAlmostEqual(row["residual_energy_fraction"], 0.)

    def test_epoch_history_rereads_each_checkpoint_and_preserves_rng(self):
        def encode(encoder):
            self.assertEqual(encoder.out_scale.device.type, "cpu")
            self.assertFalse(encoder.training or encoder.out_scale.requires_grad)
            return encoder.out_scale.expand(25, 1, 2), [dict(seed=s) for s in range(1000, 1025)], 1.

        with (tempfile.TemporaryDirectory() as tmp, patch.object(w, "RichLatentMemoryFormer", TinyEncoder),
              patch.object(audit.probe, "encode_train_failures", encode)):
            root = Path(tmp)
            before = torch.get_rng_state()
            rows = []
            for epoch in (1, 2):
                path = root / f"epoch_{epoch}" / "rich_encoder.pt"
                path.parent.mkdir()
                torch.save({"out_scale": torch.tensor(epoch * .02)}, path)
                row = audit.append_epoch(root, epoch)
                self.assertAlmostEqual(row["out_scale"], epoch * .02)
                self.assertEqual(row["epoch"], epoch)
                rows.append(row)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            with self.assertRaises(FileNotFoundError):
                audit.append_epoch(root, 3)
            lines = (root / "encoder_collapse_history.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(line) for line in lines], rows)
