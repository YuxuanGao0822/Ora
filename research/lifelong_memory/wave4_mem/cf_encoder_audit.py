"""Read-only encoder diagnostics for the paired Train failures.

Each trajectory is one flattened K x H vector. The residual fraction uses
the arithmetic centroid, sum_i ||z_i - mean(z)||² / sum_i ||z_i||².
Cosines to the fixed prefix use the slot-norm-matched centroid from the
Mean-Prefix probe. The BF16 block rounds individual encodings before
computing pairwise similarity and energy, as in the Phase A interim audit.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import fmean

import torch

from . import mean_prefix_probe as probe


def _geometry(z):
    x = z.double().flatten(1)
    norm = x.norm(dim=1, keepdim=True)
    pairwise = None
    if (norm > 0).all():
        unit = x / norm
        i, j = torch.triu_indices(len(x), len(x), offset=1, device="cpu")
        pairwise = float((unit @ unit.T)[i, j].mean())
    energy = x.square().sum()
    centered = (x - x.mean(dim=0)).square().sum()
    return dict(pairwise_cosine_mean=pairwise,
                residual_energy_fraction=float(centered / energy) if energy > 0 else None)


def collapse_metrics(z):
    """Report undefined directions explicitly if a slot cancels or the scale reaches zero."""
    if z.device.type != "cpu" or z.ndim != 3 or len(z) < 2 or not z.numel() or not torch.isfinite(z).all():
        raise ValueError("Expected finite CPU N x K x H encodings from at least two trajectories")
    z = z.detach().double()
    result = dict(n_train=len(z), n_pairs=math.comb(len(z), 2),
                  mean_slot_l2=float(z.norm(dim=-1).mean()), **_geometry(z),
                  bf16=_geometry(z.bfloat16()))
    try:
        _, diag = probe.matched_mean(z)
    except probe.UndefinedSlotError:
        return dict(**result, cosine_to_mean=None, mean_prefix_status="zero_or_cancelling_slot")
    return dict(**result, cosine_to_mean=fmean(diag["cosine_to_mean"]),
                mean_prefix_status="ok", mean_prefix_bf16_sha256=diag["bf16_sha256"])


def audit_encoder(encoder):
    """Compare mean slot L2 to frozen FSQ token L2 on the same Train transitions.

    This scale check excludes wrapper tokens and measures no policy change.
    """
    was_training = encoder.training
    try:
        z, sources, fsq_l2 = probe.encode_train_failures(encoder.eval())
    finally:
        encoder.train(was_training)
    if not math.isfinite(fsq_l2) or fsq_l2 <= 0:
        raise ValueError("Invalid frozen FSQ embedding scale")
    result = collapse_metrics(z)
    result.update(out_scale=float(encoder.out_scale.detach()), train_seeds=[s["seed"] for s in sources],
                  frozen_fsq_token_l2=fsq_l2, slot_to_fsq_l2_ratio=result["mean_slot_l2"] / fsq_l2)
    return result


def append_epoch(run_dir, epoch):
    """Audit the persisted encoder on CPU without consuming training RNG state."""
    from .wave4_1_1 import RichLatentMemoryFormer

    run_dir = Path(run_dir)
    ckpt = run_dir / f"epoch_{epoch}" / "rich_encoder.pt"
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        encoder = RichLatentMemoryFormer(k_lat=32).requires_grad_(False)
    encoder.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    row = dict(epoch=epoch, checkpoint=str(ckpt), **audit_encoder(encoder))
    line = json.dumps(row, allow_nan=False)
    with (run_dir / "encoder_collapse_history.jsonl").open("a") as out:
        out.write(line + "\n")
    return row
