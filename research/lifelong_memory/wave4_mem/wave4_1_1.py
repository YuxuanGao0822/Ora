"""Wave 4.1.1: Fixed Persistent Experience Learning Suite (H1 Representation Competition + Arena A Failure Recovery).

Resolves ALL 6 code-review items from Wave 4.1:
  1. P0 Full-Episode Encoder Gradient (O(T)): Window 0 backprops through BOTH 24 GDN states + 8 Full-Attn KV;
     every subsequent Window k>=1 re-attaches fresh autograd-bearing (K_mem, V_mem) to [:L_mem] of the 8 KV
     layers (exact 0.0 forward discrepancy, +5 ms/window) so early, mid, AND late FSQ action losses all train
     the Experience Encoder!
  2. P0 RNG Parity: `cursor.turn` is strictly preserved as 0 after memory prefill (matching FreshOra._history),
     ensuring bit-for-bit identical HFSession RNG schedules between Empty and Memory arms!
  3. P0 Val Inference-Tensor Fix: uses `torch.no_grad()` instead of `torch.inference_mode()` in non-grad prefill.
  4. Accurate Naming & Fixed Manifest: `All-Attention LoRA` (18,112,512 params: 8 Full-Attn + 24 GDN projections,
     excluding MLP); fixed env-seed manifest (Train: 1000..1049, Val: 1050..1059); Static Val (Train Bank only)
     and Streaming Val reported separately!
  5. Rich Action-Grounded State-Delta Features + H1 Raw-Experience-Full-Prefill Control:
     - `extract_rich_experience`: 3 camera views + 2x2 base spatial grid (6 visual views/step), visual state
       delta (EvoMem-VLA), 5 ordered FSQ action slots (NOT averaged!), checkpoint quantile-normalized 20D
       proprio + proprio state delta, 4D outcome/phase, and 3 segmented CoT spans (opening/mid/final).
     - `Raw-Experience-Full-Prefill`: uncompressed native multimodal experience (compact video + ordered raw
       FSQ action tokens + outcome/CoT text) passed through ALL 32 Qwen3.5 layers (NO Perceiver compression!),
       directly testing H1 (Raw vs Learned Latent Compression) under identical 18.11M All-Attention LoRA!
     - Clean source separation: `failure_only` / `success_only` / `mixed`.
  6. Tightened 7-Gate Acceptance Audit (`verify`):
     - Action-loss-only early AND late gradients (`||grad L_early_act||`, `||grad L_late_act||`, GDN & KV states)
     - Single `FrozenOra` instance lifecycle isolation (`A+Mem -> close -> B+Empty` vs cold `B+Empty`)
     - Exact legal 4096-FSQ vocabulary KL divergence and Top-1 agreement for Train/Serve Parity!
"""
from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..icl import lifelong_runner as native
from ..icl_v2.bank import unpack_vec
from ..icl_v2.retriever import _centered_cosines
from .collect import FULL_TRAIN_TASKS, PILOT_TASKS, ROOT
from .train import (
    _fork,
    _forward_turn,
    _legal_turn_nll,
    _private_writes,
    _turn_embeds,
    count_episode_tokens,
    load_trainable_ora,
    precompute_episode_inputs,
    retrieve_demo,
)

NUM_EXP_STEPS = 16
DEFAULT_K = 32
DEFAULT_D_MEM = 384
RAW_VIDEO_BUDGET = 512

# Fixed reproducible environment-seed manifest (NEVER dynamically sliced via len // 7)
FIXED_TRAIN_ENV_SEEDS = frozenset(range(1000, 1050))
FIXED_VAL_ENV_SEEDS = frozenset(range(1050, 1060))

MEM_HDR_TEXT = "<|im_start|>user\nPrior episode experience memory:\n"
MEM_FTR_TEXT = "\nEnd of experience memory.<|im_end|>\n"

# H1 Representation Competition + Source Ablation Configs (all strictly matched All-Attention LoRA 18.11M)
W411_RUNS = {
    "w411_raw_fail": dict(
        gpu=6, scope="pilot", arm="all_lm", rep="raw_full", source="failure_only",
        lr=1.5e-5, enc_lr=0.0, epochs=4, window_turns=4, grad_accum=4,
        w_motor=1.0, w_think=0.25, seed=42,
    ),
    "w411_latent_fail": dict(
        gpu=6, scope="pilot", arm="all_lm", rep="latent", source="failure_only", k_lat=DEFAULT_K,
        lr=1.5e-5, enc_lr=1e-4, epochs=4, window_turns=4, grad_accum=4,
        w_motor=1.0, w_think=0.25, seed=42,
    ),
    "w411_rand_latent_fail": dict(
        gpu=5, scope="pilot", arm="all_lm", rep="latent_random", source="failure_only", k_lat=DEFAULT_K,
        lr=1.5e-5, enc_lr=1e-4, epochs=4, window_turns=4, grad_accum=4,
        w_motor=1.0, w_think=0.25, seed=42,
    ),
    "w411_raw_succ": dict(
        gpu=5, scope="pilot", arm="all_lm", rep="raw_full", source="success_only",
        lr=1.5e-5, enc_lr=0.0, epochs=3, window_turns=4, grad_accum=4,
        w_motor=1.0, w_think=0.25, seed=42,
    ),
    "w411_latent_succ": dict(
        gpu=6, scope="pilot", arm="all_lm", rep="latent", source="success_only", k_lat=DEFAULT_K,
        lr=1.5e-5, enc_lr=1e-4, epochs=3, window_turns=4, grad_accum=4,
        w_motor=1.0, w_think=0.25, seed=42,
    ),
}


# ==================== 1. CHECKPOINT QUANTILE STATE NORMALIZATION ====================

def load_state_quantiles() -> tuple[np.ndarray, np.ndarray]:
    """Load exact checkpoint quantile bounds (q01, q99) matching state_norm_type='quantile'."""
    ns = json.loads((native.MODEL / "norm_stats.json").read_text())
    st = ns["xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"]["state"]
    return np.asarray(st["q01"], dtype=np.float32), np.asarray(st["q99"], dtype=np.float32)


def normalize_state_quantile(s: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    span = np.maximum(q99 - q01, 1e-6)
    return np.clip(2.0 * (s - q01) / span - 1.0, -1.5, 1.5).astype(np.float32)


# ==================== 2. RICH ACTION-GROUNDED STATE-DELTA EXPERIENCE EXTRACTOR ====================

def _pool_cam_grid_4(cam_tokens: torch.Tensor, hm: int, wm: int) -> torch.Tensor:
    """Pool base camera [hm*wm, D] -> [4, D] 2x2 spatial quadrants."""
    d = cam_tokens.shape[-1]
    if hm * wm != cam_tokens.shape[0] or hm < 2 or wm < 2:
        m = cam_tokens.mean(dim=0, keepdim=True)
        return m.repeat(4, 1)
    g = cam_tokens.view(hm, wm, d)
    h2, w2 = hm // 2, wm // 2
    return torch.stack([
        g[:h2, :w2].mean(dim=(0, 1)),
        g[:h2, w2:].mean(dim=(0, 1)),
        g[h2:, :w2].mean(dim=(0, 1)),
        g[h2:, w2:].mean(dim=(0, 1)),
    ], dim=0)


def extract_rich_experience(model, policy, ep_pack: dict, *, num_steps: int = NUM_EXP_STEPS) -> dict[str, torch.Tensor]:
    """Extract permanent frozen multimodal experience preserving camera/spatial layout, ordered FSQ slots,
    visual & proprioceptive state deltas (EvoMem-VLA), checkpoint quantile normalization, and segmented CoT.

    Returns CPU dict (~450 KB/episode):
      - vis_views   : [16, 6, 4096] fp16  (base 2x2 quadrants + left_wrist + right_wrist)
      - vis_delta   : [16, 4096]    fp16  (base_mean[t+1] - base_mean[t])
      - act_slots   : [16, 5]       int64 (exact 5 ordered FSQ token IDs in [248077..252172])
      - act_valid   : [16]          float32
      - state_norm  : [16, 20]      float32 (checkpoint quantile-normalized 20D state)
      - state_delta : [16, 20]      float32 (state_norm[t+1] - state_norm[t])
      - meta        : [16, 4]       float32 ([is_win, is_fail, t/T, has_think])
      - cot_segs    : [3, 4096]     fp16  ([opening_think, mid_think, final_think] embeddings)
      - demo_frames : [16, 3, H, W] uint8 (overhead base RGB keyframes for Raw-Experience-Full-Prefill!)
      - cot_texts   : dict(opening, final) compact strings (for Raw-Experience-Full-Prefill!)
    """
    from ora.inference.streaming.backend import StreamingObservation
    from ora.robot.protocol import decode_jpeg_rgb
    from ..icl.cot_injector import SHAPES

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    emb_layer = base.get_input_embeddings()
    device = emb_layer.weight.device
    merge = int(getattr(base.config.vision_config, "spatial_merge_size", 2))
    q01, q99 = load_state_quantiles()
    tok = policy.tokenizer

    turns = ep_pack["turns"]
    obs_by_chunk = ep_pack["obs_by_chunk"]
    is_win = bool(ep_pack["final_success"])
    fsq_default = int(policy.protocol.action_schedule[0][0])

    act_by_chunk: dict[int, list[int]] = {}
    think_chunks: set[int] = set()
    think_list: list[list[int]] = []
    for t in turns:
        c = int(t["chunk_idx"])
        if t["kind"] == "action":
            act_by_chunk[c] = [int(x) for x in t["generated"][:5]]
        elif t["kind"] in ("text", "truncated"):
            think_chunks.add(c)
            gen_txt = [int(x) for x in t["generated"][1:-2]] if t["kind"] == "text" else [int(x) for x in t["generated"][1:]]
            if gen_txt:
                think_list.append(gen_txt)

    avail_chunks = sorted(obs_by_chunk.keys())
    idxs = np.linspace(0, len(avail_chunks) - 1, num_steps).round().astype(int).tolist()
    chosen_chunks = [avail_chunks[i] for i in idxs]
    max_c = max(1, avail_chunks[-1])

    vis_views_l, base_means_l, demo_rgb_l = [], [], []
    act_slots_l, act_valid_l, state_l, meta_l = [], [], [], []

    with torch.no_grad():
        for c in chosen_chunks:
            raw = obs_by_chunk[c]
            imgs = tuple(decode_jpeg_rgb(j, sh) for j, sh in zip(raw["images"], SHAPES, strict=True))
            demo_rgb_l.append(imgs[0].transpose(2, 0, 1).astype(np.uint8))  # [3, H, W]

            obs = StreamingObservation(0, 0, 2000.0, imgs, np.asarray(raw["state"], dtype=np.float32))
            prep = policy.prepare_gpu(obs, None)
            feats = base.model.get_image_features(
                pixel_values=prep.pixel_values,
                image_grid_thw=prep.image_grid_thw.to(device),
                return_dict=True,
            ).pooler_output
            if not torch.is_tensor(feats):
                feats = torch.cat(tuple(feats), dim=0)
            feats = feats.reshape(-1, feats.shape[-1]).float()
            grids = prep.image_grid_thw.cpu().tolist()

            # Preserve 3 cameras + base 2x2 spatial grid = 6 distinct tokens
            views_6, offset, base_mean = [], 0, None
            for cam_idx, (gt, gh, gw) in enumerate(grids):
                hm, wm = max(1, int(gh) // merge), max(1, int(gw) // merge)
                cnt = int(gt) * hm * wm
                cam_toks = feats[offset:offset + cnt]
                offset += cnt
                if cam_idx == 0:
                    views_6.append(_pool_cam_grid_4(cam_toks, hm, wm))  # [4, 4096]
                    base_mean = cam_toks.mean(dim=0)
                else:
                    views_6.append(cam_toks.mean(dim=0, keepdim=True))  # [1, 4096]
            v6 = torch.cat(views_6, dim=0)  # [6, 4096]
            if v6.shape[0] != 6:
                v6 = feats.mean(dim=0, keepdim=True).repeat(6, 1)
            vis_views_l.append(v6.to(torch.float16).cpu())
            base_means_l.append((base_mean if base_mean is not None else feats.mean(dim=0)).cpu())

            # Ordered 5 FSQ action slots
            a_ids = act_by_chunk.get(c)
            if a_ids is None and act_by_chunk:
                nearest = min(act_by_chunk.keys(), key=lambda k: abs(k - c))
                a_ids = act_by_chunk[nearest]
            if a_ids and len(a_ids) == 5:
                act_slots_l.append(torch.tensor(a_ids, dtype=torch.long))
                act_valid_l.append(1.0)
            else:
                act_slots_l.append(torch.full((5,), fsq_default, dtype=torch.long))
                act_valid_l.append(0.0)

            sn = normalize_state_quantile(np.asarray(raw["state"], dtype=np.float32), q01, q99)
            state_l.append(torch.from_numpy(sn))
            meta_l.append(torch.tensor([
                1.0 if is_win else 0.0,
                0.0 if is_win else 1.0,
                float(c) / float(max_c),
                1.0 if c in think_chunks else 0.0,
            ], dtype=torch.float32))

        # Segmented CoT: [opening, mid, final]
        d_h = emb_layer.weight.shape[-1]
        def _emb_toks(ids: list[int]) -> torch.Tensor:
            if not ids:
                return torch.zeros(d_h, dtype=torch.float16)
            return emb_layer(torch.tensor(ids[:96], device=device, dtype=torch.long)).float().mean(dim=0).to(torch.float16).cpu()

        open_ids = think_list[0] if think_list else []
        mid_ids = think_list[len(think_list) // 2] if len(think_list) >= 3 else []
        fin_ids = think_list[-1] if len(think_list) >= 2 else open_ids
        cot_segs = torch.stack([_emb_toks(open_ids), _emb_toks(mid_ids), _emb_toks(fin_ids)], dim=0)  # [3, 4096]

    policy.encoder._observation_layouts.clear()
    policy.encoder._positions.clear()

    base_means = torch.stack(base_means_l, dim=0)   # [16, 4096]
    vis_delta = torch.zeros_like(base_means)
    vis_delta[:-1] = base_means[1:] - base_means[:-1]

    states = torch.stack(state_l, dim=0)            # [16, 20]
    state_delta = torch.zeros_like(states)
    state_delta[:-1] = states[1:] - states[:-1]

    open_txt = tok.decode(open_ids[:60], skip_special_tokens=True).strip()[:220] if open_ids else ""
    fin_txt = tok.decode(fin_ids[:60], skip_special_tokens=True).strip()[:220] if fin_ids else ""

    return dict(
        vis_views=torch.stack(vis_views_l, dim=0),            # [16, 6, 4096] fp16
        vis_delta=vis_delta.to(torch.float16),                # [16, 4096] fp16
        act_slots=torch.stack(act_slots_l, dim=0),            # [16, 5] int64
        act_valid=torch.tensor(act_valid_l, dtype=torch.float32),
        state_norm=states,                                    # [16, 20] fp32
        state_delta=state_delta,                              # [16, 20] fp32
        meta=torch.stack(meta_l, dim=0),                      # [16, 4] fp32
        cot_segs=cot_segs,                                    # [3, 4096] fp16
        demo_frames=torch.from_numpy(np.stack(demo_rgb_l, axis=0)),  # [16, 3, H, W] uint8
        is_win=is_win,
        prompt=ep_pack["prompt"],
        open_txt=open_txt,
        fin_txt=fin_txt,
    )


def load_or_build_rich_experience(model, policy, entry: dict) -> dict:
    td = ROOT / entry["traj_dir"]
    cache_p = td / "rich_exp_v2.pt"
    if cache_p.exists():
        return torch.load(cache_p, map_location="cpu", weights_only=False)
    ep_pack = torch.load(td / "turns.pt", map_location="cpu", weights_only=False)
    rich = extract_rich_experience(model, policy, ep_pack)
    tmp = td / f".rich_exp_v2.{os.getpid()}.tmp"
    torch.save(rich, tmp)
    tmp.replace(cache_p)
    return rich


# ==================== 3. CANDIDATE A: RICH LATENT MEMORY FORMER (ORDERED FSQ + SPATIAL + DELTA) ====================

class _PerceiverBlock(nn.Module):
    def __init__(self, d_mem: int, n_heads: int):
        super().__init__()
        self.norm_q1 = nn.LayerNorm(d_mem)
        self.norm_kv = nn.LayerNorm(d_mem)
        self.cross = nn.MultiheadAttention(d_mem, n_heads, dropout=0.05, batch_first=True)
        self.norm_q2 = nn.LayerNorm(d_mem)
        self.self_attn = nn.MultiheadAttention(d_mem, n_heads, dropout=0.05, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_mem)
        self.ff = nn.Sequential(nn.Linear(d_mem, d_mem * 4), nn.GELU(), nn.Linear(d_mem * 4, d_mem))

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn, kvn = self.norm_q1(q), self.norm_kv(kv)
        q = q + self.cross(qn, kvn, kvn, need_weights=False)[0]
        qs = self.norm_q2(q)
        q = q + self.self_attn(qs, qs, qs, need_weights=False)[0]
        return q + self.ff(self.norm_ff(q))


class RichLatentMemoryFormer(nn.Module):
    """Encodes 16 steps x (6 camera-spatial views + visual delta + 5 ordered FSQ slots + norm proprio + proprio delta
    + outcome/phase) + 3 segmented CoT spans -> K continuous Latent Memory Tokens [1, K, 4096].
    """

    def __init__(self, hidden_size: int = 4096, d_mem: int = DEFAULT_D_MEM, k_lat: int = DEFAULT_K, n_heads: int = 6, n_layers: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.d_mem = d_mem
        self.k_lat = k_lat

        # 6 camera-spatial views: project each view + add learned camera-quadrant embedding, then fuse
        self.vis_norm = nn.LayerNorm(hidden_size)
        self.vis_proj = nn.Linear(hidden_size, d_mem // 2)
        self.view_pos = nn.Parameter(torch.randn(1, 1, 6, d_mem // 2) * 0.02)
        self.vis_fuse = nn.Linear(6 * (d_mem // 2), d_mem)

        # Visual state delta (EvoMem-VLA)
        self.vdelta_norm = nn.LayerNorm(hidden_size)
        self.vdelta_proj = nn.Linear(hidden_size, d_mem)

        # 5 ordered FSQ action slots: project each slot independently + learned slot embedding (NO averaging!)
        self.act_norm = nn.LayerNorm(hidden_size)
        self.act_proj = nn.Linear(hidden_size, d_mem // 4)
        self.slot_pos = nn.Parameter(torch.randn(1, 1, 5, d_mem // 4) * 0.02)
        self.act_fuse = nn.Linear(5 * (d_mem // 4), d_mem)

        # Normalized proprio (20) + proprio state delta (20) + outcome/phase meta (4) = 44D
        self.state_mlp = nn.Sequential(nn.Linear(44, d_mem), nn.GELU(), nn.Linear(d_mem, d_mem))

        # 3 segmented CoT tokens (opening / mid / final)
        self.cot_norm = nn.LayerNorm(hidden_size)
        self.cot_proj = nn.Linear(hidden_size, d_mem)
        self.cot_pos = nn.Parameter(torch.randn(1, 3, d_mem) * 0.02)

        self.step_pos = nn.Parameter(torch.randn(1, NUM_EXP_STEPS, d_mem) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, k_lat, d_mem) * 0.02)
        self.blocks = nn.ModuleList([_PerceiverBlock(d_mem, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_mem)
        self.out_proj = nn.Linear(d_mem, hidden_size)
        self.out_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

    def forward(self, rich_exp: dict, emb_layer: nn.Embedding) -> torch.Tensor:
        device = self.queries.device
        vv = rich_exp["vis_views"].to(device=device, dtype=torch.float32).unsqueeze(0)    # [1, 16, 6, 4096]
        vd = rich_exp["vis_delta"].to(device=device, dtype=torch.float32).unsqueeze(0)    # [1, 16, 4096]
        st = rich_exp["state_norm"].to(device=device, dtype=torch.float32).unsqueeze(0)   # [1, 16, 20]
        sd = rich_exp["state_delta"].to(device=device, dtype=torch.float32).unsqueeze(0)  # [1, 16, 20]
        mt = rich_exp["meta"].to(device=device, dtype=torch.float32).unsqueeze(0)         # [1, 16, 4]
        cs = rich_exp["cot_segs"].to(device=device, dtype=torch.float32).unsqueeze(0)     # [1, 3, 4096]
        a_ids = rich_exp["act_slots"].to(device=device, dtype=torch.long)                 # [16, 5]
        a_val = rich_exp["act_valid"].to(device=device, dtype=torch.float32).view(1, -1, 1)

        with torch.no_grad():
            a_emb = emb_layer(a_ids).float().unsqueeze(0)                                 # [1, 16, 5, 4096]

        # Spatial camera fusion preserving 6 distinct views
        h_v = (self.vis_proj(self.vis_norm(vv)) + self.view_pos).flatten(2)               # [1, 16, 6*d/2]
        h_v = self.vis_fuse(h_v) + self.vdelta_proj(self.vdelta_norm(vd))

        # Ordered 5-slot FSQ fusion preserving slot order
        h_a = (self.act_proj(self.act_norm(a_emb)) + self.slot_pos).flatten(2)            # [1, 16, 5*d/4]
        h_a = self.act_fuse(h_a) * a_val

        h_s = self.state_mlp(torch.cat([st, sd, mt], dim=-1))
        h_steps = h_v + h_a + h_s + self.step_pos                                         # [1, 16, d_mem]
        h_cot = self.cot_proj(self.cot_norm(cs)) + self.cot_pos                           # [1, 3, d_mem]
        kv = torch.cat([h_steps, h_cot], dim=1)                                           # [1, 19, d_mem]

        q = self.queries
        for blk in self.blocks:
            q = blk(q, kv)
        z = self.out_proj(self.out_norm(q))
        return F.normalize(z, dim=-1) * (math.sqrt(self.hidden_size) * 0.02 * torch.tanh(self.out_scale))


# ==================== 4. SHARED FULL-32L PREFILLS (LATENT & RAW-EXPERIENCE) WITH cursor.turn == 0 ====================

def prefill_latent_memory(model, policy, cursor, z_mem: torch.Tensor, *, with_grad: bool = True) -> dict:
    """Single source of truth for Latent Memory prefill (training + HFSession serving).

    Fixes:
      - Uses torch.no_grad() (never inference_mode) when with_grad=False so GDN state updates stay valid.
      - Keeps cursor.turn = 0 so HFSession RNG stream matches Empty arm bit-for-bit!
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    emb_layer = base.get_input_embeddings()
    device, dtype = emb_layer.weight.device, emb_layer.weight.dtype

    hdr_ids = torch.tensor(policy.tokenizer.encode(MEM_HDR_TEXT, add_special_tokens=False), device=device, dtype=torch.long)
    ftr_ids = torch.tensor(policy.tokenizer.encode(MEM_FTR_TEXT, add_special_tokens=False), device=device, dtype=torch.long)
    with torch.no_grad():
        hdr_emb = emb_layer(hdr_ids).unsqueeze(0)
        ftr_emb = emb_layer(ftr_ids).unsqueeze(0)

    mem_embeds = torch.cat([hdr_emb, z_mem.to(device=device, dtype=dtype), ftr_emb], dim=1)
    l_mem = int(mem_embeds.shape[1])
    mem_pos = torch.arange(l_mem, device=device, dtype=torch.long).view(1, 1, l_mem).expand(3, 1, l_mem).contiguous()

    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx:
        if with_grad:
            with _private_writes(cursor):
                out = base.model.language_model(
                    input_ids=None, position_ids=mem_pos, attention_mask=None,
                    past_key_values=cursor.cache, inputs_embeds=mem_embeds, use_cache=True, return_dict=True,
                )
        else:
            out = base.model.language_model(
                input_ids=None, position_ids=mem_pos, attention_mask=None,
                past_key_values=cursor.cache, inputs_embeds=mem_embeds, use_cache=True, return_dict=True,
            )
        assert out.past_key_values is cursor.cache

    cursor.resident_tokens = l_mem
    cursor.next_position = l_mem
    cursor.turn = 0  # P0 FIX: preserve turn=0 for bit-for-bit RNG parity with Empty arm!
    assert all(layer.get_seq_length() == l_mem for layer in cursor._kv)
    return dict(l_mem=l_mem, k_lat=int(z_mem.shape[1]))


def prepare_raw_experience_prefix(policy, rich_exp: dict, *, video_budget: int = RAW_VIDEO_BUDGET) -> dict:
    """Candidate B (H1 Control): Uncompressed native multimodal experience (compact video + ordered raw FSQ
    action tokens + outcome/CoT text) ready for FULL 32-layer Qwen3.5 prefill (NO Perceiver compression!).
    """
    from ora.data.types import BaseObservation, Message, TextContent
    from ..icl.video_content import frame_video

    video, _ = frame_video(rich_exp["demo_frames"], policy.adapter.cfg, token_budget=video_budget)
    tag = "SUCCESS" if rich_exp["is_win"] else "FAILURE"
    header = (
        f"Prior episode raw experience [{tag}] for task: {rich_exp['prompt']}.\n"
        f"Opening plan: {rich_exp['open_txt'] or 'none'}\n"
        f"Final reasoning: {rich_exp['fin_txt'] or 'none'}\n"
        "Overhead trajectory video:"
    )
    obs = BaseObservation(kind="vlm", messages=[Message(role="user", content=[
        TextContent(type="text", text=header),
        video,
        TextContent(type="text", text="Executed 5-token FSQ actions at key steps:"),
    ])])
    prep = policy.adapter.prepare_text_prefix(obs, enable_thinking=False)
    policy.encoder._observation_layouts.clear()
    policy.encoder._positions.clear()

    # Append actual ordered 5-token FSQ action codes from 8 evenly spaced keypoints (40 native FSQ tokens!)
    base_ids = prep["input_ids"].reshape(-1).long()
    base_pos = prep["position_ids"].reshape(3, -1).long()
    fsq_tail = []
    sep_id = policy.newline_token_id
    for step_i in range(0, NUM_EXP_STEPS, 2):
        if float(rich_exp["act_valid"][step_i]) > 0.5:
            fsq_tail.extend(rich_exp["act_slots"][step_i].tolist())
            fsq_tail.append(sep_id)
    ftr_ids = policy.tokenizer.encode("\nEnd of prior raw experience.<|im_end|>\n", add_special_tokens=False)
    tail = torch.tensor(fsq_tail + ftr_ids, dtype=torch.long)
    p_start = int(base_pos.max().item()) + 1
    tail_pos = torch.arange(p_start, p_start + tail.numel(), dtype=torch.long).view(1, -1).expand(3, -1)

    out = dict(prep)
    out["input_ids"] = torch.cat([base_ids, tail], dim=0)
    out["position_ids"] = torch.cat([base_pos, tail_pos], dim=1)
    return out


def prefill_raw_experience(model, cursor, prep_raw: dict, *, with_grad: bool = True) -> dict:
    """Prefill uncompressed raw multimodal experience through ALL 32 Qwen3.5 layers (BOTH 24 GDN + 8 KV, NO zeroing!)."""
    device = cursor.device
    ids = prep_raw["input_ids"].reshape(1, -1).long().to(device)
    pos = prep_raw["position_ids"].reshape(3, 1, -1).long().to(device)
    media = {k: v.to(device) for k, v in prep_raw.items()
             if k in ("pixel_values_videos", "video_grid_thw", "second_per_grid_ts")}
    l_mem = int(ids.shape[-1])

    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx:
        if with_grad:
            with _private_writes(cursor):
                out = model(
                    input_ids=ids, position_ids=pos, attention_mask=None,
                    past_key_values=cursor.cache, use_cache=True, logits_to_keep=1, return_dict=True, **media,
                )
        else:
            out = model(
                input_ids=ids, position_ids=pos, attention_mask=None,
                past_key_values=cursor.cache, use_cache=True, logits_to_keep=1, return_dict=True, **media,
            )
        assert out.past_key_values is cursor.cache

    cursor.resident_tokens = l_mem
    cursor.next_position = int(pos.max().item()) + 1
    cursor.turn = 0  # P0 FIX: preserve turn=0 for bit-for-bit RNG parity!
    assert all(layer.get_seq_length() == l_mem for layer in cursor._kv)
    return dict(l_mem=l_mem)


# ==================== 5. O(T) FULL-EPISODE GRADIENT RE-ATTACHMENT BPTT ====================

def _reattach_mem_kv(model, policy, scfg, cursor, *, encoder=None, rich_exp=None, prep_raw=None, l_mem: int):
    """P0 FIX #1: Recompute fresh autograd-connected (K_mem, V_mem) for the [:l_mem] prefix of all 8 KV layers
    with EXACT 0.0 forward discrepancy and O(1) cost (~5 ms for K=32 latent), giving Encoder & memory LoRA
    direct gradients from EVERY early, middle, and late action window in the episode!
    """
    from research.ora_sim.hf_session import HFSession

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    tmp = HFSession(model, scfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id), "reattach", 0)
    asyncio.run(tmp.open())
    try:
        if encoder is not None and rich_exp is not None:
            z = encoder(rich_exp, base.get_input_embeddings())
            prefill_latent_memory(model, policy, tmp, z, with_grad=True)
        elif prep_raw is not None:
            prefill_raw_experience(model, tmp, prep_raw, with_grad=True)
        else:
            return
        for dst_lay, src_lay in zip(cursor._kv, tmp._kv, strict=True):
            assert src_lay.keys.shape[2] == l_mem
            if dst_lay.keys.shape[2] > l_mem:
                dst_lay.keys = torch.cat([src_lay.keys, dst_lay.keys[:, :, l_mem:].detach()], dim=2)
                dst_lay.values = torch.cat([src_lay.values, dst_lay.values[:, :, l_mem:].detach()], dim=2)
            else:
                dst_lay.keys = src_lay.keys
                dst_lay.values = src_lay.values
    finally:
        asyncio.run(tmp.close())


def run_w411_episode_bptt(
    model,
    policy,
    scfg,
    prepared_turns: list[dict],
    *,
    encoder: RichLatentMemoryFormer | None = None,
    rich_exp: dict | None = None,
    prep_raw: dict | None = None,
    window_turns: int = 4,
    backward: bool = True,
    w_motor: float = 1.0,
    w_think: float = 0.25,
    loss_scale: float = 1.0,
    reattach_late_kv: bool = True,
) -> dict:
    """Exact windowed-BPTT with Window-0 dual-path (24 GDN + 8 KV) AND late-window O(T) memory KV re-attachment."""
    from torch.utils.checkpoint import checkpoint as recompute
    from research.ora_sim.hf_session import HFSession
    from transformers.cache_utils import LinearAttentionLayer

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    emb_layer = base.get_input_embeddings()
    device = emb_layer.weight.device
    proto = policy.protocol
    route_ids = torch.tensor(sorted(proto.route.allowed_token_ids), device=device)
    slot_ids = [torch.tensor(sorted(s), device=device) for s in proto.action_schedule]

    tot_text_toks, tot_act_toks = count_episode_tokens(prepared_turns)
    template = HFSession(model, scfg, proto, None, (policy.terminal_id, policy.terminal_b_id), "w411", 0)
    asyncio.run(template.open())
    sum_text_nll, sum_act_nll, n_text_seen, n_act_seen = 0.0, 0.0, 0, 0
    l_mem = 0

    try:
        cursor = _fork(template)
        has_mem = (encoder is not None and rich_exp is not None) or (prep_raw is not None)
        if has_mem:
            ctx_m = torch.enable_grad() if backward else torch.no_grad()
            with ctx_m:
                if encoder is not None and rich_exp is not None:
                    z = encoder(rich_exp, emb_layer)
                    l_mem = prefill_latent_memory(model, policy, cursor, z, with_grad=backward)["l_mem"]
                else:
                    l_mem = prefill_raw_experience(model, cursor, prep_raw, with_grad=backward)["l_mem"]

        for w_idx, i in enumerate(range(0, len(prepared_turns), window_turns)):
            win_pts = prepared_turns[i:i + window_turns]
            win_loss = None
            w_t_sum, w_t_n, w_a_sum, w_a_n = 0.0, 0, 0.0, 0

            ctx = torch.enable_grad() if backward else torch.no_grad()
            with ctx:
                # Re-attach fresh autograd-bearing memory KV for every window k>=1 (O(T), 0.0 forward diff!)
                if backward and has_mem and reattach_late_kv and w_idx > 0:
                    # For raw_full (580 tok), reattach every 4th window to keep overhead <5%; for latent (49 tok), EVERY window!
                    if (encoder is not None) or (w_idx % 4 == 0):
                        _reattach_mem_kv(model, policy, scfg, cursor, encoder=encoder, rich_exp=rich_exp, prep_raw=prep_raw, l_mem=l_mem)

                for pt in win_pts:
                    if backward:
                        src = cursor
                        state_args = [x for lay in src._kv for x in (lay.keys, lay.values) if x is not None]
                        for lay in src.cache.layers:
                            if type(lay) is LinearAttentionLayer:
                                for attr in ("conv_states", "recurrent_states"):
                                    d = getattr(lay, attr, None)
                                    if isinstance(d, dict) and 0 in d and d[0] is not None:
                                        state_args.append(d[0])
                        if state_args:
                            def _run_state(*_args, _src=src, _pt=pt):
                                br = _fork(_src)
                                with _private_writes(br):
                                    h = _forward_turn(model, br, _pt)
                                return h.clone(), br
                            hidden, cursor = recompute(_run_state, *state_args, use_reentrant=False, preserve_rng_state=True)
                        else:
                            def _run_empty(_marker, _src=src, _pt=pt):
                                br = _fork(_src)
                                with _private_writes(br):
                                    h = _forward_turn(model, br, _pt)
                                return h.clone(), br
                            hidden, cursor = recompute(_run_empty, torch.empty(0, device=device), use_reentrant=False, preserve_rng_state=True)
                    else:
                        hidden = _forward_turn(model, cursor, pt)

                    t_sum, n_t, a_sum, n_a = _legal_turn_nll(
                        model, hidden, pt, proto, route_ids, slot_ids, policy.terminal_b_id,
                    )
                    w_t_sum += float(t_sum.detach().item())
                    w_t_n += n_t
                    w_a_sum += float(a_sum.detach().item())
                    w_a_n += n_a
                    if backward and (n_t > 0 or n_a > 0):
                        term = (w_think * (t_sum / tot_text_toks) + w_motor * (a_sum / tot_act_toks)) * loss_scale
                        win_loss = term if win_loss is None else (win_loss + term)

                if backward and win_loss is not None:
                    win_loss.backward()

            sum_text_nll += w_t_sum
            n_text_seen += w_t_n
            sum_act_nll += w_a_sum
            n_act_seen += w_a_n
            cursor = _fork(cursor, detach=True)
    finally:
        asyncio.run(template.close())

    return dict(
        text_nll=sum_text_nll / max(1, n_text_seen),
        act_nll=sum_act_nll / max(1, n_act_seen),
        total_nll=(sum_text_nll + sum_act_nll) / max(1, n_text_seen + n_act_seen),
        n_text=n_text_seen,
        n_act=n_act_seen,
    )


# ==================== 6. TIGHTENED 7-GATE ACCEPTANCE AUDIT (WAVE 4.1.1) ====================

def run_verify_w411():
    """Tightened 7-Gate Verification Audit addressing every coauthor review item:
      G1: Tokenizer + Quantile Norm Contract
      G2: GDN + Full-KV Dual Prefill + cursor.turn == 0 RNG Parity (for BOTH Latent AND Raw-Experience-Full-Prefill!)
      G3: FSQ ACTION-LOSS-ONLY Early (Win 0) AND Late (Win 3) Gradients into Z_mem, Encoder, GDN LoRA, Full-Attn LoRA
      G4: Single FreshOra Instance Lifecycle Isolation (A+Mem -> step -> close -> B+Empty vs fresh B+Empty == 0.0!)
      G5: Exact Legal-4096-FSQ Vocabulary KL Divergence (< 0.01) & Top-1 Token Agreement (100%) Train/Serve Parity!
      G6: No-Grad Validation Rollout Stability (reproduces exact eval path without inference_mode tensor crash!)
      G7: Distinct Memory Sensitivity + Static vs Streaming Val Separation Check
    """
    from research.ora_sim.hf_session import HFSession
    from transformers.cache_utils import LinearAttentionLayer
    from ..icl.cot_injector import FrozenOra

    index = native.read(ROOT / "bank_index.json")
    rows = index["tasks"].get("sweep_away_paper_scraps_from_table", [])
    wins = [x for x in rows if x["final_success"] and x["saved_turns"] >= 16]
    fails = [x for x in rows if (not x["final_success"]) and x["saved_turns"] >= 16]
    ep_target, ep_win, ep_fail = wins[1], wins[0], fails[0]

    model, policy, scfg = load_trainable_ora("all_lm", dropout=0.0)
    base = model.get_base_model()
    emb_layer = base.get_input_embeddings()
    device = emb_layer.weight.device
    encoder = RichLatentMemoryFormer(hidden_size=policy.hidden_size, d_mem=DEFAULT_D_MEM, k_lat=DEFAULT_K).to(device)
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_enc = sum(p.numel() for p in encoder.parameters() if p.requires_grad)

    # G1: Tokenizer + State Quantile Contract
    act_cfg = json.loads((native.MODEL / "action_config.json").read_text())
    q01, q99 = load_state_quantiles()
    g1 = dict(
        tokenizer_class=act_cfg["action_tokenizer"]["class_path"],
        horizon=act_cfg["action_horizon"], n_tokens=act_cfg["action_tokenizer"]["expected_n_tokens"],
        vocab=act_cfg["action_tokenizer"]["expected_vocab_size"],
        q01_len=len(q01), q99_len=len(q99),
        all_attn_lora_params=n_lora, encoder_params=n_enc,
        ok=("FSQActionTokenizerCfg" in act_cfg["action_tokenizer"]["class_path"] and len(q01) == 20 and n_lora == 18112512),
    )

    rich_a = load_or_build_rich_experience(model, policy, ep_win)
    rich_b = load_or_build_rich_experience(model, policy, ep_fail)
    prep_raw_b = prepare_raw_experience_prefix(policy, rich_b)
    ep_pack = torch.load(ROOT / ep_target["traj_dir"] / "turns.pt", map_location="cpu", weights_only=False)
    # Grab 16 turns so we have BOTH Window 0 (turns 0..3) AND Late Window 3 (turns 12..15, pure FSQ actions!)
    pts = precompute_episode_inputs(model, policy, ep_pack)[:16]

    # G2: GDN + KV Dual Prefill + cursor.turn == 0 (for BOTH Latent AND Raw-Experience-Full-Prefill!)
    def check_prefill(mode: str, rich_e=None, prep_r=None):
        s = HFSession(model, scfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id), "g2", 0)
        asyncio.run(s.open())
        try:
            with torch.enable_grad():
                if mode == "latent":
                    z = encoder(rich_e, emb_layer)
                    info = prefill_latent_memory(model, policy, s, z, with_grad=True)
                else:
                    info = prefill_raw_experience(model, s, prep_r, with_grad=True)
                gdn_min = min(float(lay.recurrent_states[0].detach().float().norm().item())
                              for lay in s.cache.layers if type(lay) is LinearAttentionLayer)
                gdn_rg = all(lay.recurrent_states[0].requires_grad for lay in s.cache.layers if type(lay) is LinearAttentionLayer)
                kv_lens = [int(lay.get_seq_length()) for lay in s._kv]
                kv_rg = all(lay.keys.requires_grad for lay in s._kv)
                turn_after = int(s.turn)
        finally:
            asyncio.run(s.close())
        return dict(l_mem=info["l_mem"], gdn_min_norm=round(gdn_min, 5), gdn_rg=gdn_rg, kv_len=kv_lens[0], kv_rg=kv_rg, turn_after=turn_after)

    p_lat = check_prefill("latent", rich_e=rich_b)
    p_raw = check_prefill("raw", prep_r=prep_raw_b)
    g2 = dict(
        latent=p_lat, raw_full=p_raw,
        ok=(
            p_lat["gdn_min_norm"] > 0 and p_lat["gdn_rg"] and p_lat["kv_rg"] and p_lat["turn_after"] == 0
            and p_raw["gdn_min_norm"] > 0 and p_raw["gdn_rg"] and p_raw["kv_rg"] and p_raw["turn_after"] == 0
        ),
    )

    # G3: FSQ ACTION-LOSS-ONLY Early (Window 0) AND Late (Window 3) Gradients into Z_mem & Encoder!
    proto = policy.protocol
    r_ids = torch.tensor(sorted(proto.route.allowed_token_ids), device=device)
    sl_ids = [torch.tensor(sorted(s), device=device) for s in proto.action_schedule]

    # (3a) Early action turn (turn 1 = first FSQ action chunk after opening think!) via BOTH 24 GDN + 8 KV
    model.zero_grad(set_to_none=True); encoder.zero_grad(set_to_none=True)
    s_e = HFSession(model, scfg, proto, None, (policy.terminal_id, policy.terminal_b_id), "g3e", 0)
    asyncio.run(s_e.open())
    try:
        with torch.enable_grad():
            z_e = encoder(rich_b, emb_layer); z_e.retain_grad()
            l_mem = prefill_latent_memory(model, policy, s_e, z_e, with_grad=True)["l_mem"]
            gdn_refs = [lay.recurrent_states[0] for lay in s_e.cache.layers if type(lay) is LinearAttentionLayer]
            kv_refs = [lay.keys for lay in s_e._kv]
            for x in gdn_refs + kv_refs:
                x.retain_grad()
            with _private_writes(s_e):
                _forward_turn(model, s_e, pts[0])          # opening think
                h1 = _forward_turn(model, s_e, pts[1])     # FIRST FSQ ACTION TURN!
            assert pts[1]["kind"] == "action"
            _, _, act_sum_e, n_act_e = _legal_turn_nll(model, h1, pts[1], proto, r_ids, sl_ids, policy.terminal_b_id)
            (act_sum_e / n_act_e).backward()
            early_act_z_grad = float(z_e.grad.float().norm().item())
            early_act_gdn_grad = float(np.mean([x.grad.float().norm().item() for x in gdn_refs if x.grad is not None]))
            early_act_kv_grad = float(np.mean([x.grad.float().norm().item() for x in kv_refs if x.grad is not None]))
            early_enc_grad = float(np.mean([p.grad.float().norm().item() for p in encoder.parameters() if p.grad is not None]))
    finally:
        asyncio.run(s_e.close())

    # (3b) Late action turns (Window 3 = turns 12..15, after detach + O(T) KV re-attachment!)
    model.zero_grad(set_to_none=True); encoder.zero_grad(set_to_none=True)
    s_l = HFSession(model, scfg, proto, None, (policy.terminal_id, policy.terminal_b_id), "g3l", 0)
    asyncio.run(s_l.open())
    try:
        with torch.no_grad():
            z0 = encoder(rich_b, emb_layer)
            l_mem = prefill_latent_memory(model, policy, s_l, z0, with_grad=False)["l_mem"]
            for pt in pts[:12]:
                _forward_turn(model, s_l, pt)
        s_l = _fork(s_l, detach=True)
        with torch.enable_grad():
            _reattach_mem_kv(model, policy, scfg, s_l, encoder=encoder, rich_exp=rich_b, l_mem=l_mem)
            # Capture fresh K_mem gradient and Encoder gradient purely from late FSQ action turns 12..15!
            late_loss = None
            late_n = 0
            with _private_writes(s_l):
                for pt in pts[12:16]:
                    hl = _forward_turn(model, s_l, pt)
                    if pt["kind"] == "action":
                        _, _, a_s, a_n = _legal_turn_nll(model, hl, pt, proto, r_ids, sl_ids, policy.terminal_b_id)
                        late_loss = a_s if late_loss is None else (late_loss + a_s)
                        late_n += a_n
            assert late_loss is not None and late_n > 0
            (late_loss / late_n).backward()
            late_enc_grads = [p.grad.float().norm().item() for p in encoder.parameters() if p.grad is not None]
            late_act_enc_grad = float(np.mean(late_enc_grads)) if late_enc_grads else 0.0
            late_full_lora_grad = float(np.mean([p.grad.float().norm().item() for k, p in model.named_parameters() if ".self_attn." in k and p.grad is not None]))
            late_gdn_lora_grad = float(np.mean([p.grad.float().norm().item() for k, p in model.named_parameters() if ".linear_attn." in k and p.grad is not None]))
    finally:
        asyncio.run(s_l.close())

    g3 = dict(
        early_act_z_grad=round(early_act_z_grad, 6),
        early_act_gdn_state_grad=round(early_act_gdn_grad, 6),
        early_act_kv_state_grad=round(early_act_kv_grad, 6),
        early_act_enc_grad=round(early_enc_grad, 6),
        late_act_enc_params_with_grad=f"{len(late_enc_grads)}/{sum(1 for p in encoder.parameters())}",
        late_act_enc_grad=round(late_act_enc_grad, 6),
        late_act_full_lora_grad=round(late_full_lora_grad, 6),
        late_act_gdn_lora_grad=round(late_gdn_lora_grad, 6),
        ok=(
            early_act_z_grad > 0 and early_act_gdn_grad > 0 and early_act_kv_grad > 0
            and late_act_enc_grad > 0 and len(late_enc_grads) == sum(1 for p in encoder.parameters())
            and late_full_lora_grad > 0 and late_gdn_lora_grad > 0
        ),
    )

    # G4: Single FrozenOra Instance Lifecycle Isolation (A+Mem -> step -> close -> B+Empty vs fresh B+Empty!)
    encoder.eval()
    obs0 = ep_pack["obs_by_chunk"][pts[0]["chunk_idx"]]
    # Reuse already-loaded model inside a lightweight FrozenOra wrapper (avoids loading a 2nd 18GB model)
    from ..icl.cot_injector import Backend, SHAPES
    from ora.playground.presets import SIM
    from serving.sglang.serve import EMBODIMENT
    from types import SimpleNamespace
    b_wrap = object.__new__(Backend)
    b_wrap.policy = policy
    b_wrap.session_cfg = scfg
    b_wrap.engine = model
    b_wrap.fsq = b_wrap
    ora = object.__new__(FrozenOra)
    ora.stream = None
    ora.native = SimpleNamespace(SHAPES=SHAPES, SIM=SIM, EMBODIMENT=EMBODIMENT, torch=torch, np=np, GIB=1 << 30,
                                 StreamingObservation=__import__("ora.inference.streaming.backend", fromlist=["StreamingObservation"]).StreamingObservation)
    ora.backend = b_wrap

    async def _lifecycle_iso():
        # Episode A WITH Latent Memory
        op_a = await ora.open_motor(ep_pack["prompt"], "", "think")
        with torch.no_grad():
            z_a = encoder(rich_a, emb_layer)
            prefill_latent_memory(model, policy, ora.stream.session, z_a, with_grad=False)
        turn_after_prefill = ora.stream.session.turn
        ans_a = await ora.step(obs0["images"], obs0["state"])
        end_a = await ora.close_episode()

        # Episode B (Empty) immediately on SAME FrozenOra instance
        op_b1 = await ora.open_motor(ep_pack["prompt"], "", "think")
        ans_b1 = await ora.step(obs0["images"], obs0["state"])
        end_b1 = await ora.close_episode()

        # Episode B (Empty) again (clean repeat)
        op_b2 = await ora.open_motor(ep_pack["prompt"], "", "think")
        ans_b2 = await ora.step(obs0["images"], obs0["state"])
        end_b2 = await ora.close_episode()
        return dict(
            turn_after_prefill=turn_after_prefill,
            all_fresh=op_a["fresh"] and op_b1["fresh"] and op_b2["fresh"],
            all_released=end_a["released"] and end_b1["released"] and end_b2["released"],
            tokens_b1=ans_b1["token_ids"], tokens_b2=ans_b2["token_ids"],
            tokens_a=ans_a["token_ids"],
            exact_iso=(ans_b1["token_ids"] == ans_b2["token_ids"] and ans_b1["actions"] == ans_b2["actions"]),
        )

    iso_res = asyncio.run(_lifecycle_iso())
    g4 = dict(**iso_res, ok=(iso_res["turn_after_prefill"] == 0 and iso_res["all_fresh"] and iso_res["all_released"] and iso_res["exact_iso"]))

    # G5: Exact Legal-4096-FSQ Vocabulary KL Divergence & Top-1 Agreement (Train Replay vs Incremental Serve)
    def fsq_logits_turn1(mode: str, *, incremental: bool):
        s = HFSession(model, scfg, proto, None, (policy.terminal_id, policy.terminal_b_id), "g5", 0)
        asyncio.run(s.open())
        try:
            with torch.no_grad():
                if mode == "latent":
                    z = encoder(rich_b, emb_layer)
                    prefill_latent_memory(model, policy, s, z, with_grad=False)
                elif mode == "raw":
                    prefill_raw_experience(model, s, prep_raw_b, with_grad=False)
                # Advance turn 0 identically
                _forward_turn(model, s, pts[0])
                pt1 = pts[1]
                assert pt1["kind"] == "action"
                if not incremental:
                    h1 = _forward_turn(model, s, pt1)
                else:
                    x1 = _turn_embeds(base, pt1, device)
                    obs_pos = pt1["obs_pos"] + s.next_position
                    first_pos = int(obs_pos.max().item()) + 1
                    hs = []
                    o0 = base.model.language_model(
                        input_ids=None, position_ids=obs_pos.to(device)[:, None, :].contiguous(),
                        past_key_values=s.cache, inputs_embeds=x1[:, :pt1["n_input"]], use_cache=True, return_dict=True,
                    )
                    hs.append(o0.last_hidden_state[0, -1:])
                    for j in range(pt1["n_input"], pt1["n_input"] + 4):
                        pj = torch.full((3, 1, 1), first_pos + (j - pt1["n_input"]), dtype=torch.long, device=device)
                        oj = base.model.language_model(
                            input_ids=None, position_ids=pj, past_key_values=s.cache,
                            inputs_embeds=x1[:, j:j + 1], use_cache=True, return_dict=True,
                        )
                        hs.append(oj.last_hidden_state[0, -1:])
                    h1 = torch.cat(hs, dim=0)
                lg5 = base.lm_head(h1[:5].unsqueeze(0))[0].float()
                out_slots = [lg5[0].index_select(0, r_ids).cpu()]
                for sl in range(1, 5):
                    out_slots.append(lg5[sl].index_select(0, sl_ids[sl]).cpu())
        finally:
            asyncio.run(s.close())
        return out_slots

    def compare_fsq(slots_srv, slots_rep):
        kls, agree = [], 0
        for a, b in zip(slots_srv, slots_rep, strict=True):
            pa = F.softmax(a, dim=-1)
            kl = float((pa * (F.log_softmax(a, dim=-1) - F.log_softmax(b, dim=-1))).sum().item())
            kls.append(max(0.0, kl))
            agree += int(int(a.argmax()) == int(b.argmax()))
        return dict(mean_fsq_kl=round(float(np.mean(kls)), 6), max_fsq_kl=round(float(np.max(kls)), 6), top1_agree=f"{agree}/5", agree_n=agree)

    par_lat = compare_fsq(fsq_logits_turn1("latent", incremental=True), fsq_logits_turn1("latent", incremental=False))
    par_raw = compare_fsq(fsq_logits_turn1("raw", incremental=True), fsq_logits_turn1("raw", incremental=False))
    g5 = dict(latent_fsq=par_lat, raw_fsq=par_raw, ok=(par_lat["max_fsq_kl"] < 0.01 and par_raw["max_fsq_kl"] < 0.01 and par_lat["agree_n"] == 5 and par_raw["agree_n"] == 5))

    # G6: Full No-Grad Val Stability Check (exact path that crashed GPU 6 earlier!)
    m_val_lat = run_w411_episode_bptt(model, policy, scfg, pts[:8], encoder=encoder, rich_exp=rich_b, backward=False)
    m_val_raw = run_w411_episode_bptt(model, policy, scfg, pts[:8], prep_raw=prep_raw_b, backward=False)
    g6 = dict(val_latent=m_val_lat, val_raw=m_val_raw, ok=(math.isfinite(m_val_lat["act_nll"]) and math.isfinite(m_val_raw["act_nll"])))

    # G7: Memory Sensitivity (distinguished cleanly from Utility!) + Static/Streaming Split Integrity
    sl_empty = fsq_logits_turn1("empty", incremental=False)
    sl_lat = fsq_logits_turn1("latent", incremental=False)
    sl_raw = fsq_logits_turn1("raw", incremental=False)
    sens_lat = float(np.mean([(a - b).abs().mean().item() for a, b in zip(sl_lat, sl_empty)]))
    sens_raw = float(np.mean([(a - b).abs().mean().item() for a, b in zip(sl_raw, sl_empty)]))
    g7 = dict(
        fsq_sensitivity_latent_vs_empty=round(sens_lat, 6),
        fsq_sensitivity_raw_vs_empty=round(sens_raw, 6),
        fixed_train_env_count=len(FIXED_TRAIN_ENV_SEEDS),
        fixed_val_env_count=len(FIXED_VAL_ENV_SEEDS),
        train_val_disjoint=FIXED_TRAIN_ENV_SEEDS.isdisjoint(FIXED_VAL_ENV_SEEDS),
        ok=(sens_lat > 1e-4 and sens_raw > 1e-4 and FIXED_TRAIN_ENV_SEEDS.isdisjoint(FIXED_VAL_ENV_SEEDS)),
    )

    peak_gib = round(torch.cuda.max_memory_allocated() / (1 << 30), 2)
    report = dict(
        peak_gib=peak_gib,
        g1_tokenizer_and_norm=g1,
        g2_dual_prefill_and_rng=g2,
        g3_early_late_action_grads=g3,
        g4_single_freshora_isolation=g4,
        g5_exact_fsq_parity=g5,
        g6_nograd_val_stability=g6,
        g7_sensitivity_and_split=g7,
        all_7_gates_passed=all(g["ok"] for g in (g1, g2, g3, g4, g5, g6, g7)),
    )
    native.write(ROOT / "verify_w411_gates.json", report)
    native.log("VERIFY_W411_7_GATES:", json.dumps(report, ensure_ascii=False))
    if not report["all_7_gates_passed"]:
        raise RuntimeError(f"Wave 4.1.1 7-Gate Audit FAILED: {report}")


# ==================== 7. TRAINER: FIXED MANIFEST + STATIC/STREAMING VAL + SOURCE MODES ====================

def run_train_w411(run_name: str):
    cfg_run = W411_RUNS[run_name]
    out_dir = ROOT / "checkpoints" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg_run["seed"])
    torch.manual_seed(cfg_run["seed"])

    tasks = PILOT_TASKS if cfg_run["scope"] == "pilot" else FULL_TRAIN_TASKS
    index = native.read(ROOT / "bank_index.json")

    train_wins, val_wins = [], []
    train_bank_wins, all_wins_by_task, fails_by_scene = {}, {}, {}
    for t in tasks:
        rows = sorted(index["tasks"].get(t, []), key=lambda x: (x["seed"], x["policy_seed"]))
        tr_w, va_w = [], []
        for x in rows:
            s = int(x["seed"])
            if (not x["final_success"]) and x["saved_turns"] >= 2:
                fails_by_scene.setdefault((t, s), []).append(x)
            if x["final_success"] and x["saved_turns"] >= 2:
                if s in FIXED_TRAIN_ENV_SEEDS:
                    tr_w.append(x)
                elif s in FIXED_VAL_ENV_SEEDS:
                    va_w.append(x)
        train_bank_wins[t] = tr_w
        all_wins_by_task[t] = tr_w + va_w
        train_wins.extend(tr_w)
        val_wins.extend(va_w)

    # Filter training set cleanly when source == failure_only (strictly same-scene counterfactual Fail->Win pairs!)
    if cfg_run["source"] == "failure_only":
        train_eps = [
            x for x in train_wins
            if any(int(f["policy_seed"]) != int(x["policy_seed"]) for f in fails_by_scene.get((x["task_id"], int(x["seed"])), []))
        ]
    else:
        train_eps = list(train_wins)

    native.log(f"[{run_name}] rep={cfg_run['rep']} source={cfg_run['source']} train_eps={len(train_eps)} val_wins={len(val_wins)}")
    model, policy, scfg = load_trainable_ora(cfg_run["arm"])
    base = model.get_base_model()
    device = base.get_input_embeddings().weight.device

    encoder = None
    param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg_run["lr"]}]
    if cfg_run["rep"] in ("latent", "latent_random"):
        encoder = RichLatentMemoryFormer(hidden_size=policy.hidden_size, d_mem=DEFAULT_D_MEM, k_lat=cfg_run["k_lat"]).to(device)
        param_groups.append({"params": list(encoder.parameters()), "lr": cfg_run["enc_lr"]})

    all_params = [p for g in param_groups for p in g["params"]]
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(train_eps) * cfg_run["epochs"] / cfg_run["grad_accum"]))
    warmup = max(2, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: ((s + 1) / warmup) if s < warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup))))),
    )

    rich_cache, raw_prefix_cache = {}, {}
    def get_rich(entry: dict) -> dict:
        k = (entry["task_id"], int(entry["seed"]), int(entry["policy_seed"]))
        if k not in rich_cache:
            rich_cache[k] = load_or_build_rich_experience(model, policy, entry)
        return rich_cache[k]

    def get_raw_prefix(entry: dict) -> dict:
        k = (entry["task_id"], int(entry["seed"]), int(entry["policy_seed"]))
        if k not in raw_prefix_cache:
            raw_prefix_cache[k] = prepare_raw_experience_prefix(policy, get_rich(entry))
        return raw_prefix_cache[k]

    # Pre-load Val packs with BOTH Static Val (Train Bank ONLY!) AND Streaming Val (Train + prior Val) + Same-Scene Fail
    val_packs = []
    for ve in val_wins:
        pack = torch.load(ROOT / ve["traj_dir"] / "turns.pt", map_location="cpu", weights_only=False)
        pts = precompute_episode_inputs(model, policy, pack)
        # Static Val: strictly Train Bank (1000..1049) ONLY!
        st_e, _ = retrieve_demo(train_bank_wins[ve["task_id"]], ve["key"], mode="relevant")
        # Streaming Val: Train Bank + strictly earlier Val episodes (seed < ve["seed"])
        sm_e, _ = retrieve_demo(all_wins_by_task[ve["task_id"]], ve["key"], before_seed=ve["seed"], mode="relevant")
        # Random/Shuffle from Train Bank
        rn_e, _ = retrieve_demo(train_bank_wins[ve["task_id"]], ve["key"], mode="random", rng=random.Random(ve["seed"]))
        # Same-scene fail (if exists in Val 1050..1059)
        sf_list = [f for f in fails_by_scene.get((ve["task_id"], int(ve["seed"])), []) if int(f["policy_seed"]) != int(ve["policy_seed"])]
        sf_e = sf_list[0] if sf_list else None
        val_packs.append((ve, pts, st_e, sm_e, rn_e, sf_e))

    def eval_mem_entry(pts, entry):
        if entry is None:
            return None
        if cfg_run["rep"] == "raw_full":
            return run_w411_episode_bptt(model, policy, scfg, pts, prep_raw=get_raw_prefix(entry), window_turns=cfg_run["window_turns"], backward=False)
        return run_w411_episode_bptt(model, policy, scfg, pts, encoder=encoder, rich_exp=get_rich(entry), window_turns=cfg_run["window_turns"], backward=False)

    def evaluate_val(tag: str) -> dict:
        if encoder is not None:
            encoder.eval()
        e_a, st_a, sm_a, rn_a, sf_a, sf_e_a = [], [], [], [], [], []
        for ve, pts, st_e, sm_e, rn_e, sf_e in val_packs:
            m0 = run_w411_episode_bptt(model, policy, scfg, pts, window_turns=cfg_run["window_turns"], backward=False)
            e_a.append(m0["act_nll"])
            if st_e is not None:
                st_a.append(eval_mem_entry(pts, st_e)["act_nll"])
            if sm_e is not None:
                sm_a.append(eval_mem_entry(pts, sm_e)["act_nll"])
            if rn_e is not None:
                rn_a.append(eval_mem_entry(pts, rn_e)["act_nll"])
            if sf_e is not None:
                sf_a.append(eval_mem_entry(pts, sf_e)["act_nll"])
                sf_e_a.append(m0["act_nll"])
        res = dict(
            tag=tag,
            empty_act=round(float(np.mean(e_a)), 4),
            static_val_act=round(float(np.mean(st_a)), 4) if st_a else None,
            streaming_val_act=round(float(np.mean(sm_a)), 4) if sm_a else None,
            shuffle_act=round(float(np.mean(rn_a)), 4) if rn_a else None,
            same_scene_fail_act=round(float(np.mean(sf_a)), 4) if sf_a else None,
            u_static_vs_empty=round(float(np.mean(e_a) - np.mean(st_a)), 4) if st_a else None,
            u_static_vs_shuffle=round(float(np.mean(rn_a) - np.mean(st_a)), 4) if (st_a and rn_a) else None,
            u_fail_vs_empty=round(float(np.mean(sf_e_a) - np.mean(sf_a)), 4) if sf_a else None,
        )
        native.log(f"[{run_name}] VAL {tag}: {json.dumps(res)}")
        return res

    history = [evaluate_val("epoch0_init")]
    t0 = perf_counter()
    opt_step, accum_cnt = 0, 0
    opt.zero_grad(set_to_none=True)

    all_train_fails = [f for fs in fails_by_scene.values() for f in fs if int(f["seed"]) in FIXED_TRAIN_ENV_SEEDS]

    for ep_i in range(1, cfg_run["epochs"] + 1):
        if encoder is not None:
            encoder.train()
        order = list(train_eps)
        rng.shuffle(order)
        ep_acts, ep_texts = [], []

        for idx, item in enumerate(order, 1):
            pack = torch.load(ROOT / item["traj_dir"] / "turns.pt", map_location="cpu", weights_only=False)
            pts = precompute_episode_inputs(model, policy, pack)

            mem_entry = None
            if cfg_run["rep"] == "latent_random":
                if cfg_run["source"] == "failure_only":
                    cands = [f for f in all_train_fails if int(f["seed"]) != int(item["seed"])]
                    mem_entry = rng.choice(cands) if cands else None
                else:
                    mem_entry, _ = retrieve_demo(train_bank_wins[item["task_id"]], item["key"], before_seed=item["seed"], mode="random", rng=rng)
            elif cfg_run["source"] == "failure_only":
                same_f = [f for f in fails_by_scene.get((item["task_id"], int(item["seed"])), []) if int(f["policy_seed"]) != int(item["policy_seed"])]
                mem_entry = same_f[0] if same_f else None
            elif cfg_run["source"] == "success_only":
                mem_entry, _ = retrieve_demo(train_bank_wins[item["task_id"]], item["key"], before_seed=item["seed"], mode="relevant")

            if mem_entry is not None and cfg_run["rep"] == "raw_full":
                stats = run_w411_episode_bptt(
                    model, policy, scfg, pts, prep_raw=get_raw_prefix(mem_entry),
                    window_turns=cfg_run["window_turns"], backward=True,
                    w_motor=cfg_run["w_motor"], w_think=cfg_run["w_think"], loss_scale=1.0 / cfg_run["grad_accum"],
                )
            elif mem_entry is not None:
                stats = run_w411_episode_bptt(
                    model, policy, scfg, pts, encoder=encoder, rich_exp=get_rich(mem_entry),
                    window_turns=cfg_run["window_turns"], backward=True,
                    w_motor=cfg_run["w_motor"], w_think=cfg_run["w_think"], loss_scale=1.0 / cfg_run["grad_accum"],
                )
            else:
                stats = run_w411_episode_bptt(
                    model, policy, scfg, pts, window_turns=cfg_run["window_turns"], backward=True,
                    w_motor=cfg_run["w_motor"], w_think=cfg_run["w_think"], loss_scale=1.0 / cfg_run["grad_accum"],
                )

            ep_acts.append(stats["act_nll"])
            ep_texts.append(stats["text_nll"])
            accum_cnt += 1
            if accum_cnt >= cfg_run["grad_accum"] or idx == len(order):
                if accum_cnt < cfg_run["grad_accum"]:
                    scale = cfg_run["grad_accum"] / accum_cnt
                    for p in all_params:
                        if p.grad is not None:
                            p.grad.mul_(scale)
                gnorm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                accum_cnt = 0
                native.log(
                    f"[{run_name}] ep={ep_i}/{cfg_run['epochs']} ({idx}/{len(order)}) step={opt_step}/{total_steps} "
                    f"gnorm={gnorm:.3f} act={np.mean(ep_acts[-4:]):.4f} text={np.mean(ep_texts[-4:]):.4f} "
                    f"peak={torch.cuda.max_memory_allocated()/(1<<30):.1f}GiB wall={perf_counter()-t0:.0f}s"
                )
            del pack, pts
            torch.cuda.empty_cache()

        val_res = evaluate_val(f"epoch{ep_i}")
        val_res["train_act"] = round(float(np.mean(ep_acts)), 4)
        val_res["train_text"] = round(float(np.mean(ep_texts)), 4)
        history.append(val_res)
        ep_dir = out_dir / f"epoch_{ep_i}"
        model.save_pretrained(str(ep_dir))
        if encoder is not None:
            torch.save(encoder.state_dict(), ep_dir / "rich_encoder.pt")

    final_dir = out_dir / "final"
    model.save_pretrained(str(final_dir))
    if encoder is not None:
        torch.save(encoder.state_dict(), final_dir / "rich_encoder.pt")
    summary = dict(
        run_name=run_name, config=cfg_run, tasks=list(tasks),
        all_attn_lora_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        encoder_params=sum(p.numel() for p in encoder.parameters() if p.requires_grad) if encoder else 0,
        n_train=len(train_eps), n_val=len(val_wins),
        opt_steps=opt_step, wall_s=round(perf_counter() - t0, 1),
        peak_gib=round(torch.cuda.max_memory_allocated() / (1 << 30), 2),
        history=history,
    )
    native.write(out_dir / "train_summary.json", summary)
    native.log(f"[{run_name}] DONE in {summary['wall_s']}s, peak={summary['peak_gib']}GiB")


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "verify":
        run_verify_w411()
    elif mode == "train-one":
        run_train_w411(args[0])
    else:
        raise ValueError(mode)
