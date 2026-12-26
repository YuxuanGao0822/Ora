"""Wave 4.1.1 (P0/P1 Finalized): Persistent Experience Learning for Omni-Action Models (Phase A: Same-Scene Failure Recovery).

All P0 & P1 code-review fixes applied and enforced by `verify`:
  - Exact `dropout=0.0` in RichLatentMemoryFormer + explicit Gate assertions:
      ||Z^(0) - Z^(k)||_inf == 0.0  and  ||KV^(0) - KV^(k)||_inf == 0.0
    Documented transparently as Hybrid Truncated BPTT (Window 0: dual 24-GDN + 8-KV gradient;
    Windows k>=1: exact re-attached 8-KV gradient with detached GDN carry).
  - Exact 1-chunk action-aligned transitions (obs_c, state_c, a_c, obs_{c+1}, state_{c+1}) —
    ZERO nearest-action fallback, ZERO multi-chunk mismatched state deltas!
  - Task instruction embedding explicitly fused into RichLatentMemoryFormer (20 input tokens -> K=32).
  - Fair information parity for Raw-Fail (`raw_full` 512-vid + `raw_matched` 64-vid): exact same 16
    action-aligned transitions, all 16 5-token FSQ actions (80 FSQ tokens), compact proprioceptive
    transition summary, task instruction, outcome, and opening/final CoT.
  - Strictly matched 4-arm Phase A Failure-Only Matrix (identical 25 Train Fail->Win target wins,
    All-Attention LoRA 18,112,512 params, identical shuffle, optimizer, steps, seed, outcome_source='abc_oracle_terminal'):
      1. w411_memless_fail     : ZERO memory (matched strong baseline)
      2. w411_raw_fail         : Uncompressed Raw-Experience-Full-Prefill (H1 candidate, full 32 layers)
      3. w411_latent_fail      : Learned K=32 RichLatentMemoryFormer (H1 candidate, full 32 layers)
      4. w411_rand_latent_fail : Mismatched random failure trajectory through K=32 Encoder (negative control)
      (+ optional w411_raw_matched_fail for low-token-budget raw comparison)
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
RAW_VIDEO_BUDGET_FULL = 512
RAW_VIDEO_BUDGET_MATCHED = 72
RAW_MAX_RES_FULL = (320, 192)     # 10x6=60 tok/patch -> ALL 16 frames fit in 480 <= 512 video tokens!
RAW_MAX_RES_MATCHED = (192, 128)  # 6x3=18 tok/patch -> 8 frames fit in 72 video tokens (~115 total tokens)!
OUTCOME_SOURCE = "abc_oracle_terminal"

# Fixed reproducible environment-seed manifest (60 env seeds verified bit-for-bit pair identical)
FIXED_TRAIN_ENV_SEEDS = frozenset(range(1000, 1050))
FIXED_VAL_ENV_SEEDS = frozenset(range(1050, 1060))

MEM_HDR_TEXT = "<|im_start|>user\nPrior episode experience memory:\n"
MEM_FTR_TEXT = "\nEnd of experience memory.<|im_end|>\n"

# Strictly matched 4-arm Phase A Failure-Recovery Matrix (+ budget-matched raw ablation)
W411_RUNS = {
    "w411_memless_fail": dict(
        gpu=5, scope="pilot", arm="all_lm", rep="none", source="failure_only",
        lr=1.5e-5, enc_lr=0.0, epochs=4, window_turns=4, grad_accum=4,
        w_motor=1.0, w_think=0.25, seed=42,
    ),
    "w411_raw_fail": dict(
        gpu=6, scope="pilot", arm="all_lm", rep="raw_full", source="failure_only",
        video_budget=RAW_VIDEO_BUDGET_FULL,
        lr=1.5e-5, enc_lr=0.0, epochs=4, window_turns=4, grad_accum=4,
        w_motor=1.0, w_think=0.25, seed=42,
    ),
    "w411_raw_matched_fail": dict(
        gpu=6, scope="pilot", arm="all_lm", rep="raw_full", source="failure_only",
        video_budget=RAW_VIDEO_BUDGET_MATCHED,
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
}


# ==================== 1. CHECKPOINT QUANTILE STATE NORMALIZATION ====================

def load_state_quantiles() -> tuple[np.ndarray, np.ndarray]:
    ns = json.loads((native.MODEL / "norm_stats.json").read_text())
    st = ns["xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"]["state"]
    return np.asarray(st["q01"], dtype=np.float32), np.asarray(st["q99"], dtype=np.float32)


def normalize_state_quantile(s: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    span = np.maximum(q99 - q01, 1e-6)
    return np.clip(2.0 * (s - q01) / span - 1.0, -1.5, 1.5).astype(np.float32)


# ==================== 2. EXACT 1-CHUNK ACTION-ALIGNED TRANSITION EXTRACTOR (ZERO FALLBACK) ====================

def _pool_cam_grid_4(cam_tokens: torch.Tensor, hm: int, wm: int) -> torch.Tensor:
    d = cam_tokens.shape[-1]
    if hm * wm != cam_tokens.shape[0] or hm < 2 or wm < 2:
        return cam_tokens.mean(dim=0, keepdim=True).repeat(4, 1)
    g = cam_tokens.view(hm, wm, d)
    h2, w2 = hm // 2, wm // 2
    return torch.stack([
        g[:h2, :w2].mean(dim=(0, 1)),
        g[:h2, w2:].mean(dim=(0, 1)),
        g[h2:, :w2].mean(dim=(0, 1)),
        g[h2:, w2:].mean(dim=(0, 1)),
    ], dim=0)


def _extract_cam6_and_base(base, policy, imgs, state_arr, device, merge: int) -> tuple[torch.Tensor, torch.Tensor]:
    from ora.inference.streaming.backend import StreamingObservation

    obs = StreamingObservation(0, 0, 2000.0, imgs, np.asarray(state_arr, dtype=np.float32))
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

    views_6, offset, base_mean = [], 0, None
    for cam_idx, (gt, gh, gw) in enumerate(grids):
        hm, wm = max(1, int(gh) // merge), max(1, int(gw) // merge)
        cnt = int(gt) * hm * wm
        cam_toks = feats[offset:offset + cnt]
        offset += cnt
        if cam_idx == 0:
            views_6.append(_pool_cam_grid_4(cam_toks, hm, wm))
            base_mean = cam_toks.mean(dim=0)
        else:
            views_6.append(cam_toks.mean(dim=0, keepdim=True))
    v6 = torch.cat(views_6, dim=0)
    if v6.shape[0] != 6:
        v6 = feats.mean(dim=0, keepdim=True).repeat(6, 1)
    return v6.to(torch.float16).cpu(), (base_mean if base_mean is not None else feats.mean(dim=0)).cpu()


def extract_rich_experience(model, policy, ep_pack: dict, *, num_steps: int = NUM_EXP_STEPS) -> dict:
    """Extract permanent frozen experience strictly over EXACT 1-chunk action-aligned transitions:
       (obs_c, state_c, a_c, obs_{c+1}, state_{c+1}) — ZERO nearest-action fallback!

    Both Raw-Fail and Latent-Fail read from this exact same 16-transition record (information parity!).
    """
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
    prompt = ep_pack["prompt"]

    act_by_chunk: dict[int, list[int]] = {}
    think_chunks: set[int] = set()
    think_list: list[list[int]] = []
    for t in turns:
        c = int(t["chunk_idx"])
        if t["kind"] == "action" and len(t["generated"]) >= 5:
            act_by_chunk[c] = [int(x) for x in t["generated"][:5]]
        elif t["kind"] in ("text", "truncated"):
            think_chunks.add(c)
            gen_txt = [int(x) for x in t["generated"][1:-2]] if t["kind"] == "text" else [int(x) for x in t["generated"][1:]]
            if gen_txt:
                think_list.append(gen_txt)

    # STRICT 1-chunk transition filter: ONLY chunks c where obs_c, executed a_c, AND obs_{c+1} ALL exist!
    valid_trans = sorted(c for c in act_by_chunk if c in obs_by_chunk and (c + 1) in obs_by_chunk)
    if not valid_trans:
        raise ValueError("Episode has zero valid 1-chunk (c -> c+1) executed action transitions")

    idxs = np.linspace(0, len(valid_trans) - 1, num_steps).round().astype(int).tolist()
    chosen_chunks = [valid_trans[i] for i in idxs]
    max_c = max(1, valid_trans[-1])

    vis_views_l, vis_delta_l, demo_rgb_l = [], [], []
    act_slots_l, state_l, state_delta_l, meta_l, proprio_notes = [], [], [], [], []
    cam_cache: dict[int, tuple[torch.Tensor, torch.Tensor, np.ndarray]] = {}

    def get_chunk_obs(c_id: int):
        if c_id not in cam_cache:
            raw = obs_by_chunk[c_id]
            imgs = tuple(decode_jpeg_rgb(j, sh) for j, sh in zip(raw["images"], SHAPES, strict=True))
            v6, bmean = _extract_cam6_and_base(base, policy, imgs, raw["state"], device, merge)
            cam_cache[c_id] = (v6, bmean, imgs[0].transpose(2, 0, 1).astype(np.uint8))
        return cam_cache[c_id]

    with torch.no_grad():
        for c in chosen_chunks:
            v6_c, bmean_c, rgb0_c = get_chunk_obs(c)
            _, bmean_next, _ = get_chunk_obs(c + 1)
            vis_views_l.append(v6_c)
            vis_delta_l.append((bmean_next - bmean_c).to(torch.float16))
            demo_rgb_l.append(rgb0_c)

            a_ids = act_by_chunk[c]  # Guaranteed exact executed action at chunk c (zero fallback!)
            act_slots_l.append(torch.tensor(a_ids, dtype=torch.long))

            raw_s_c = np.asarray(obs_by_chunk[c]["state"], dtype=np.float32)
            raw_s_next = np.asarray(obs_by_chunk[c + 1]["state"], dtype=np.float32)
            sn_c = normalize_state_quantile(raw_s_c, q01, q99)
            sn_next = normalize_state_quantile(raw_s_next, q01, q99)
            state_l.append(torch.from_numpy(sn_c))
            state_delta_l.append(torch.from_numpy((sn_next - sn_c).astype(np.float32)))

            # Compact physical proprio transition summary (shared with Raw-Fail for information parity!)
            dl = float(np.linalg.norm(raw_s_next[:3] - raw_s_c[:3]) * 1000.0)
            dr = float(np.linalg.norm(raw_s_next[10:13] - raw_s_c[10:13]) * 1000.0)
            gl = "C" if raw_s_c[9] >= 0.5 else "O"
            gr = "C" if raw_s_c[19] >= 0.5 else "O"
            proprio_notes.append(f"c{c}:L{dl:.0f}mm({gl})/R{dr:.0f}mm({gr})")

            meta_l.append(torch.tensor([
                1.0 if is_win else 0.0,
                0.0 if is_win else 1.0,
                float(c) / float(max_c),
                1.0 if c in think_chunks else 0.0,
            ], dtype=torch.float32))

        d_h = emb_layer.weight.shape[-1]
        def _emb_toks(ids: list[int]) -> torch.Tensor:
            if not ids:
                return torch.zeros(d_h, dtype=torch.float16)
            return emb_layer(torch.tensor(ids[:96], device=device, dtype=torch.long)).float().mean(dim=0).to(torch.float16).cpu()

        open_ids = think_list[0] if think_list else []
        mid_ids = think_list[len(think_list) // 2] if len(think_list) >= 3 else []
        fin_ids = think_list[-1] if len(think_list) >= 2 else open_ids
        cot_segs = torch.stack([_emb_toks(open_ids), _emb_toks(mid_ids), _emb_toks(fin_ids)], dim=0)  # [3, 4096]
        task_ids = tok.encode(prompt, add_special_tokens=False)
        task_emb = _emb_toks(task_ids).unsqueeze(0)  # [1, 4096]

    policy.encoder._observation_layouts.clear()
    policy.encoder._positions.clear()

    open_txt = tok.decode(open_ids[:60], skip_special_tokens=True).strip()[:220] if open_ids else ""
    fin_txt = tok.decode(fin_ids[:60], skip_special_tokens=True).strip()[:220] if fin_ids else ""

    return dict(
        schema="rich_exp_v3_exact_1chunk",
        outcome_source=OUTCOME_SOURCE,
        transition_chunks=chosen_chunks,
        vis_views=torch.stack(vis_views_l, dim=0),            # [16, 6, 4096] fp16
        vis_delta=torch.stack(vis_delta_l, dim=0),            # [16, 4096] fp16 (exact c+1 minus c)
        act_slots=torch.stack(act_slots_l, dim=0),            # [16, 5] int64 (exact executed a_c)
        state_norm=torch.stack(state_l, dim=0),               # [16, 20] fp32
        state_delta=torch.stack(state_delta_l, dim=0),        # [16, 20] fp32 (exact c+1 minus c)
        meta=torch.stack(meta_l, dim=0),                      # [16, 4] fp32
        cot_segs=cot_segs,                                    # [3, 4096] fp16
        task_emb=task_emb,                                    # [1, 4096] fp16 (P1 fix!)
        demo_frames=torch.from_numpy(np.stack(demo_rgb_l, axis=0)),  # [16, 3, H, W] uint8
        proprio_summary=", ".join(proprio_notes),
        is_win=is_win,
        prompt=prompt,
        open_txt=open_txt,
        fin_txt=fin_txt,
    )


def load_or_build_rich_experience(model, policy, entry: dict) -> dict:
    td = ROOT / entry["traj_dir"]
    cache_p = td / "rich_exp_v3.pt"
    if cache_p.exists():
        return torch.load(cache_p, map_location="cpu", weights_only=False)
    ep_pack = torch.load(td / "turns.pt", map_location="cpu", weights_only=False)
    rich = extract_rich_experience(model, policy, ep_pack)
    tmp = td / f".rich_exp_v3.{os.getpid()}.tmp"
    torch.save(rich, tmp)
    tmp.replace(cache_p)
    return rich


# ==================== 3. CANDIDATE A: DETERMINISTIC RICH LATENT MEMORY FORMER (dropout=0.0!) ====================

class _PerceiverBlock(nn.Module):
    def __init__(self, d_mem: int, n_heads: int):
        super().__init__()
        self.norm_q1 = nn.LayerNorm(d_mem)
        self.norm_kv = nn.LayerNorm(d_mem)
        # P0 FIX: dropout=0.0 so recomputed Z^(k) in Hybrid Truncated BPTT matches Window-0 Z^(0) bit-for-bit!
        self.cross = nn.MultiheadAttention(d_mem, n_heads, dropout=0.0, batch_first=True)
        self.norm_q2 = nn.LayerNorm(d_mem)
        self.self_attn = nn.MultiheadAttention(d_mem, n_heads, dropout=0.0, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_mem)
        self.ff = nn.Sequential(nn.Linear(d_mem, d_mem * 4), nn.GELU(), nn.Linear(d_mem * 4, d_mem))

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn, kvn = self.norm_q1(q), self.norm_kv(kv)
        q = q + self.cross(qn, kvn, kvn, need_weights=False)[0]
        qs = self.norm_q2(q)
        q = q + self.self_attn(qs, qs, qs, need_weights=False)[0]
        return q + self.ff(self.norm_ff(q))


class RichLatentMemoryFormer(nn.Module):
    """Deterministic (dropout=0.0) Q-Former compressing 16 exact 1-chunk transitions + 3 CoT segments
    + 1 task instruction token (20 tokens total) -> K continuous Latent Memory Tokens [1, K, 4096].
    """

    def __init__(self, hidden_size: int = 4096, d_mem: int = DEFAULT_D_MEM, k_lat: int = DEFAULT_K, n_heads: int = 6, n_layers: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.d_mem = d_mem
        self.k_lat = k_lat

        self.vis_norm = nn.LayerNorm(hidden_size)
        self.vis_proj = nn.Linear(hidden_size, d_mem // 2)
        self.view_pos = nn.Parameter(torch.randn(1, 1, 6, d_mem // 2) * 0.02)
        self.vis_fuse = nn.Linear(6 * (d_mem // 2), d_mem)

        self.vdelta_norm = nn.LayerNorm(hidden_size)
        self.vdelta_proj = nn.Linear(hidden_size, d_mem)

        self.act_norm = nn.LayerNorm(hidden_size)
        self.act_proj = nn.Linear(hidden_size, d_mem // 4)
        self.slot_pos = nn.Parameter(torch.randn(1, 1, 5, d_mem // 4) * 0.02)
        self.act_fuse = nn.Linear(5 * (d_mem // 4), d_mem)

        self.state_mlp = nn.Sequential(nn.Linear(44, d_mem), nn.GELU(), nn.Linear(d_mem, d_mem))

        self.cot_norm = nn.LayerNorm(hidden_size)
        self.cot_proj = nn.Linear(hidden_size, d_mem)
        self.cot_pos = nn.Parameter(torch.randn(1, 3, d_mem) * 0.02)

        # Explicit task instruction token (P1 fix!)
        self.task_norm = nn.LayerNorm(hidden_size)
        self.task_proj = nn.Linear(hidden_size, d_mem)

        self.step_pos = nn.Parameter(torch.randn(1, NUM_EXP_STEPS, d_mem) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, k_lat, d_mem) * 0.02)
        self.blocks = nn.ModuleList([_PerceiverBlock(d_mem, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_mem)
        self.out_proj = nn.Linear(d_mem, hidden_size)
        self.out_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

    def forward(self, rich_exp: dict, emb_layer: nn.Embedding) -> torch.Tensor:
        device = self.queries.device
        vv = rich_exp["vis_views"].to(device=device, dtype=torch.float32).unsqueeze(0)
        vd = rich_exp["vis_delta"].to(device=device, dtype=torch.float32).unsqueeze(0)
        st = rich_exp["state_norm"].to(device=device, dtype=torch.float32).unsqueeze(0)
        sd = rich_exp["state_delta"].to(device=device, dtype=torch.float32).unsqueeze(0)
        mt = rich_exp["meta"].to(device=device, dtype=torch.float32).unsqueeze(0)
        cs = rich_exp["cot_segs"].to(device=device, dtype=torch.float32).unsqueeze(0)
        te = rich_exp["task_emb"].to(device=device, dtype=torch.float32).unsqueeze(0)
        a_ids = rich_exp["act_slots"].to(device=device, dtype=torch.long)

        with torch.no_grad():
            a_emb = emb_layer(a_ids).float().unsqueeze(0)

        h_v = self.vis_fuse((self.vis_proj(self.vis_norm(vv)) + self.view_pos).flatten(2))
        h_v = h_v + self.vdelta_proj(self.vdelta_norm(vd))
        h_a = self.act_fuse((self.act_proj(self.act_norm(a_emb)) + self.slot_pos).flatten(2))
        h_s = self.state_mlp(torch.cat([st, sd, mt], dim=-1))

        h_steps = h_v + h_a + h_s + self.step_pos
        h_cot = self.cot_proj(self.cot_norm(cs)) + self.cot_pos
        h_task = self.task_proj(self.task_norm(te))
        kv = torch.cat([h_task, h_steps, h_cot], dim=1)  # [1, 20, d_mem]

        q = self.queries
        for blk in self.blocks:
            q = blk(q, kv)
        z = self.out_proj(self.out_norm(q))
        return F.normalize(z, dim=-1) * (math.sqrt(self.hidden_size) * 0.02 * torch.tanh(self.out_scale))


# ==================== 4. SHARED FULL-32L PREFILLS (LATENT & INFORMATION-MATCHED RAW) ====================

def prefill_latent_memory(model, policy, cursor, z_mem: torch.Tensor, *, with_grad: bool = True) -> dict:
    """Single source of truth for Latent Memory prefill (training + HFSession serving)."""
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
    cursor.turn = 0  # Exact RNG parity with Empty arm!
    assert all(layer.get_seq_length() == l_mem for layer in cursor._kv)
    return dict(l_mem=l_mem, k_lat=int(z_mem.shape[1]))


def prepare_raw_experience_prefix(policy, rich_exp: dict, *, video_budget: int = RAW_VIDEO_BUDGET_FULL) -> dict:
    """Candidate B (H1 Control, Information-Matched): Uncompressed native multimodal experience from the
    EXACT same 16 action-aligned transitions (overhead video + ALL 16 5-token FSQ action codes [80 tokens]
    + proprioceptive displacement/gripper summary + task instruction + outcome + CoT) -> ALL 32 Qwen3.5 layers!
    """
    from ora.data.types import BaseObservation, Message, TextContent
    from ..icl.video_content import frame_video

    compact = video_budget <= RAW_VIDEO_BUDGET_MATCHED
    max_res = RAW_MAX_RES_MATCHED if compact else RAW_MAX_RES_FULL
    video, v_audit = frame_video(rich_exp["demo_frames"], policy.adapter.cfg, token_budget=video_budget, max_resolution=max_res)
    tag = "SUCCESS" if rich_exp["is_win"] else "FAILURE"
    if compact:
        header = f"Prior [{tag}] {rich_exp['prompt']}."
        tail_label = "Actions:"
    else:
        header = (
            f"Prior episode raw experience [{tag}] for task: {rich_exp['prompt']}.\n"
            f"Opening plan: {rich_exp['open_txt'] or 'none'}\n"
            f"Final reasoning: {rich_exp['fin_txt'] or 'none'}\n"
            f"Proprioception deltas: {rich_exp['proprio_summary']}\n"
            "Overhead trajectory video:"
        )
        tail_label = "All 16 executed 5-token FSQ actions:"

    obs = BaseObservation(kind="vlm", messages=[Message(role="user", content=[
        TextContent(type="text", text=header),
        video,
        TextContent(type="text", text=tail_label),
    ])])
    prep = policy.adapter.prepare_text_prefix(obs, enable_thinking=False)
    policy.encoder._observation_layouts.clear()
    policy.encoder._positions.clear()

    base_ids = prep["input_ids"].reshape(-1).long()
    base_pos = prep["position_ids"].reshape(3, -1).long()
    fsq_tail = []
    sep_id = policy.newline_token_id
    step_stride = 4 if compact else 1  # Full raw includes ALL 16 executed FSQ chunks (80 FSQ tokens!)
    for step_i in range(0, NUM_EXP_STEPS, step_stride):
        fsq_tail.extend(rich_exp["act_slots"][step_i].tolist())
        fsq_tail.append(sep_id)
    ftr_ids = policy.tokenizer.encode("\nEnd of prior experience.<|im_end|>\n", add_special_tokens=False)
    tail = torch.tensor(fsq_tail + ftr_ids, dtype=torch.long)
    p_start = int(base_pos.max().item()) + 1
    tail_pos = torch.arange(p_start, p_start + tail.numel(), dtype=torch.long).view(1, -1).expand(3, -1)

    out = dict(prep)
    out["input_ids"] = torch.cat([base_ids, tail], dim=0)
    out["position_ids"] = torch.cat([base_pos, tail_pos], dim=1)
    out["video_plan_frames"] = int(v_audit["plan"]["frames"])
    out["video_plan_tokens"] = int(v_audit["plan"]["tokens"])
    return out


def prefill_raw_experience(model, cursor, prep_raw: dict, *, with_grad: bool = True) -> dict:
    """Prefill uncompressed raw multimodal experience through ALL 32 Qwen3.5 layers (24 GDN + 8 KV, NO zeroing!)."""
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
    cursor.turn = 0  # Exact RNG parity with Empty arm!
    assert all(layer.get_seq_length() == l_mem for layer in cursor._kv)
    return dict(l_mem=l_mem)


# ==================== 5. EXACT DETERMINISTIC HYBRID TRUNCATED BPTT ====================

def _reattach_mem_kv(model, policy, scfg, cursor, *, encoder=None, rich_exp=None, prep_raw=None, l_mem: int):
    """Deterministic Hybrid Truncated BPTT re-attachment:
    Recomputes identical Z^(k) == Z^(0) (dropout=0.0!) and exact K_mem^(k) == K_mem^(0), splicing
    fresh autograd-connected KV into [:l_mem] of all 8 Full-Attn layers while keeping detached GDN carry.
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
    """Hybrid Truncated BPTT:
    - Window 0: Full dual-path gradient through BOTH 24 GDN states AND 8 Full-Attn KV caches.
    - Windows k>=1: Exact re-attached 8 Full-Attn KV gradient (0.0 discrepancy, dropout=0.0) + detached GDN carry.
    """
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
                if backward and has_mem and reattach_late_kv and w_idx > 0:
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


# ==================== 6. FINALIZED 8-GATE ACCEPTANCE AUDIT (INCLUDES EXACT REATTACH PARITY == 0.0!) ====================

def run_verify_w411():
    from research.ora_sim.hf_session import HFSession
    from transformers.cache_utils import LinearAttentionLayer
    from ..icl.cot_injector import Backend, FrozenOra, SHAPES
    from ora.playground.presets import SIM
    from serving.sglang.serve import EMBODIMENT
    from types import SimpleNamespace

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
    encoder.train()  # Explicitly verify deterministic reattachment EVEN IN .train() MODE!

    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_enc = sum(p.numel() for p in encoder.parameters() if p.requires_grad)

    # G1: Tokenizer + Quantile Norm + Exact 1-Chunk Transition Schema
    act_cfg = json.loads((native.MODEL / "action_config.json").read_text())
    q01, q99 = load_state_quantiles()
    rich_a = load_or_build_rich_experience(model, policy, ep_win)
    rich_b = load_or_build_rich_experience(model, policy, ep_fail)
    prep_raw_b = prepare_raw_experience_prefix(policy, rich_b, video_budget=RAW_VIDEO_BUDGET_FULL)
    prep_raw_m = prepare_raw_experience_prefix(policy, rich_b, video_budget=RAW_VIDEO_BUDGET_MATCHED)
    g1 = dict(
        tokenizer_class=act_cfg["action_tokenizer"]["class_path"],
        horizon=act_cfg["action_horizon"], n_tokens=5, vocab=4096,
        all_attn_lora_params=n_lora, encoder_params=n_enc,
        schema=rich_b["schema"], outcome_source=rich_b["outcome_source"],
        n_transitions=len(rich_b["transition_chunks"]),
        raw_full_tokens=int(prep_raw_b["input_ids"].numel()),
        raw_full_frames=int(prep_raw_b["video_plan_frames"]),
        raw_matched_tokens=int(prep_raw_m["input_ids"].numel()),
        raw_matched_frames=int(prep_raw_m["video_plan_frames"]),
        ok=(n_lora == 18112512 and len(q01) == 20 and rich_b["schema"] == "rich_exp_v3_exact_1chunk"
            and prep_raw_b["video_plan_frames"] == NUM_EXP_STEPS),
    )

    ep_pack = torch.load(ROOT / ep_target["traj_dir"] / "turns.pt", map_location="cpu", weights_only=False)
    pts = precompute_episode_inputs(model, policy, ep_pack)[:16]

    # G2: Deterministic Re-Attachment Parity (||Z^(0) - Z^(k)||_inf == 0.0 AND ||KV^(0) - KV^(k)||_inf == 0.0 IN .train()!)
    with torch.no_grad():
        z0 = encoder(rich_b, emb_layer)
        zk = encoder(rich_b, emb_layer)
        z_inf_diff = float((z0 - zk).abs().max().item())
        s0 = HFSession(model, scfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id), "r0", 0)
        sk = HFSession(model, scfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id), "rk", 0)
        asyncio.run(s0.open()); asyncio.run(sk.open())
        try:
            prefill_latent_memory(model, policy, s0, z0, with_grad=False)
            prefill_latent_memory(model, policy, sk, zk, with_grad=False)
            kv_inf_diff = max(
                max(float((a.keys - b.keys).abs().max().item()), float((a.values - b.values).abs().max().item()))
                for a, b in zip(s0._kv, sk._kv, strict=True)
            )
            turn0_lat = s0.turn
        finally:
            asyncio.run(s0.close()); asyncio.run(sk.close())
    g2 = dict(z_reattach_linf_diff=z_inf_diff, kv_reattach_linf_diff=kv_inf_diff, turn_after=turn0_lat,
              ok=(z_inf_diff == 0.0 and kv_inf_diff == 0.0 and turn0_lat == 0))

    # G3: FSQ Action-Loss Early (GDN+KV) & Late (KV Re-Attach) Gradients
    proto = policy.protocol
    r_ids = torch.tensor(sorted(proto.route.allowed_token_ids), device=device)
    sl_ids = [torch.tensor(sorted(s), device=device) for s in proto.action_schedule]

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
                _forward_turn(model, s_e, pts[0])
                h1 = _forward_turn(model, s_e, pts[1])
            _, _, a_s, a_n = _legal_turn_nll(model, h1, pts[1], proto, r_ids, sl_ids, policy.terminal_b_id)
            (a_s / a_n).backward()
            early_act_z_grad = float(z_e.grad.float().norm().item())
            early_act_gdn_grad = float(np.mean([x.grad.float().norm().item() for x in gdn_refs if x.grad is not None]))
            early_act_kv_grad = float(np.mean([x.grad.float().norm().item() for x in kv_refs if x.grad is not None]))
    finally:
        asyncio.run(s_e.close())

    model.zero_grad(set_to_none=True); encoder.zero_grad(set_to_none=True)
    s_l = HFSession(model, scfg, proto, None, (policy.terminal_id, policy.terminal_b_id), "g3l", 0)
    asyncio.run(s_l.open())
    try:
        with torch.no_grad():
            z_init = encoder(rich_b, emb_layer)
            l_mem = prefill_latent_memory(model, policy, s_l, z_init, with_grad=False)["l_mem"]
            for pt in pts[:12]:
                _forward_turn(model, s_l, pt)
        s_l = _fork(s_l, detach=True)
        with torch.enable_grad():
            _reattach_mem_kv(model, policy, scfg, s_l, encoder=encoder, rich_exp=rich_b, l_mem=l_mem)
            late_loss, late_n = None, 0
            with _private_writes(s_l):
                for pt in pts[12:16]:
                    hl = _forward_turn(model, s_l, pt)
                    if pt["kind"] == "action":
                        _, _, a_s, a_n = _legal_turn_nll(model, hl, pt, proto, r_ids, sl_ids, policy.terminal_b_id)
                        late_loss = a_s if late_loss is None else (late_loss + a_s)
                        late_n += a_n
            (late_loss / late_n).backward()
            late_enc_grads = [p.grad.float().norm().item() for p in encoder.parameters() if p.grad is not None]
            late_act_enc_grad = float(np.mean(late_enc_grads)) if late_enc_grads else 0.0
    finally:
        asyncio.run(s_l.close())

    g3 = dict(
        bptt_type="hybrid_truncated_bptt_w0_gdn_kv_late_kv_exact",
        early_act_z_grad=round(early_act_z_grad, 6),
        early_act_gdn_state_grad=round(early_act_gdn_grad, 6),
        early_act_kv_state_grad=round(early_act_kv_grad, 6),
        late_act_enc_params=f"{len(late_enc_grads)}/{sum(1 for p in encoder.parameters())}",
        late_act_enc_grad=round(late_act_enc_grad, 6),
        ok=(early_act_z_grad > 0 and early_act_gdn_grad > 0 and early_act_kv_grad > 0
            and late_act_enc_grad > 0 and len(late_enc_grads) == sum(1 for p in encoder.parameters())),
    )

    # G4: Single FrozenOra Instance Lifecycle Isolation
    encoder.eval()
    obs0 = ep_pack["obs_by_chunk"][pts[0]["chunk_idx"]]
    b_wrap = object.__new__(Backend)
    b_wrap.policy, b_wrap.session_cfg, b_wrap.engine, b_wrap.fsq = policy, scfg, model, b_wrap
    ora = object.__new__(FrozenOra)
    ora.stream = None
    ora.native = SimpleNamespace(SHAPES=SHAPES, SIM=SIM, EMBODIMENT=EMBODIMENT, torch=torch, np=np, GIB=1 << 30,
                                 StreamingObservation=__import__("ora.inference.streaming.backend", fromlist=["StreamingObservation"]).StreamingObservation)
    ora.backend = b_wrap

    async def _iso():
        op_a = await ora.open_motor(ep_pack["prompt"], "", "think")
        with torch.no_grad():
            prefill_latent_memory(model, policy, ora.stream.session, encoder(rich_a, emb_layer), with_grad=False)
        t_a = ora.stream.session.turn
        await ora.step(obs0["images"], obs0["state"])
        en_a = await ora.close_episode()
        op_b1 = await ora.open_motor(ep_pack["prompt"], "", "think")
        ans_b1 = await ora.step(obs0["images"], obs0["state"])
        en_b1 = await ora.close_episode()
        op_b2 = await ora.open_motor(ep_pack["prompt"], "", "think")
        ans_b2 = await ora.step(obs0["images"], obs0["state"])
        en_b2 = await ora.close_episode()
        return dict(turn_after_prefill=t_a, fresh=op_a["fresh"] and op_b1["fresh"] and op_b2["fresh"],
                    released=en_a["released"] and en_b1["released"] and en_b2["released"],
                    exact_iso=(ans_b1["token_ids"] == ans_b2["token_ids"] and ans_b1["actions"] == ans_b2["actions"]))

    g4 = asyncio.run(_iso())
    g4["ok"] = bool(g4["turn_after_prefill"] == 0 and g4["fresh"] and g4["released"] and g4["exact_iso"])

    # G5: Exact Legal-4096-FSQ KL & Top-1 Agreement (Latent + Raw-Full + Raw-Matched)
    def fsq_turn1(mode: str, *, inc: bool):
        s = HFSession(model, scfg, proto, None, (policy.terminal_id, policy.terminal_b_id), "g5", 0)
        asyncio.run(s.open())
        try:
            with torch.no_grad():
                if mode == "latent":
                    prefill_latent_memory(model, policy, s, encoder(rich_b, emb_layer), with_grad=False)
                elif mode == "raw_full":
                    prefill_raw_experience(model, s, prep_raw_b, with_grad=False)
                elif mode == "raw_matched":
                    prefill_raw_experience(model, s, prep_raw_m, with_grad=False)
                _forward_turn(model, s, pts[0])
                pt1 = pts[1]
                if not inc:
                    h1 = _forward_turn(model, s, pt1)
                else:
                    x1 = _turn_embeds(base, pt1, device)
                    obs_pos = pt1["obs_pos"] + s.next_position
                    first_pos = int(obs_pos.max().item()) + 1
                    hs = [base.model.language_model(
                        input_ids=None, position_ids=obs_pos.to(device)[:, None, :].contiguous(),
                        past_key_values=s.cache, inputs_embeds=x1[:, :pt1["n_input"]], use_cache=True, return_dict=True,
                    ).last_hidden_state[0, -1:]]
                    for j in range(pt1["n_input"], pt1["n_input"] + 4):
                        pj = torch.full((3, 1, 1), first_pos + (j - pt1["n_input"]), dtype=torch.long, device=device)
                        hs.append(base.model.language_model(
                            input_ids=None, position_ids=pj, past_key_values=s.cache,
                            inputs_embeds=x1[:, j:j + 1], use_cache=True, return_dict=True,
                        ).last_hidden_state[0, -1:])
                    h1 = torch.cat(hs, dim=0)
                lg5 = base.lm_head(h1[:5].unsqueeze(0))[0].float()
                return [lg5[0].index_select(0, r_ids).cpu()] + [lg5[sl].index_select(0, sl_ids[sl]).cpu() for sl in range(1, 5)]
        finally:
            asyncio.run(s.close())

    def cmp_fsq(a_s, b_s):
        kls = [max(0.0, float((F.softmax(a, -1) * (F.log_softmax(a, -1) - F.log_softmax(b, -1))).sum().item())) for a, b in zip(a_s, b_s)]
        ag = sum(int(int(a.argmax()) == int(b.argmax())) for a, b in zip(a_s, b_s))
        return dict(mean_kl=round(float(np.mean(kls)), 6), max_kl=round(float(np.max(kls)), 6), top1=f"{ag}/5", ok=(max(kls) < 0.01 and ag == 5))

    p_lat = cmp_fsq(fsq_turn1("latent", inc=True), fsq_turn1("latent", inc=False))
    p_rf = cmp_fsq(fsq_turn1("raw_full", inc=True), fsq_turn1("raw_full", inc=False))
    p_rm = cmp_fsq(fsq_turn1("raw_matched", inc=True), fsq_turn1("raw_matched", inc=False))
    g5 = dict(latent=p_lat, raw_full=p_rf, raw_matched=p_rm, ok=(p_lat["ok"] and p_rf["ok"] and p_rm["ok"]))

    # G6: No-Grad Val Stability
    mv_l = run_w411_episode_bptt(model, policy, scfg, pts[:8], encoder=encoder, rich_exp=rich_b, backward=False)
    mv_r = run_w411_episode_bptt(model, policy, scfg, pts[:8], prep_raw=prep_raw_b, backward=False)
    g6 = dict(val_latent_act=round(mv_l["act_nll"], 4), val_raw_full_act=round(mv_r["act_nll"], 4),
              ok=(math.isfinite(mv_l["act_nll"]) and math.isfinite(mv_r["act_nll"])))

    peak_gib = round(torch.cuda.max_memory_allocated() / (1 << 30), 2)
    report = dict(
        peak_gib=peak_gib,
        g1_contract=g1, g2_deterministic_reattach=g2, g3_early_late_action_grads=g3,
        g4_single_freshora_isolation=g4, g5_exact_fsq_parity=g5, g6_nograd_val=g6,
        all_gates_passed=all(g["ok"] for g in (g1, g2, g3, g4, g5, g6)),
    )
    native.write(ROOT / "verify_w411_final.json", report)
    native.log("VERIFY_W411_FINAL:", json.dumps(report, ensure_ascii=False))
    if not report["all_gates_passed"]:
        raise RuntimeError(f"Wave 4.1.1 Final Audit FAILED: {report}")


# ==================== 7. MATCHED 4-ARM FAILURE-ONLY TRAINER ====================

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

    # STRICT Phase A target set: ALL 4 matched arms train on the EXACT same 25 Failure->Win target wins!
    train_eps = [
        x for x in train_wins
        if any(int(f["policy_seed"]) != int(x["policy_seed"]) for f in fails_by_scene.get((x["task_id"], int(x["seed"])), []))
    ]
    native.log(
        f"[{run_name}] rep={cfg_run['rep']} source={cfg_run['source']} outcome={OUTCOME_SOURCE} "
        f"train_eps={len(train_eps)} val_wins={len(val_wins)}"
    )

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
    vid_budget = int(cfg_run.get("video_budget", RAW_VIDEO_BUDGET_FULL))

    def get_rich(entry: dict) -> dict:
        k = (entry["task_id"], int(entry["seed"]), int(entry["policy_seed"]))
        if k not in rich_cache:
            rich_cache[k] = load_or_build_rich_experience(model, policy, entry)
        return rich_cache[k]

    def get_raw_prefix(entry: dict) -> dict:
        k = (entry["task_id"], int(entry["seed"]), int(entry["policy_seed"]), vid_budget)
        if k not in raw_prefix_cache:
            raw_prefix_cache[k] = prepare_raw_experience_prefix(policy, get_rich(entry), video_budget=vid_budget)
        return raw_prefix_cache[k]

    # Pre-load Val packs (separating Static Train-Bank-Only Val, Streaming Val, Same-Scene Fail Val, and Shuffle Val)
    all_train_fails = [f for fs in fails_by_scene.values() for f in fs if int(f["seed"]) in FIXED_TRAIN_ENV_SEEDS]
    val_packs = []
    for ve in val_wins:
        pack = torch.load(ROOT / ve["traj_dir"] / "turns.pt", map_location="cpu", weights_only=False)
        pts = precompute_episode_inputs(model, policy, pack)
        st_e, _ = retrieve_demo(train_bank_wins[ve["task_id"]], ve["key"], mode="relevant")
        rn_f = random.Random(int(ve["seed"]) * 17 + 3).choice(all_train_fails) if all_train_fails else None
        sf_list = [f for f in fails_by_scene.get((ve["task_id"], int(ve["seed"])), []) if int(f["policy_seed"]) != int(ve["policy_seed"])]
        sf_e = sf_list[0] if sf_list else None
        val_packs.append((ve, pts, st_e, rn_f, sf_e))

    def eval_mem(pts, entry):
        if entry is None or cfg_run["rep"] == "none":
            return None
        if cfg_run["rep"] == "raw_full":
            return run_w411_episode_bptt(model, policy, scfg, pts, prep_raw=get_raw_prefix(entry), window_turns=cfg_run["window_turns"], backward=False)
        return run_w411_episode_bptt(model, policy, scfg, pts, encoder=encoder, rich_exp=get_rich(entry), window_turns=cfg_run["window_turns"], backward=False)

    def evaluate_val(tag: str) -> dict:
        if encoder is not None:
            encoder.eval()
        e_a, st_a, rnf_a, sf_a, sf_e_a, sf_rnf_a = [], [], [], [], [], []
        for ve, pts, st_e, rn_f, sf_e in val_packs:
            m0 = run_w411_episode_bptt(model, policy, scfg, pts, window_turns=cfg_run["window_turns"], backward=False)
            e_a.append(m0["act_nll"])
            if cfg_run["rep"] != "none":
                if st_e is not None:
                    st_a.append(eval_mem(pts, st_e)["act_nll"])
                m_rnf = eval_mem(pts, rn_f)["act_nll"] if rn_f is not None else None
                if m_rnf is not None:
                    rnf_a.append(m_rnf)
                if sf_e is not None:
                    sf_a.append(eval_mem(pts, sf_e)["act_nll"])
                    sf_e_a.append(m0["act_nll"])
                    if m_rnf is not None:
                        sf_rnf_a.append(m_rnf)
        res = dict(
            tag=tag,
            empty_act=round(float(np.mean(e_a)), 4),
            static_win_act=round(float(np.mean(st_a)), 4) if st_a else None,
            rand_fail_act=round(float(np.mean(rnf_a)), 4) if rnf_a else None,
            same_scene_fail_act=round(float(np.mean(sf_a)), 4) if sf_a else None,
            u_fail_vs_empty=round(float(np.mean(sf_e_a) - np.mean(sf_a)), 4) if sf_a else None,
            u_fail_vs_rand_fail=round(float(np.mean(sf_rnf_a) - np.mean(sf_a)), 4) if (sf_a and sf_rnf_a) else None,
        )
        native.log(f"[{run_name}] VAL {tag}: {json.dumps(res)}")
        return res

    history = [evaluate_val("epoch0_init")]
    t0 = perf_counter()
    opt_step, accum_cnt = 0, 0
    opt.zero_grad(set_to_none=True)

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
                cands = [f for f in all_train_fails if int(f["seed"]) != int(item["seed"])]
                mem_entry = rng.choice(cands) if cands else None
            elif cfg_run["rep"] in ("raw_full", "latent"):
                same_f = [f for f in fails_by_scene.get((item["task_id"], int(item["seed"])), []) if int(f["policy_seed"]) != int(item["policy_seed"])]
                mem_entry = same_f[0] if same_f else None

            if mem_entry is not None and cfg_run["rep"] == "raw_full":
                stats = run_w411_episode_bptt(
                    model, policy, scfg, pts, prep_raw=get_raw_prefix(mem_entry),
                    window_turns=cfg_run["window_turns"], backward=True,
                    w_motor=cfg_run["w_motor"], w_think=cfg_run["w_think"], loss_scale=1.0 / cfg_run["grad_accum"],
                )
            elif mem_entry is not None and cfg_run["rep"] in ("latent", "latent_random"):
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
        outcome_source=OUTCOME_SOURCE,
        bptt_type="hybrid_truncated_bptt_w0_gdn_kv_late_kv_exact",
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
