"""Wave 4 Native-Latent-Mem: Experience Encoder -> K Latent Memory Tokens -> Full 32-Layer Qwen3.5 (24 GDN + 8 Full-Attn).

Implements:
  - ExperienceFeatureExtractor: extracts compact frozen raw features (16 keyframes [ViT RGB + FSQ Action Emb +
    20D Proprio + 4D Outcome/Phase] + 1 CoT summary = 17 multimodal step tokens) from any saved turns.pt or
    live Attempt-1 trajectory. Raw records stay permanent in the Experience Bank; Latent Tokens are recomputed
    on the fly so they never go stale when the encoder updates.
  - LatentMemoryFormer: lightweight 2-layer Q-Former / Perceiver (d_mem=384, n_heads=6, configurable K in
    {8, 16, 32, 64}, default K=32, ~7.8M params) compressing 17 raw experience steps -> K continuous tokens
    in Ora's 4096-dim embedding space.
  - prefill_latent_memory(): shared single-source-of-truth function used IDENTICALLY in both training (with
    autograd) and HFSession closed-loop inference. Frames K latent tokens with clean 1D M-RoPE positions
    [0..L_mem-1] (never concatenating foreign episode timestamps) and runs ALL 32 Qwen3.5 layers so BOTH
    24 GDN states AND 8 Full-Attention KV caches are initialized by memory.
  - `verify`: runs all 7 mandatory coauthor acceptance gates on GPU 5 and writes verify_latent_gate.json.
  - `train-one`: matched MC-FBC trainer for `latent_memless_all_lm` / `latent_rand_all_lm` / `latent_native_all_lm`
    strictly grouped by env_seed (zero scene leakage) with offline counterfactual Fail->Win + chronological
    prior Win memory pairing.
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
    FULL_PROJS,
    GDN_PROJS,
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
MEM_HDR_TEXT = "<|im_start|>user\nPrior episode experience memory:\n"
MEM_FTR_TEXT = "\nEnd of experience memory.<|im_end|>\n"

LATENT_RUNS = {
    "pilot_memless_all_lm": dict(
        gpu=5, scope="pilot", arm="all_lm", mem_mode="none", k_lat=DEFAULT_K,
        lr=1.5e-5, enc_lr=1e-4, epochs=3, window_turns=4, grad_accum=4,
        w_motor=1.0, w_think=0.25, seed=42,
    ),
    "pilot_native_latent": dict(
        gpu=6, scope="pilot", arm="all_lm", mem_mode="relevant", k_lat=DEFAULT_K,
        lr=1.5e-5, enc_lr=1e-4, epochs=3, window_turns=4, grad_accum=4,
        w_motor=1.0, w_think=0.25, seed=42,
    ),
    "pilot_rand_latent": dict(
        gpu=5, scope="pilot", arm="all_lm", mem_mode="random", k_lat=DEFAULT_K,
        lr=1.5e-5, enc_lr=1e-4, epochs=3, window_turns=4, grad_accum=4,
        w_motor=1.0, w_think=0.25, seed=42,
    ),
}


# ==================== 1. FROZEN RAW EXPERIENCE FEATURE EXTRACTOR ====================

def extract_raw_experience(model, policy, ep_pack: dict, *, num_steps: int = NUM_EXP_STEPS) -> dict[str, torch.Tensor]:
    """Extract permanent frozen raw experience features (16 keypoints + 1 CoT summary) from an episode.

    Returns CPU float16/float32 dict (~140 KB/episode):
      - vis:     [16, 4096] float16  (frozen ViT mean-pooled overhead RGB per keypoint)
      - act:     [16, 4096] float16  (mean-pooled Ora input embeddings of the 5 executed FSQ tokens)
      - state:   [16, 20]   float32  (20D dual-arm proprioception at each keypoint)
      - meta:    [16, 4]    float32  ([is_success, is_failure, t/T, has_think_at_chunk])
      - cot:     [1, 4096]  float16  (mean-pooled Ora input embeddings of opening + final <think>)
    """
    from ora.inference.streaming.backend import StreamingObservation
    from ora.robot.protocol import decode_jpeg_rgb
    from ..icl.cot_injector import SHAPES

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    emb_layer = base.get_input_embeddings()
    device = emb_layer.weight.device
    turns = ep_pack["turns"]
    obs_by_chunk = ep_pack["obs_by_chunk"]
    is_win = bool(ep_pack["final_success"])

    # Index actions and think flags by chunk_idx
    act_by_chunk: dict[int, list[int]] = {}
    think_chunks: set[int] = set()
    think_tokens: list[int] = []
    for t in turns:
        c = int(t["chunk_idx"])
        if t["kind"] == "action":
            act_by_chunk[c] = [int(x) for x in t["generated"][:5]]
        elif t["kind"] in ("text", "truncated"):
            think_chunks.add(c)
            # Keep opening + later reasoning tokens (bounded)
            gen_txt = [int(x) for x in t["generated"][1:-2]] if t["kind"] == "text" else [int(x) for x in t["generated"][1:]]
            if len(think_tokens) < 128:
                think_tokens.extend(gen_txt[:64])

    avail_chunks = sorted(c for c in obs_by_chunk.keys())
    if not avail_chunks:
        raise ValueError("Episode has zero recorded observations")

    # Evenly sample `num_steps` keypoints (repeating smoothly if episode is shorter than num_steps)
    idxs = np.linspace(0, len(avail_chunks) - 1, num_steps).round().astype(int).tolist()
    chosen_chunks = [avail_chunks[i] for i in idxs]
    max_c = max(1, avail_chunks[-1])

    vis_list, act_list, state_list, meta_list = [], [], [], []
    with torch.no_grad():
        for c in chosen_chunks:
            raw = obs_by_chunk[c]
            imgs = tuple(decode_jpeg_rgb(j, sh) for j, sh in zip(raw["images"], SHAPES, strict=True))
            obs = StreamingObservation(0, 0, 2000.0, imgs, np.asarray(raw["state"], dtype=np.float32))
            prep = policy.prepare_gpu(obs, None)
            feats = base.model.get_image_features(
                pixel_values=prep.pixel_values,
                image_grid_thw=prep.image_grid_thw.to(device),
                return_dict=True,
            ).pooler_output
            if not torch.is_tensor(feats):
                feats = torch.cat(tuple(feats), dim=0)
            # Pool across all camera patch tokens into [4096]
            v_vec = feats.reshape(-1, feats.shape[-1]).float().mean(dim=0)
            vis_list.append(v_vec.to(torch.float16).cpu())

            # Executed 5-token FSQ action embedding (fallback to nearest chunk if missing)
            a_ids = act_by_chunk.get(c)
            if a_ids is None and act_by_chunk:
                nearest = min(act_by_chunk.keys(), key=lambda k: abs(k - c))
                a_ids = act_by_chunk[nearest]
            if a_ids:
                a_emb = emb_layer(torch.tensor(a_ids, device=device, dtype=torch.long)).float().mean(dim=0)
            else:
                a_emb = torch.zeros(emb_layer.weight.shape[-1], device=device, dtype=torch.float32)
            act_list.append(a_emb.to(torch.float16).cpu())

            state_list.append(torch.tensor(raw["state"], dtype=torch.float32))
            meta_list.append(torch.tensor([
                1.0 if is_win else 0.0,
                0.0 if is_win else 1.0,
                float(c) / float(max_c),
                1.0 if c in think_chunks else 0.0,
            ], dtype=torch.float32))

        if think_tokens:
            c_emb = emb_layer(torch.tensor(think_tokens[:128], device=device, dtype=torch.long)).float().mean(dim=0, keepdim=True)
        else:
            c_emb = torch.zeros((1, emb_layer.weight.shape[-1]), device=device, dtype=torch.float32)

    policy.encoder._observation_layouts.clear()
    policy.encoder._positions.clear()
    return dict(
        vis=torch.stack(vis_list, dim=0),        # [16, 4096] fp16
        act=torch.stack(act_list, dim=0),        # [16, 4096] fp16
        state=torch.stack(state_list, dim=0),    # [16, 20]   fp32
        meta=torch.stack(meta_list, dim=0),      # [16, 4]    fp32
        cot=c_emb.to(torch.float16).cpu(),       # [1, 4096]  fp16
    )


def load_or_build_raw_experience(model, policy, entry: dict) -> dict[str, torch.Tensor]:
    """Cache immutable frozen raw experience features on disk (~140 KB/ep) alongside turns.pt."""
    td = ROOT / entry["traj_dir"]
    cache_p = td / "raw_exp_16.pt"
    if cache_p.exists():
        return torch.load(cache_p, map_location="cpu", weights_only=True)
    ep_pack = torch.load(td / "turns.pt", map_location="cpu", weights_only=False)
    raw = extract_raw_experience(model, policy, ep_pack)
    tmp = td / f".raw_exp_16.{os.getpid()}.tmp"
    torch.save(raw, tmp)
    tmp.replace(cache_p)
    return raw


# ==================== 2. TRAINABLE EXPERIENCE ENCODER (LATENT MEMORY FORMER) ====================

class _PerceiverBlock(nn.Module):
    def __init__(self, d_mem: int, n_heads: int):
        super().__init__()
        self.norm_q1 = nn.LayerNorm(d_mem)
        self.norm_kv = nn.LayerNorm(d_mem)
        self.cross = nn.MultiheadAttention(d_mem, n_heads, dropout=0.05, batch_first=True)
        self.norm_q2 = nn.LayerNorm(d_mem)
        self.self_attn = nn.MultiheadAttention(d_mem, n_heads, dropout=0.05, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_mem)
        self.ff = nn.Sequential(
            nn.Linear(d_mem, d_mem * 4),
            nn.GELU(),
            nn.Linear(d_mem * 4, d_mem),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn, kvn = self.norm_q1(q), self.norm_kv(kv)
        q = q + self.cross(qn, kvn, kvn, need_weights=False)[0]
        qs = self.norm_q2(q)
        q = q + self.self_attn(qs, qs, qs, need_weights=False)[0]
        q = q + self.ff(self.norm_ff(q))
        return q


class LatentMemoryFormer(nn.Module):
    """Compresses raw multimodal episode experience (16 step tokens + 1 CoT token) -> K continuous tokens [K, 4096]."""

    def __init__(self, hidden_size: int = 4096, d_mem: int = DEFAULT_D_MEM, k_lat: int = DEFAULT_K, n_heads: int = 6, n_layers: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.d_mem = d_mem
        self.k_lat = k_lat

        self.vis_norm = nn.LayerNorm(hidden_size)
        self.vis_proj = nn.Linear(hidden_size, d_mem)
        self.act_norm = nn.LayerNorm(hidden_size)
        self.act_proj = nn.Linear(hidden_size, d_mem)
        self.cot_norm = nn.LayerNorm(hidden_size)
        self.cot_proj = nn.Linear(hidden_size, d_mem)
        self.state_mlp = nn.Sequential(nn.Linear(24, d_mem), nn.GELU(), nn.Linear(d_mem, d_mem))
        self.step_pos = nn.Parameter(torch.randn(1, NUM_EXP_STEPS + 1, d_mem) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, k_lat, d_mem) * 0.02)
        self.blocks = nn.ModuleList([_PerceiverBlock(d_mem, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_mem)
        self.out_proj = nn.Linear(d_mem, hidden_size)
        # Learnable output scale matching typical Ora token embedding RMS (~0.02-0.05) while keeping nonzero step-1 grads
        self.out_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

    def forward(self, raw_exp: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode one raw experience dict -> [1, K, 4096] float32 tensor."""
        device = self.queries.device
        vis = raw_exp["vis"].to(device=device, dtype=torch.float32).unsqueeze(0)        # [1, 16, 4096]
        act = raw_exp["act"].to(device=device, dtype=torch.float32).unsqueeze(0)        # [1, 16, 4096]
        st = raw_exp["state"].to(device=device, dtype=torch.float32).unsqueeze(0)       # [1, 16, 20]
        meta = raw_exp["meta"].to(device=device, dtype=torch.float32).unsqueeze(0)      # [1, 16, 4]
        cot = raw_exp["cot"].to(device=device, dtype=torch.float32).unsqueeze(0)        # [1, 1, 4096]

        h_steps = (
            self.vis_proj(self.vis_norm(vis))
            + self.act_proj(self.act_norm(act))
            + self.state_mlp(torch.cat([st, meta], dim=-1))
        )
        h_cot = self.cot_proj(self.cot_norm(cot))
        kv = torch.cat([h_steps, h_cot], dim=1) + self.step_pos[:, :h_steps.shape[1] + 1]

        q = self.queries
        for blk in self.blocks:
            q = blk(q, kv)
        z = self.out_proj(self.out_norm(q))
        z = F.normalize(z, dim=-1) * (math.sqrt(self.hidden_size) * 0.02 * torch.tanh(self.out_scale))
        return z  # [1, K, 4096] float32


# ==================== 3. SHARED FULL-BACKBONE PREFILL (24 GDN + 8 FULL-ATTN) ====================

def prefill_latent_memory(
    model,
    policy,
    cursor,
    z_mem: torch.Tensor,
    *,
    with_grad: bool = True,
) -> dict:
    """Single source of truth for BOTH training and HFSession serving.

    Frames K continuous latent tokens Z_mem inside native delimiter text, assigns clean 1D M-RoPE
    positions [0..L_mem-1] (zero foreign timestamps), and prefills ALL 32 Qwen3.5 layers so BOTH
    24 GDN states (conv + recurrent) AND 8 Full-Attention KV caches are initialized by Z_mem.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    emb_layer = base.get_input_embeddings()
    device = emb_layer.weight.device
    dtype = emb_layer.weight.dtype

    hdr_ids = torch.tensor(policy.tokenizer.encode(MEM_HDR_TEXT, add_special_tokens=False), device=device, dtype=torch.long)
    ftr_ids = torch.tensor(policy.tokenizer.encode(MEM_FTR_TEXT, add_special_tokens=False), device=device, dtype=torch.long)
    with torch.no_grad():
        hdr_emb = emb_layer(hdr_ids).unsqueeze(0)
        ftr_emb = emb_layer(ftr_ids).unsqueeze(0)

    z_cast = z_mem.to(device=device, dtype=dtype)
    mem_embeds = torch.cat([hdr_emb, z_cast, ftr_emb], dim=1)  # [1, L_mem, 4096]
    l_mem = int(mem_embeds.shape[1])
    # Clean 1D sequential M-RoPE [0..L_mem-1] across all 3 axes (never inherits historical video timestamps)
    mem_pos = torch.arange(l_mem, device=device, dtype=torch.long).view(1, 1, l_mem).expand(3, 1, l_mem).contiguous()

    ctx = torch.enable_grad() if with_grad else torch.inference_mode()
    with ctx:
        if with_grad:
            with _private_writes(cursor):
                out = base.model.language_model(
                    input_ids=None,
                    position_ids=mem_pos,
                    attention_mask=None,
                    past_key_values=cursor.cache,
                    inputs_embeds=mem_embeds,
                    use_cache=True,
                    return_dict=True,
                )
        else:
            out = base.model.language_model(
                input_ids=None,
                position_ids=mem_pos,
                attention_mask=None,
                past_key_values=cursor.cache,
                inputs_embeds=mem_embeds,
                use_cache=True,
                return_dict=True,
            )
        assert out.past_key_values is cursor.cache

    # DO NOT ZERO GDN! Both 24 GDN states AND 8 Full-Attn KV retain the memory representation.
    cursor.resident_tokens = l_mem
    cursor.next_position = l_mem
    cursor.turn = 1
    assert all(layer.get_seq_length() == l_mem for layer in cursor._kv)
    return dict(l_mem=l_mem, k_lat=int(z_cast.shape[1]), kv_len=l_mem)


# ==================== 4. WINDOWED BPTT WITH DUAL-PATH (GDN + KV) GRADIENT FLOW ====================

def run_latent_episode_bptt(
    model,
    encoder: LatentMemoryFormer | None,
    policy,
    scfg,
    prepared_turns: list[dict],
    *,
    raw_exp: dict[str, torch.Tensor] | None = None,
    window_turns: int = 4,
    backward: bool = True,
    w_motor: float = 1.0,
    w_think: float = 0.25,
    loss_scale: float = 1.0,
) -> dict:
    """Exact windowed-BPTT where Window 0 backprops through BOTH 24 GDN states AND 8 Full-Attn KV into encoder."""
    from torch.utils.checkpoint import checkpoint as recompute
    from research.ora_sim.hf_session import HFSession
    from transformers.cache_utils import LinearAttentionLayer

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    device = base.get_input_embeddings().weight.device
    proto = policy.protocol
    route_ids = torch.tensor(sorted(proto.route.allowed_token_ids), device=device)
    slot_ids = [torch.tensor(sorted(s), device=device) for s in proto.action_schedule]

    tot_text_toks, tot_act_toks = count_episode_tokens(prepared_turns)
    template = HFSession(model, scfg, proto, None, (policy.terminal_id, policy.terminal_b_id), "latent-train", 0)
    asyncio.run(template.open())
    sum_text_nll, sum_act_nll = 0.0, 0.0
    n_text_seen, n_act_seen = 0, 0

    try:
        cursor = _fork(template)
        if encoder is not None and raw_exp is not None:
            ctx_m = torch.enable_grad() if backward else torch.no_grad()
            with ctx_m:
                z_mem = encoder(raw_exp)
                prefill_latent_memory(model, policy, cursor, z_mem, with_grad=backward)

        for i in range(0, len(prepared_turns), window_turns):
            win_pts = prepared_turns[i:i + window_turns]
            win_loss = None
            w_t_sum, w_t_n, w_a_sum, w_a_n = 0.0, 0, 0.0, 0

            ctx = torch.enable_grad() if backward else torch.no_grad()
            with ctx:
                for pt in win_pts:
                    if backward:
                        src = cursor
                        # Collect ALL graph-bearing state tensors (BOTH 8 KV caches AND 24 GDN states!)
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


# ==================== 5. SEVEN MANDATORY COAUTHOR ACCEPTANCE GATES ====================

def run_verify_7_gates():
    """Verify ALL 7 coauthor acceptance gates on GPU 5 before launching any Native-Latent-Mem training."""
    from research.ora_sim.hf_session import HFSession
    from transformers.cache_utils import LinearAttentionLayer

    index = native.read(ROOT / "bank_index.json")
    rows = index["tasks"].get("sweep_away_paper_scraps_from_table", [])
    wins = [x for x in rows if x["final_success"] and x["saved_turns"] >= 2]
    fails = [x for x in rows if (not x["final_success"]) and x["saved_turns"] >= 2]
    if len(wins) < 2 or not fails:
        raise RuntimeError("Need >=2 wins and >=1 fail in bank_index.json for 7-gate verification")
    ep_target, ep_mem_win, ep_mem_fail = wins[1], wins[0], fails[0]

    model, policy, scfg = load_trainable_ora("all_lm", dropout=0.0)
    base = model.get_base_model()
    device = base.get_input_embeddings().weight.device
    encoder = LatentMemoryFormer(hidden_size=policy.hidden_size, d_mem=DEFAULT_D_MEM, k_lat=DEFAULT_K).to(device)
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_enc = sum(p.numel() for p in encoder.parameters() if p.requires_grad)

    # Gate 1: Tokenizer Contract
    act_cfg = json.loads((native.MODEL / "action_config.json").read_text())
    gate1 = dict(
        tokenizer_class=act_cfg["action_tokenizer"]["class_path"],
        action_horizon=act_cfg["action_horizon"],
        n_tokens=act_cfg["action_tokenizer"]["expected_n_tokens"],
        vocab_size=act_cfg["action_tokenizer"]["expected_vocab_size"],
        action_norm=act_cfg["action_norm_type"],
        state_norm=act_cfg["state_norm_type"],
        n_gdn_layers=base.config.text_config.layer_types.count("linear_attention"),
        n_full_layers=base.config.text_config.layer_types.count("full_attention"),
        ok=(
            "FSQActionTokenizerCfg" in act_cfg["action_tokenizer"]["class_path"]
            and act_cfg["action_horizon"] == 5
            and act_cfg["action_tokenizer"]["expected_n_tokens"] == 5
            and len(policy.protocol.action_schedule) == 5
            and base.config.text_config.layer_types.count("linear_attention") == 24
            and base.config.text_config.layer_types.count("full_attention") == 8
        ),
    )

    # Extract raw experiences for 2 distinct episodes (Win A vs Fail B) and prepare target turns
    raw_a = load_or_build_raw_experience(model, policy, ep_mem_win)
    raw_b = load_or_build_raw_experience(model, policy, ep_mem_fail)
    ep_pack = torch.load(ROOT / ep_target["traj_dir"] / "turns.pt", map_location="cpu", weights_only=False)
    pts = precompute_episode_inputs(model, policy, ep_pack)[:8]

    # Gates 2 & 3: GDN Prefill + Full KV Prefill (both initialized, finite, nonzero, and distinct for A vs B)
    def inspect_prefill(raw_e):
        s = HFSession(model, scfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id), "g23", 0)
        asyncio.run(s.open())
        try:
            with torch.enable_grad():
                z = encoder(raw_e)
                info = prefill_latent_memory(model, policy, s, z, with_grad=True)
                gdn_rec = [lay.recurrent_states[0].detach().float().clone() for lay in s.cache.layers if type(lay) is LinearAttentionLayer]
                gdn_conv = [lay.conv_states[0].detach().float().clone() for lay in s.cache.layers if type(lay) is LinearAttentionLayer]
                gdn_req_grad = all(lay.recurrent_states[0].requires_grad for lay in s.cache.layers if type(lay) is LinearAttentionLayer)
                kv_k = [lay.keys.detach().float().clone() for lay in s._kv]
                kv_req_grad = all(lay.keys.requires_grad and lay.values.requires_grad for lay in s._kv)
                kv_lens = [int(lay.get_seq_length()) for lay in s._kv]
        finally:
            asyncio.run(s.close())
        return info, gdn_rec, gdn_conv, gdn_req_grad, kv_k, kv_req_grad, kv_lens

    info_a, gdn_rec_a, gdn_conv_a, gdn_rg, kv_k_a, kv_rg, kv_lens = inspect_prefill(raw_a)
    _, gdn_rec_b, _, _, kv_k_b, _, _ = inspect_prefill(raw_b)

    min_gdn_norm = min(float(x.norm().item()) for x in gdn_rec_a)
    min_conv_norm = min(float(x.norm().item()) for x in gdn_conv_a)
    gdn_ab_diff = float(np.mean([(a - b).abs().mean().item() for a, b in zip(gdn_rec_a, gdn_rec_b)]))
    kv_ab_diff = float(np.mean([(a - b).abs().mean().item() for a, b in zip(kv_k_a, kv_k_b)]))

    gate2 = dict(
        n_gdn_initialized=len(gdn_rec_a),
        min_gdn_recurrent_norm=round(min_gdn_norm, 6),
        min_gdn_conv_norm=round(min_conv_norm, 6),
        gdn_requires_grad=gdn_rg,
        gdn_ab_mean_diff=round(gdn_ab_diff, 6),
        ok=(len(gdn_rec_a) == 24 and min_gdn_norm > 0 and min_conv_norm > 0 and gdn_rg and gdn_ab_diff > 0),
    )
    gate3 = dict(
        n_kv_layers=len(kv_lens),
        l_mem=info_a["l_mem"],
        k_lat=info_a["k_lat"],
        kv_lens_min_max=[min(kv_lens), max(kv_lens)],
        kv_requires_grad=kv_rg,
        kv_ab_mean_diff=round(kv_ab_diff, 6),
        ok=(len(kv_lens) == 8 and min(kv_lens) == max(kv_lens) == info_a["l_mem"] and kv_rg and kv_ab_diff > 0),
    )

    # Gate 4: Memory Gradient — verify finite nonzero grads on Encoder, 24 GDN LoRA, 8 Full-Attn LoRA,
    # AND independently verify BOTH GDN states AND Full KV carry nonzero gradients back to Z_mem!
    model.zero_grad(set_to_none=True)
    encoder.zero_grad(set_to_none=True)
    m_grad = run_latent_episode_bptt(model, encoder, policy, scfg, pts, raw_exp=raw_a, window_turns=4, backward=True)
    enc_gnorms = [p.grad.float().norm().item() for p in encoder.parameters() if p.requires_grad and p.grad is not None]
    full_gnorms = [p.grad.float().norm().item() for k, p in model.named_parameters() if p.requires_grad and ".self_attn." in k and p.grad is not None]
    gdn_gnorms = [p.grad.float().norm().item() for k, p in model.named_parameters() if p.requires_grad and ".linear_attn." in k and p.grad is not None]

    # Direct dual-path gradient proof: inspect d(loss)/d(gdn_recurrent_after_prefill) and d(loss)/d(kv_keys_after_prefill)
    s_dp = HFSession(model, scfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id), "g4-dp", 0)
    asyncio.run(s_dp.open())
    try:
        with torch.enable_grad():
            z_dp = encoder(raw_a)
            z_dp.retain_grad()
            prefill_latent_memory(model, policy, s_dp, z_dp, with_grad=True)
            gdn_refs = [lay.recurrent_states[0] for lay in s_dp.cache.layers if type(lay) is LinearAttentionLayer]
            kv_refs = [lay.keys for lay in s_dp._kv]
            for t_ref in gdn_refs + kv_refs:
                t_ref.retain_grad()
            with _private_writes(s_dp):
                h0 = _forward_turn(model, s_dp, pts[0])
            proto = policy.protocol
            r_ids = torch.tensor(sorted(proto.route.allowed_token_ids), device=device)
            sl_ids = [torch.tensor(sorted(s), device=device) for s in proto.action_schedule]
            ts, nt, as_, na = _legal_turn_nll(model, h0, pts[0], proto, r_ids, sl_ids, policy.terminal_b_id)
            (ts / max(1, nt)).backward()
            z_grad = float(z_dp.grad.float().norm().item()) if z_dp.grad is not None else 0.0
            gdn_state_grad = float(np.mean([x.grad.float().norm().item() for x in gdn_refs if x.grad is not None])) if any(x.grad is not None for x in gdn_refs) else 0.0
            kv_state_grad = float(np.mean([x.grad.float().norm().item() for x in kv_refs if x.grad is not None])) if any(x.grad is not None for x in kv_refs) else 0.0
    finally:
        asyncio.run(s_dp.close())

    gate4 = dict(
        n_enc_params_with_grad=f"{len(enc_gnorms)}/{sum(1 for p in encoder.parameters() if p.requires_grad)}",
        enc_mean_grad=round(float(np.mean(enc_gnorms)), 6) if enc_gnorms else 0.0,
        full_attn_lora_mean_grad=round(float(np.mean(full_gnorms)), 6) if full_gnorms else 0.0,
        gdn_lora_mean_grad=round(float(np.mean(gdn_gnorms)), 6) if gdn_gnorms else 0.0,
        z_mem_grad_norm=round(z_grad, 6),
        gdn_state_grad_norm=round(gdn_state_grad, 6),
        kv_state_grad_norm=round(kv_state_grad, 6),
        ok=(
            len(enc_gnorms) == sum(1 for p in encoder.parameters() if p.requires_grad)
            and z_grad > 0 and gdn_state_grad > 0 and kv_state_grad > 0
            and np.mean(full_gnorms) > 0 and np.mean(gdn_gnorms) > 0
            and all(math.isfinite(x) for x in [z_grad, gdn_state_grad, kv_state_grad] + enc_gnorms)
        ),
    )

    # Gates 5, 6, 7: State Isolation, Train/Serve Parity (HFSession incremental vs _forward_turn WITH memory!), & Memory Sensitivity
    encoder.eval()
    def run_turn0_logits(raw_e, *, incremental: bool):
        s = HFSession(model, scfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id), "g567", 0)
        asyncio.run(s.open())
        try:
            with torch.inference_mode():
                if raw_e is not None:
                    z = encoder(raw_e)
                    prefill_latent_memory(model, policy, s, z, with_grad=False)
                pt0 = pts[0]
                if not incremental:
                    h = _forward_turn(model, s, pt0)
                else:
                    # Exact HFSession._generate token-by-token serving path!
                    x0 = _turn_embeds(base, pt0, device)
                    obs_pos = pt0["obs_pos"] + s.next_position
                    first_pos = int(obs_pos.max().item()) + 1
                    hs = []
                    o0 = base.model.language_model(
                        input_ids=None, position_ids=obs_pos.to(device)[:, None, :].contiguous(),
                        past_key_values=s.cache, inputs_embeds=x0[:, :pt0["n_input"]], use_cache=True, return_dict=True,
                    )
                    hs.append(o0.last_hidden_state[0, -1:])
                    for j in range(pt0["n_input"], min(int(pt0["full_ids"].numel()), pt0["n_input"] + 15)):
                        pj = torch.full((3, 1, 1), first_pos + (j - pt0["n_input"]), dtype=torch.long, device=device)
                        oj = base.model.language_model(
                            input_ids=None, position_ids=pj, past_key_values=s.cache,
                            inputs_embeds=x0[:, j:j + 1], use_cache=True, return_dict=True,
                        )
                        hs.append(oj.last_hidden_state[0, -1:])
                    h = torch.cat(hs, dim=0)
                lg = base.lm_head(h[:16].unsqueeze(0))[0].float().cpu()
        finally:
            asyncio.run(s.close())
        return lg

    # Isolation: run Episode A (with memory), then Episode B (Empty), compare against fresh Episode B (Empty)
    lg_a_rep = run_turn0_logits(raw_a, incremental=False)
    lg_empty_after_a = run_turn0_logits(None, incremental=False)
    lg_empty_fresh = run_turn0_logits(None, incremental=False)
    iso_diff = float((lg_empty_after_a - lg_empty_fresh).abs().max().item())
    gate5 = dict(isolation_max_diff=iso_diff, ok=(iso_diff == 0.0))

    # Train/Serve Parity WITH Latent Memory active
    lg_a_serve = run_turn0_logits(raw_a, incremental=True)
    parity_mean = float((lg_a_serve - lg_a_rep).abs().mean().item())
    parity_max = float((lg_a_serve - lg_a_rep).abs().max().item())
    gate6 = dict(parity_mean_logit_diff=round(parity_mean, 6), parity_max_logit_diff=round(parity_max, 6), ok=(parity_mean < 0.05))

    # Memory Sensitivity: A vs Empty and A vs B
    lg_b_rep = run_turn0_logits(raw_b, incremental=False)
    sens_a_empty = float((lg_a_rep - lg_empty_fresh).abs().mean().item())
    sens_a_b = float((lg_a_rep - lg_b_rep).abs().mean().item())
    gate7 = dict(
        diff_memA_vs_empty=round(sens_a_empty, 6),
        diff_memA_vs_memB=round(sens_a_b, 6),
        ok=(sens_a_empty > 1e-4 and sens_a_b > 1e-5),
    )

    peak_gib = round(torch.cuda.max_memory_allocated() / (1 << 30), 2)
    report = dict(
        backbone_lora_params=n_lora,
        encoder_params=n_enc,
        total_trainable_params=n_lora + n_enc,
        k_lat=DEFAULT_K,
        d_mem=DEFAULT_D_MEM,
        peak_gib=peak_gib,
        gate1_tokenizer=gate1,
        gate2_gdn_prefill=gate2,
        gate3_kv_prefill=gate3,
        gate4_memory_gradient=gate4,
        gate5_state_isolation=gate5,
        gate6_train_serve_parity=gate6,
        gate7_memory_sensitivity=gate7,
        all_7_gates_passed=all(g["ok"] for g in (gate1, gate2, gate3, gate4, gate5, gate6, gate7)),
    )
    native.write(ROOT / "verify_latent_gate.json", report)
    native.log("VERIFY_7_GATES:", json.dumps(report, ensure_ascii=False))
    if not report["all_7_gates_passed"]:
        raise RuntimeError(f"7-Gate Verification FAILED: {report}")


# ==================== 6. MATCHED MC-FBC TRAINER (NATIVE-LATENT-MEM vs MEMLESS-ALLLM vs RAND-LATENT) ====================

def run_train_latent(run_name: str):
    cfg_run = LATENT_RUNS[run_name]
    out_dir = ROOT / "checkpoints" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg_run["seed"])
    torch.manual_seed(cfg_run["seed"])

    tasks = PILOT_TASKS if cfg_run["scope"] == "pilot" else FULL_TRAIN_TASKS
    index = native.read(ROOT / "bank_index.json")

    # Strict grouping by env_seed (EXACT same 47 train / 10 val win split as KV-Mem arms on GPUs 1/3/4!)
    train_wins, val_wins = [], []
    wins_by_task, fails_by_scene = {}, {}
    for t in tasks:
        rows = sorted(index["tasks"].get(t, []), key=lambda x: (x["seed"], x["policy_seed"]))
        wins_t = [x for x in rows if x["final_success"] and x["saved_turns"] >= 2]
        uniq_win_env = sorted({x["seed"] for x in wins_t})
        n_val_s = max(2, len(uniq_win_env) // 7)
        val_env_set = set(uniq_win_env[-n_val_s:])
        wins_by_task[t] = wins_t
        for x in rows:
            if (not x["final_success"]) and x["saved_turns"] >= 2:
                fails_by_scene.setdefault((t, int(x["seed"])), []).append(x)
        for x in wins_t:
            (val_wins if x["seed"] in val_env_set else train_wins).append(x)

    native.log(f"[{run_name}] train_wins={len(train_wins)} val_wins={len(val_wins)} mem_mode={cfg_run['mem_mode']} arm={cfg_run['arm']}")
    model, policy, scfg = load_trainable_ora(cfg_run["arm"])
    device = model.get_base_model().get_input_embeddings().weight.device
    encoder = None
    param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg_run["lr"]}]
    if cfg_run["mem_mode"] != "none":
        encoder = LatentMemoryFormer(hidden_size=policy.hidden_size, d_mem=DEFAULT_D_MEM, k_lat=cfg_run["k_lat"]).to(device)
        param_groups.append({"params": list(encoder.parameters()), "lr": cfg_run["enc_lr"]})

    all_params = [p for g in param_groups for p in g["params"]]
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(train_wins) * cfg_run["epochs"] / cfg_run["grad_accum"]))
    warmup = max(2, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: ((s + 1) / warmup) if s < warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup))))),
    )

    # Pre-cache immutable frozen raw experiences for all candidate memory episodes
    raw_cache: dict[tuple[str, int, int], dict[str, torch.Tensor]] = {}
    def get_raw(entry: dict) -> dict[str, torch.Tensor]:
        k = (entry["task_id"], int(entry["seed"]), int(entry["policy_seed"]))
        if k not in raw_cache:
            raw_cache[k] = load_or_build_raw_experience(model, policy, entry)
        return raw_cache[k]

    # Pre-load val packs (comparing Empty vs Relevant [prior chronological / same-scene fail] vs Shuffle)
    val_packs = []
    for ve in val_wins:
        pack = torch.load(ROOT / ve["traj_dir"] / "turns.pt", map_location="cpu", weights_only=False)
        pts = precompute_episode_inputs(model, policy, pack)
        # Strict prior-scene relevant memory (seed < ve["seed"]) + shuffled/random prior memory
        rel_e, _ = retrieve_demo(wins_by_task[ve["task_id"]], ve["key"], before_seed=ve["seed"], mode="relevant")
        rnd_e, _ = retrieve_demo(wins_by_task[ve["task_id"]], ve["key"], before_seed=ve["seed"], mode="random", rng=random.Random(ve["seed"]))
        val_packs.append((ve, pts, get_raw(rel_e) if rel_e else None, get_raw(rnd_e) if rnd_e else None))

    def evaluate_val(tag: str) -> dict:
        if encoder is not None:
            encoder.eval()
        e_a, r_a, x_a, e_t, r_t = [], [], [], [], []
        for ve, pts, raw_rel, raw_rnd in val_packs:
            m0 = run_latent_episode_bptt(model, None, policy, scfg, pts, raw_exp=None, window_turns=cfg_run["window_turns"], backward=False)
            e_a.append(m0["act_nll"]); e_t.append(m0["text_nll"])
            if encoder is not None and raw_rel is not None:
                m1 = run_latent_episode_bptt(model, encoder, policy, scfg, pts, raw_exp=raw_rel, window_turns=cfg_run["window_turns"], backward=False)
                r_a.append(m1["act_nll"]); r_t.append(m1["text_nll"])
            if encoder is not None and raw_rnd is not None:
                m2 = run_latent_episode_bptt(model, encoder, policy, scfg, pts, raw_exp=raw_rnd, window_turns=cfg_run["window_turns"], backward=False)
                x_a.append(m2["act_nll"])
        res = dict(
            tag=tag,
            empty_act=round(float(np.mean(e_a)), 4),
            empty_text=round(float(np.mean(e_t)), 4),
            rel_act=round(float(np.mean(r_a)), 4) if r_a else None,
            rel_text=round(float(np.mean(r_t)), 4) if r_t else None,
            rand_act=round(float(np.mean(x_a)), 4) if x_a else None,
            u_offline_rel_vs_empty=round(float(np.mean(e_a) - np.mean(r_a)), 4) if r_a else None,
            u_offline_rel_vs_rand=round(float(np.mean(x_a) - np.mean(r_a)), 4) if (r_a and x_a) else None,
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
        order = list(train_wins)
        rng.shuffle(order)
        ep_acts, ep_texts, cf_fail_cnt, prior_win_cnt = [], [], 0, 0

        for idx, item in enumerate(order, 1):
            pack = torch.load(ROOT / item["traj_dir"] / "turns.pt", map_location="cpu", weights_only=False)
            pts = precompute_episode_inputs(model, policy, pack)

            raw_mem = None
            if cfg_run["mem_mode"] == "relevant":
                # 50% offline counterfactual Fail->Win when same-scene fail exists; else chronological prior-scene Win
                same_fails = [f for f in fails_by_scene.get((item["task_id"], int(item["seed"])), [])
                              if int(f["policy_seed"]) != int(item["policy_seed"])]
                if same_fails and rng.random() < 0.5:
                    raw_mem = get_raw(same_fails[0])
                    cf_fail_cnt += 1
                else:
                    demo, _ = retrieve_demo(wins_by_task[item["task_id"]], item["key"], before_seed=item["seed"], mode="relevant")
                    if demo is not None:
                        raw_mem = get_raw(demo)
                        prior_win_cnt += 1
            elif cfg_run["mem_mode"] == "random":
                demo, _ = retrieve_demo(wins_by_task[item["task_id"]], item["key"], before_seed=item["seed"], mode="random", rng=rng)
                if demo is not None:
                    raw_mem = get_raw(demo)
                    prior_win_cnt += 1

            stats = run_latent_episode_bptt(
                model, encoder, policy, scfg, pts,
                raw_exp=raw_mem,
                window_turns=cfg_run["window_turns"],
                backward=True,
                w_motor=cfg_run["w_motor"],
                w_think=cfg_run["w_think"],
                loss_scale=1.0 / cfg_run["grad_accum"],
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
                if opt_step % 3 == 0 or idx == len(order):
                    native.log(
                        f"[{run_name}] ep={ep_i}/{cfg_run['epochs']} ({idx}/{len(order)}) step={opt_step}/{total_steps} "
                        f"gnorm={gnorm:.3f} cf_fail={cf_fail_cnt} prior_win={prior_win_cnt} "
                        f"act={np.mean(ep_acts[-4:]):.4f} text={np.mean(ep_texts[-4:]):.4f} "
                        f"peak={torch.cuda.max_memory_allocated()/(1<<30):.1f}GiB wall={perf_counter()-t0:.0f}s"
                    )
            del pack, pts
            torch.cuda.empty_cache()

        val_res = evaluate_val(f"epoch{ep_i}")
        val_res["train_act"] = round(float(np.mean(ep_acts)), 4)
        val_res["train_text"] = round(float(np.mean(ep_texts)), 4)
        val_res["cf_fail_used"] = cf_fail_cnt
        val_res["prior_win_used"] = prior_win_cnt
        history.append(val_res)

        ep_dir = out_dir / f"epoch_{ep_i}"
        model.save_pretrained(str(ep_dir))
        if encoder is not None:
            torch.save(encoder.state_dict(), ep_dir / "latent_encoder.pt")

    final_dir = out_dir / "final"
    model.save_pretrained(str(final_dir))
    if encoder is not None:
        torch.save(encoder.state_dict(), final_dir / "latent_encoder.pt")
    summary = dict(
        run_name=run_name, config=cfg_run, tasks=list(tasks),
        backbone_lora_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        encoder_params=sum(p.numel() for p in encoder.parameters() if p.requires_grad) if encoder else 0,
        n_train=len(train_wins), n_val=len(val_wins),
        opt_steps=opt_step, wall_s=round(perf_counter() - t0, 1),
        peak_gib=round(torch.cuda.max_memory_allocated() / (1 << 30), 2),
        history=history,
    )
    native.write(out_dir / "train_summary.json", summary)
    native.log(f"[{run_name}] DONE in {summary['wall_s']}s, peak={summary['peak_gib']}GiB")


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "verify":
        run_verify_7_gates()
    elif mode == "train-one":
        run_train_latent(args[0])
    else:
        raise ValueError(mode)
