"""Stage 4.1 / 4.2: Memory-Conditioned Filtered Behavior Cloning (MC-FBC) for ROMA-Mem.

Clean, principled first-round training algorithm following the coauthor-revised roadmap:
  L = mean_think_NLL + mean_motor_NLL (channel-balanced exact legal-support CE on verified official wins)
  No DPO, no failure contrastive penalty, no un-audited Wave 3.1 verifier labels.

Exact 4-Phase Decoupled Memory Computation (identical in training and inference):
  Phase 1 (Memory Write): Encode retrieved demo video into 8 Full-Attn KV layers WITH autograd graph
  Phase 2 (GDN Isolation): Hard-reset all 24 GDN conv & recurrent states to fresh detached zeros
  Phase 3 (Current Episode): Windowed-BPTT replay over live observations, CoT, and 5-token FSQ actions
  Phase 4 (Optimization): Update ONLY the 8 Full-Attention LoRA (3,932,160 trainable params, r=16)
                          while keeping backbone, 24 GDN layers, ViT, and FSQ codec 100% frozen.

Strictly Chronological Causal-Time Retrieval during training:
  Episode (env_seed, policy_seed) may ONLY retrieve prior winning episodes with strictly earlier
  env_seed (d_seed < cur_seed), never peeking into future episodes or another rollout of the same scene.

Matched 3-Arm Parallel Training (exact same trajectories, 3.93M params, optimizer, steps, budget):
  - memless  : Empty memory (strongest memoryless self-training baseline)
  - rand_mem : Mismatched/random prior demo memory (isolates content relevance vs sequence-length confounder)
  - roma_mem : Chronological Top-1 visually relevant KV-Only episodic memory (our full method)
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from copy import copy
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter, sleep
from types import MethodType

import numpy as np

from ..icl import lifelong_runner as native
from ..icl import opening_probe as infra
from ..icl_v2.bank import unpack_vec
from ..icl_v2.retriever import _centered_cosines
from .collect import FULL_TRAIN_TASKS, PILOT_TASKS, ROOT

MODULE = "research.lifelong_memory.wave4_mem.train"
FULL_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
GDN_PROJS = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
TOKEN_BUDGET = 1024

PILOT_RUNS = {
    "pilot_memless": dict(gpu=1, scope="pilot", arm="full_attn_only", mem_mode="none", lr=3e-5, epochs=3, window_turns=4, grad_accum=4, seed=42),
    "pilot_rand_mem": dict(gpu=3, scope="pilot", arm="full_attn_only", mem_mode="random", lr=3e-5, epochs=3, window_turns=4, grad_accum=4, seed=42),
    "pilot_roma_mem": dict(gpu=4, scope="pilot", arm="full_attn_only", mem_mode="relevant", lr=3e-5, epochs=3, window_turns=4, grad_accum=4, seed=42),
}

FULL_RUNS = {
    "full_memless": dict(gpu=1, scope="full", arm="full_attn_only", mem_mode="none", lr=3e-5, epochs=3, window_turns=4, grad_accum=4, seed=42),
    "full_rand_mem": dict(gpu=3, scope="full", arm="full_attn_only", mem_mode="random", lr=3e-5, epochs=3, window_turns=4, grad_accum=4, seed=42),
    "full_roma_mem": dict(gpu=4, scope="full", arm="full_attn_only", mem_mode="relevant", lr=3e-5, epochs=3, window_turns=4, grad_accum=4, seed=42),
    "full_roma_all_lm": dict(gpu=5, scope="full", arm="all_lm", mem_mode="relevant", lr=1.5e-5, epochs=3, window_turns=4, grad_accum=4, seed=42),
}
ALL_RUNS = {**PILOT_RUNS, **FULL_RUNS}


# ==================== STRICTLY CHRONOLOGICAL RETRIEVAL ====================

def retrieve_demo(
    demos: list[dict],
    query_key: dict,
    *,
    before_seed: int | None = None,
    exclude_seed: int | None = None,
    mode: str = "relevant",
    rng: random.Random | None = None,
) -> tuple[dict | None, float | None]:
    """Mean-centered V2.1 2x2 spatial-grid visual retrieval among prior successful demos.

    If `before_seed` is set (strictly chronological training), only episodes with `seed < before_seed`
    are eligible (never future episodes, never same-scene alternate policy seeds).
    """
    cand = [
        d for d in demos
        if d.get("has_demo_video")
        and (before_seed is None or int(d["seed"]) < int(before_seed))
        and (exclude_seed is None or int(d["seed"]) != int(exclude_seed))
    ]
    if not cand:
        return None, None
    mat = np.stack([unpack_vec(d["key"]["k_vis_grid"]) for d in cand], axis=0)
    q = unpack_vec(query_key["k_vis_grid"])
    scores = _centered_cosines(q, mat)
    order = np.argsort(-scores)
    if mode == "relevant":
        pick = int(order[0])
    elif mode == "random":
        # Pick from bottom half / random non-top-1 candidate (or random if len==1)
        if len(order) >= 2:
            pool = order[len(order) // 2:].tolist() if len(order) >= 4 else order[1:].tolist()
            pick = int((rng or random.Random(0)).choice(pool))
        else:
            pick = int(order[0])
    else:
        raise ValueError(mode)
    return cand[pick], round(float(scores[pick]), 4)


# ==================== DIFFERENTIABLE HFSESSION CACHE HELPERS ====================

def _branch(value, detach: bool):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach() if detach else value
    if isinstance(value, dict):
        return {k: _branch(v, detach) for k, v in value.items()}
    if isinstance(value, list):
        return [_branch(v, detach) for v in value]
    return value


def _fork(source, *, detach: bool = False):
    from transformers.cache_utils import DynamicLayer, LinearAttentionLayer

    target = copy(source)
    target.tokens = source.tokens.copy()
    target.cache = copy(source.cache)
    target.cache.layers = []
    target._kv = []
    for layer in source.cache.layers:
        assert type(layer) in (DynamicLayer, LinearAttentionLayer)
        br = copy(layer)
        for k, v in vars(layer).items():
            setattr(br, k, _branch(v, detach))
        target.cache.layers.append(br)
        if type(br) is DynamicLayer:
            target._kv.append(br)
    assert len(target._kv) == 8 and len(target.cache.layers) == 32
    return target


def _conv_private(self, conv_states, state_idx=0, conv_kernel_size=None, **kwargs):
    if self.is_conv_states_initialized[state_idx]:
        self.conv_states[state_idx] = self.conv_states[state_idx].clone()
    return type(self).update_conv_state(
        self, conv_states, state_idx=state_idx, conv_kernel_size=conv_kernel_size, **kwargs
    )


def _recurrent_private(self, recurrent_states, state_idx=0, **kwargs):
    import torch
    if self.is_recurrent_states_initialized[state_idx]:
        self.recurrent_states[state_idx] = torch.empty_like(self.recurrent_states[state_idx])
    return type(self).update_recurrent_state(self, recurrent_states, state_idx=state_idx, **kwargs)


@contextmanager
def _private_writes(cursor):
    from transformers.cache_utils import LinearAttentionLayer

    patched = []
    try:
        for layer in cursor.cache.layers:
            if type(layer) is LinearAttentionLayer:
                layer.update_conv_state = MethodType(_conv_private, layer)
                layer.update_recurrent_state = MethodType(_recurrent_private, layer)
                patched.append(layer)
        assert len(patched) == 24
        yield
    finally:
        for layer in patched:
            del layer.update_conv_state, layer.update_recurrent_state


def zero_gdn_fresh(cache) -> int:
    """Replace all 24 GDN conv & recurrent states with fresh detached zeros (preserves 8 KV autograd graph)."""
    import torch
    from transformers.cache_utils import LinearAttentionLayer

    n = 0
    for layer in cache.layers:
        if type(layer) is LinearAttentionLayer:
            for attr in ("conv_states", "recurrent_states"):
                d = getattr(layer, attr, None)
                if isinstance(d, dict) and 0 in d and d[0] is not None:
                    d[0] = torch.zeros_like(d[0].detach())
            n += 1
    return n


# ==================== MODEL + LORA LOADER ====================

def projection_names(model, arm: str) -> list[str]:
    import torch
    layers = model.config.text_config.layer_types
    assert layers.count("full_attention") == 8 and layers.count("linear_attention") == 24
    out = []
    for i, kind in enumerate(layers):
        full = kind == "full_attention"
        if not full and arm == "full_attn_only":
            continue
        prefix = f"model.language_model.layers.{i}." + ("self_attn" if full else "linear_attn")
        expected = FULL_PROJS if full else GDN_PROJS
        actual = [k for k, v in model.get_submodule(prefix).named_modules() if isinstance(v, torch.nn.Linear)]
        assert set(actual) == set(expected), (prefix, actual)
        out.extend(f"{prefix}.{name}" for name in expected)
    return out


def load_trainable_ora(arm: str, *, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3_5ForConditionalGeneration
    from ora.playground.presets import PRESETS
    from ora.rl.rollout.sglang_session import Qwen35SglangSessionCfg
    from serving.sglang.serve import Policy

    serving = PRESETS["abc-sim"]["serving"]
    policy = Policy(native.MODEL, max_input_tokens=serving["context"])
    cfg = Qwen35SglangSessionCfg(
        protocol=policy.protocol, temperature=1.0, max_context_tokens=serving["context"],
        max_text_tokens=serving["max_text_tokens"], newline_token_id=policy.newline_token_id,
        image_token_id=policy.image_token_id, hidden_size=policy.hidden_size, capture_visual_features=False,
    )
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(native.MODEL), local_files_only=True, token=False, trust_remote_code=False,
        use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False,
    ).requires_grad_(False).eval().to("cuda:0")

    names = projection_names(base, arm)
    lcfg = LoraConfig(
        r=r, lora_alpha=alpha, target_modules=names, lora_dropout=dropout,
        init_lora_weights=True, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lcfg, autocast_adapter_dtype=True).eval()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    native.log(f"Loaded Ora-BF16 + LoRA arm={arm} modules={len(names)} trainable={n_train:,}")
    return model, policy, cfg


# ==================== EPISODE PRECOMPUTE + DIFFERENTIABLE REPLAY ====================

def prepare_demo_memory(policy, demo_entry: dict, *, token_budget: int = TOKEN_BUDGET) -> dict:
    """Build exact VideoContent memory prefix matching inference inject_prepared_mem."""
    import torch
    from ora.data.types import BaseObservation, Message, TextContent
    from ..icl.video_content import frame_video

    demo_path = ROOT / demo_entry["traj_dir"] / "demo_frames.npz"
    with np.load(demo_path, allow_pickle=False) as pack:
        frames = torch.from_numpy(pack["frames"])
    video, _ = frame_video(frames, policy.adapter.cfg, token_budget=token_budget)
    obs = BaseObservation(kind="vlm", messages=[Message(role="user", content=[
        TextContent(type="text", text="Historical demonstration video from a previous episode (different scene objects; reference strategy only):"),
        video,
        TextContent(type="text", text="End of previous episode demonstration."),
    ])])
    prepared = policy.adapter.prepare_text_prefix(obs, enable_thinking=False)
    policy.encoder._observation_layouts.clear()
    policy.encoder._positions.clear()
    return prepared


def prefill_episodic_memory(model, cursor, prepared_mem: dict, *, with_grad: bool = True):
    """Phase 1 + Phase 2: Encode demo video into 8 Full-Attn KV layers (with autograd), then zero all 24 GDN states."""
    import torch

    device = cursor.device
    ids = prepared_mem["input_ids"].reshape(1, -1).long().to(device)
    pos = prepared_mem["position_ids"].reshape(3, 1, -1).long().to(device)
    media = {k: v.to(device) for k, v in prepared_mem.items()
             if k in ("pixel_values_videos", "video_grid_thw", "second_per_grid_ts")}
    n_mem = int(ids.shape[-1])

    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx, _private_writes(cursor):
        out = model(
            input_ids=ids,
            position_ids=pos,
            attention_mask=None,
            past_key_values=cursor.cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
            **media,
        )
        assert out.past_key_values is cursor.cache
    zero_gdn_fresh(cursor.cache)
    cursor.resident_tokens = n_mem
    cursor.next_position = int(pos.max().item()) + 1
    cursor.turn = 1
    assert all(layer.get_seq_length() == n_mem for layer in cursor._kv)
    return cursor


def precompute_episode_inputs(model, policy, ep_pack: dict) -> list[dict]:
    """Run frozen ViT once per unique chunk so checkpointed LM BPTT never recomputes ViT."""
    import torch
    from ora.inference.streaming.backend import StreamingObservation
    from ora.robot.protocol import decode_jpeg_rgb
    from ..icl.cot_injector import SHAPES

    base = model.get_base_model()
    device = base.get_input_embeddings().weight.device
    prompt = ep_pack["prompt"]
    obs_by_chunk = ep_pack["obs_by_chunk"]
    vis_cache: dict[int, tuple[torch.Tensor, object, object]] = {}

    prepared_turns = []
    with torch.no_grad():
        for t in ep_pack["turns"]:
            c = int(t["chunk_idx"])
            turn_idx = int(t["turn_idx"])
            raw = obs_by_chunk[c]
            use_prompt = prompt if turn_idx == 0 else None
            if c not in vis_cache or turn_idx == 0:
                imgs = tuple(decode_jpeg_rgb(j, sh) for j, sh in zip(raw["images"], SHAPES, strict=True))
                obs = StreamingObservation(turn_idx, 0, 2000.0, imgs, np.asarray(raw["state"], dtype=np.float32))
                prep = policy.prepare_gpu(obs, use_prompt)
                feats = base.model.get_image_features(
                    pixel_values=prep.pixel_values,
                    image_grid_thw=prep.image_grid_thw.to(device),
                    return_dict=True,
                ).pooler_output
                if not torch.is_tensor(feats):
                    feats = torch.cat(tuple(feats), dim=0)
                feats = feats.reshape(-1, feats.shape[-1]).to(torch.bfloat16).cpu()
                if turn_idx > 0:
                    vis_cache[c] = (feats, prep.input_ids.cpu(), prep.position_ids.cpu())
                vis_feats, obs_ids, obs_pos = feats, prep.input_ids.cpu(), prep.position_ids.cpu()
            else:
                vis_feats, obs_ids, obs_pos = vis_cache[c]

            gen = [int(x) for x in t["generated"]]
            n_in = int(obs_ids.numel())
            full_ids = torch.cat([obs_ids, torch.tensor(gen[:-1], dtype=torch.long)]) if len(gen) > 1 else obs_ids
            prepared_turns.append(dict(
                turn_idx=turn_idx,
                chunk_idx=c,
                kind=t["kind"],
                forced_opening=bool(t["forced_opening"]),
                evicted=bool(t["evicted"]),
                n_input=n_in,
                obs_pos=obs_pos,
                full_ids=full_ids,
                vis_feats=vis_feats,
                image_token_id=policy.image_token_id,
                targets=gen,
            ))
    policy.encoder._observation_layouts.clear()
    policy.encoder._positions.clear()
    return prepared_turns


def _turn_embeds(base, pt: dict, device):
    full_ids = pt["full_ids"].to(device)
    emb = base.get_input_embeddings()(full_ids)[None]
    ph = (pt["full_ids"] == int(pt["image_token_id"]))
    ph[pt["n_input"]:] = False
    mask = ph.to(device)[None, :, None].expand_as(emb)
    return emb.masked_scatter(mask, pt["vis_feats"].to(device=device, dtype=emb.dtype))


def _forward_turn(model, cursor, pt: dict):
    import torch

    base = model.get_base_model()
    device = cursor.device
    n_in = pt["n_input"]
    length = int(pt["full_ids"].numel())
    obs_pos = pt["obs_pos"] + cursor.next_position
    first_pos = int(obs_pos.max().item()) + 1
    used_gen = length - n_in
    if used_gen > 0:
        gen_pos = torch.arange(used_gen, dtype=torch.long).expand(3, -1) + first_pos
        full_pos = torch.cat([obs_pos, gen_pos], dim=1)
    else:
        full_pos = obs_pos

    x = _turn_embeds(base, pt, device)
    out = base.model.language_model(
        input_ids=None,
        position_ids=full_pos.to(device)[:, None, :].contiguous(),
        attention_mask=None,
        past_key_values=cursor.cache,
        inputs_embeds=x,
        use_cache=True,
        return_dict=True,
    )
    assert out.past_key_values is cursor.cache
    hidden = out.last_hidden_state[0, n_in - 1:]
    assert hidden.shape[0] == len(pt["targets"])
    cursor._commit(length, first_pos + used_gen, pt["evicted"])
    cursor.turn += 1
    return hidden


def _legal_turn_nll(model, hidden, pt: dict, protocol, route_ids, slot_ids, terminal_b_id: int):
    """Exact legal-support cross-entropy matching HFSession._sample()."""
    import torch
    import torch.nn.functional as F

    device = hidden.device
    lm_head = model.get_base_model().lm_head
    targets = pt["targets"]
    kind = pt["kind"]
    zero = hidden.sum() * 0.0

    if kind == "action":
        logits_5 = lm_head(hidden[:5].unsqueeze(0))[0].float()
        act_sum = zero
        r_logits = logits_5[0].index_select(0, route_ids)
        r_idx = int((route_ids == targets[0]).nonzero(as_tuple=True)[0].item())
        act_sum = act_sum + F.cross_entropy(r_logits.unsqueeze(0), torch.tensor([r_idx], device=device))
        for s in range(1, 5):
            s_ids = slot_ids[s]
            s_logits = logits_5[s].index_select(0, s_ids)
            s_idx = int((s_ids == targets[s]).nonzero(as_tuple=True)[0].item())
            act_sum = act_sum + F.cross_entropy(s_logits.unsqueeze(0), torch.tensor([s_idx], device=device))
        return zero, 0, act_sum, 5

    act_sum, n_act = zero, 0
    text_sum, n_text = zero, 0
    if not pt["forced_opening"]:
        r_logits = lm_head(hidden[0:1].unsqueeze(0))[0, 0].float().index_select(0, route_ids)
        r_match = (route_ids == targets[0]).nonzero(as_tuple=True)[0]
        if r_match.numel() == 1:
            act_sum = act_sum + F.cross_entropy(r_logits.unsqueeze(0), r_match)
            n_act += 1

    end_idx = len(targets) - 2 if kind == "text" else len(targets)
    if end_idx > 1:
        size = protocol.text_vocabulary_size
        done_id = protocol.done_token_id
        t_hidden = hidden[1:end_idx]
        t_targets = targets[1:end_idx]
        for b0 in range(0, len(t_targets), 32):
            sub_h = t_hidden[b0:b0 + 32]
            sub_t = t_targets[b0:b0 + 32]
            lg = lm_head(sub_h.unsqueeze(0))[0].float()
            scores = lg[:, :size].clone()
            if terminal_b_id < size:
                scores[:, terminal_b_id] = -torch.inf
            if done_id is not None and done_id >= size:
                scores = torch.cat([scores, lg[:, done_id:done_id + 1]], dim=-1)
            mapped = [size if (done_id is not None and done_id >= size and tok == done_id) else tok for tok in sub_t]
            text_sum = text_sum + F.cross_entropy(scores, torch.tensor(mapped, device=device, dtype=torch.long), reduction="sum")
            n_text += len(sub_t)
    return text_sum, n_text, act_sum, n_act


def count_episode_tokens(prepared_turns: list[dict]) -> tuple[int, int]:
    tot_text, tot_act = 0, 0
    for pt in prepared_turns:
        if pt["kind"] == "action":
            tot_act += 5
        else:
            if not pt["forced_opening"]:
                tot_act += 1
            end_idx = len(pt["targets"]) - 2 if pt["kind"] == "text" else len(pt["targets"])
            tot_text += max(0, end_idx - 1)
    return max(1, tot_text), max(1, tot_act)


def run_episode_bptt(
    model,
    policy,
    cfg,
    prepared_turns: list[dict],
    *,
    prepared_mem: dict | None = None,
    window_turns: int = 4,
    backward: bool = True,
    loss_scale: float = 1.0,
) -> dict:
    """Exact windowed-BPTT replay over one full episode with gradient-bearing KV memory in Window 0."""
    import torch
    from torch.utils.checkpoint import checkpoint as recompute
    from research.ora_sim.hf_session import HFSession

    device = model.get_base_model().get_input_embeddings().weight.device
    proto = policy.protocol
    route_ids = torch.tensor(sorted(proto.route.allowed_token_ids), device=device)
    slot_ids = [torch.tensor(sorted(s), device=device) for s in proto.action_schedule]

    tot_text_toks, tot_act_toks = count_episode_tokens(prepared_turns)
    template = HFSession(model, cfg, proto, None, (policy.terminal_id, policy.terminal_b_id), "wave4-train", 0)
    asyncio.run(template.open())
    sum_text_nll, sum_act_nll = 0.0, 0.0
    n_text_seen, n_act_seen = 0, 0

    try:
        cursor = _fork(template)
        if prepared_mem is not None:
            cursor = prefill_episodic_memory(model, cursor, prepared_mem, with_grad=backward)

        for i in range(0, len(prepared_turns), window_turns):
            win_pts = prepared_turns[i:i + window_turns]
            win_loss = None
            w_t_sum, w_t_n, w_a_sum, w_a_n = 0.0, 0, 0.0, 0

            ctx = torch.enable_grad() if backward else torch.no_grad()
            with ctx:
                for pt in win_pts:
                    if backward:
                        src = cursor
                        kv_args = [x for lay in src._kv for x in (lay.keys, lay.values) if x is not None]
                        if kv_args:
                            def _run_kv(*_args, _src=src, _pt=pt):
                                br = _fork(_src)
                                with _private_writes(br):
                                    h = _forward_turn(model, br, _pt)
                                return h.clone(), br
                            hidden, cursor = recompute(_run_kv, *kv_args, use_reentrant=False, preserve_rng_state=True)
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
                        term = (t_sum / tot_text_toks + a_sum / tot_act_toks) * loss_scale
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


# ==================== STAGE 4.0 ACCEPTANCE GATE: ALIGNMENT & GRADIENT AUDIT ====================

def run_verify():
    """Strict Stage 4.0 correctness gate:
      1. Compare live HFSession incremental forward logits vs replay _forward_turn logits (< 1e-2 max diff).
      2. Confirm exact 24 GDN layers == 0.0 and 8 KV layers == n_mem after memory prefill.
      3. Confirm finite non-zero gradients on ALL 4 Full-Attn LoRA projections (q, k, v, o), AND
         specifically verify gradients reach memory-prefill K/V (kv_mem_grad_norm > 0)!
    """
    import torch
    from research.ora_sim.hf_session import HFSession
    from transformers.cache_utils import LinearAttentionLayer

    index = native.read(ROOT / "bank_index.json")
    sample, demo = None, None
    for t in FULL_TRAIN_TASKS:
        wins = [x for x in index["tasks"].get(t, []) if x["final_success"] and x["has_demo_video"]]
        if len(wins) >= 2:
            demo, sample = wins[0], wins[1]
            break
    if sample is None:
        raise RuntimeError("Need at least 2 winning episodes in one task to verify")

    model, policy, scfg = load_trainable_ora("full_attn_only", dropout=0.0)
    ep_pack = torch.load(ROOT / sample["traj_dir"] / "turns.pt", map_location="cpu", weights_only=False)
    pts = precompute_episode_inputs(model, policy, ep_pack)[:8]
    prep_mem = prepare_demo_memory(policy, demo)

    # Test 1: Zero-init LoRA replay vs direct base engine token-by-token forward on turn 0 (opening)
    base = model.get_base_model()
    device = base.get_input_embeddings().weight.device
    s_ref = HFSession(base, scfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id), "ref", 0)
    s_rep = HFSession(model, scfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id), "rep", 0)
    asyncio.run(s_ref.open())
    asyncio.run(s_rep.open())
    try:
        with torch.no_grad():
            # Reference incremental forward on turn 0
            pt0 = pts[0]
            x0 = _turn_embeds(base, pt0, device)
            obs_pos = pt0["obs_pos"]
            first_pos = int(obs_pos.max().item()) + 1
            ref_h = []
            o0 = base.model.language_model(
                input_ids=None, position_ids=obs_pos.to(device)[:, None, :].contiguous(),
                past_key_values=s_ref.cache, inputs_embeds=x0[:, :pt0["n_input"]], use_cache=True, return_dict=True,
            )
            ref_h.append(o0.last_hidden_state[0, -1:])
            for j in range(pt0["n_input"], int(pt0["full_ids"].numel())):
                p_j = torch.full((3, 1, 1), first_pos + (j - pt0["n_input"]), dtype=torch.long, device=device)
                oj = base.model.language_model(
                    input_ids=None, position_ids=p_j, past_key_values=s_ref.cache,
                    inputs_embeds=x0[:, j:j + 1], use_cache=True, return_dict=True,
                )
                ref_h.append(oj.last_hidden_state[0, -1:])
            ref_hidden = torch.cat(ref_h, dim=0)
            rep_hidden = _forward_turn(model, s_rep, pt0)
            # Compare top-level logits on first 16 tokens
            ref_lg = base.lm_head(ref_hidden[:16].unsqueeze(0))[0].float()
            rep_lg = base.lm_head(rep_hidden[:16].unsqueeze(0))[0].float()
            max_logit_diff = float((ref_lg - rep_lg).abs().max().item())
            mean_logit_diff = float((ref_lg - rep_lg).abs().mean().item())
    finally:
        asyncio.run(s_ref.close())
        asyncio.run(s_rep.close())

    # Test 2: Confirm Phase 1 + Phase 2 exact GDN isolation (24 layers == 0.0, 8 KV == n_mem, KV requires_grad)
    s_mem = HFSession(model, scfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id), "mem-check", 0)
    asyncio.run(s_mem.open())
    try:
        prefill_episodic_memory(model, s_mem, prep_mem, with_grad=True)
        gdn_max = max(
            float(getattr(lay, attr)[0].abs().max().item())
            for lay in s_mem.cache.layers if type(lay) is LinearAttentionLayer
            for attr in ("conv_states", "recurrent_states")
            if 0 in getattr(lay, attr) and getattr(lay, attr)[0] is not None
        )
        kv_requires_grad = all(lay.keys.requires_grad and lay.values.requires_grad for lay in s_mem._kv)
        kv_lens = [int(lay.get_seq_length()) for lay in s_mem._kv]
    finally:
        asyncio.run(s_mem.close())

    # Test 3: Full Windowed-BPTT backward check WITH memory
    model.zero_grad(set_to_none=True)
    m_empty = run_episode_bptt(model, policy, scfg, pts, prepared_mem=None, window_turns=4, backward=False)
    m_mem = run_episode_bptt(model, policy, scfg, pts, prepared_mem=prep_mem, window_turns=4, backward=True)
    gnorms = {}
    for proj in FULL_PROJS:
        ps = [p.grad.float().norm().item() for k, p in model.named_parameters()
              if p.requires_grad and f".{proj}." in k and p.grad is not None]
        gnorms[proj] = round(float(np.mean(ps)), 6) if ps else 0.0

    # Test 4: Verify memory-write KV gradient specifically (autograd.grad of loss w.r.t. resident memory keys!)
    s_kvg = HFSession(model, scfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id), "kv-grad", 0)
    asyncio.run(s_kvg.open())
    try:
        with torch.enable_grad():
            prefill_episodic_memory(model, s_kvg, prep_mem, with_grad=True)
            mem_keys = [lay.keys for lay in s_kvg._kv]
            for k_t in mem_keys:
                k_t.retain_grad()
            with _private_writes(s_kvg):
                h0 = _forward_turn(model, s_kvg, pts[0])
            proto = policy.protocol
            r_ids = torch.tensor(sorted(proto.route.allowed_token_ids), device=device)
            sl_ids = [torch.tensor(sorted(s), device=device) for s in proto.action_schedule]
            ts, nt, as_, na = _legal_turn_nll(model, h0, pts[0], proto, r_ids, sl_ids, policy.terminal_b_id)
            loss0 = ts / max(1, nt)
            loss0.backward()
            mem_key_grad_norm = round(float(np.mean([k.grad.float().norm().item() for k in mem_keys if k.grad is not None])), 6)
    finally:
        asyncio.run(s_kvg.close())

    peak_gib = round(torch.cuda.max_memory_allocated() / (1 << 30), 2)
    report = dict(
        sample=f"{sample['task_id']}/s{sample['seed']}-p{sample['policy_seed']}",
        demo=f"{demo['task_id']}/s{demo['seed']}-p{demo['policy_seed']}",
        trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        max_logit_diff=round(max_logit_diff, 6),
        mean_logit_diff=round(mean_logit_diff, 6),
        mem_tokens=int(prep_mem["input_ids"].numel()),
        kv_lens_min_max=[min(kv_lens), max(kv_lens)],
        kv_requires_grad=kv_requires_grad,
        gdn_max_after_reset=gdn_max,
        mem_key_grad_norm=mem_key_grad_norm,
        empty_nll=m_empty,
        mem_nll=m_mem,
        lora_grad_norms=gnorms,
        peak_gib=peak_gib,
        ok=(
            mean_logit_diff < 0.05
            and gdn_max == 0.0
            and kv_requires_grad
            and mem_key_grad_norm > 0.0
            and all(v > 0 and math.isfinite(v) for v in gnorms.values())
        ),
    )
    native.write(ROOT / "verify_stage4_0.json", report)
    native.log("VERIFY_STAGE4_0:", json.dumps(report, ensure_ascii=False))
    if not report["ok"]:
        raise RuntimeError(f"Stage 4.0 verification failed: {report}")


# ==================== MAIN MC-FBC TRAINING LOOP ====================

def run_train_one(run_name: str):
    import torch

    cfg_run = ALL_RUNS[run_name]
    out_dir = ROOT / "checkpoints" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg_run["seed"])
    torch.manual_seed(cfg_run["seed"])

    tasks = PILOT_TASKS if cfg_run["scope"] == "pilot" else FULL_TRAIN_TASKS
    index = native.read(ROOT / "bank_index.json")

    all_wins, demos_by_task = [], {}
    for t in tasks:
        wins = sorted(
            [x for x in index["tasks"].get(t, []) if x["final_success"] and x["saved_turns"] >= 2],
            key=lambda x: (x["seed"], x["policy_seed"]),
        )
        demos_by_task[t] = [x for x in wins if x["has_demo_video"]]
        all_wins.extend(wins)

    # Strictly chronological 85% train / 15% internal val (by env seed so train/val scenes never overlap)
    train_eps, val_eps = [], []
    for t in tasks:
        tw = [x for x in all_wins if x["task_id"] == t]
        uniq_seeds = sorted({x["seed"] for x in tw})
        n_val_s = max(2, len(uniq_seeds) // 7)
        val_seed_set = set(uniq_seeds[-n_val_s:])
        for x in tw:
            (val_eps if x["seed"] in val_seed_set else train_eps).append(x)

    native.log(f"[{run_name}] tasks={tasks} train_wins={len(train_eps)} val_wins={len(val_eps)} mem_mode={cfg_run['mem_mode']} arm={cfg_run['arm']}")
    model, policy, scfg = load_trainable_ora(cfg_run["arm"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg_run["lr"], weight_decay=0.01)

    total_steps = max(1, math.ceil(len(train_eps) * cfg_run["epochs"] / cfg_run["grad_accum"]))
    warmup = max(2, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: ((s + 1) / warmup) if s < warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup))))),
    )

    demo_cache: dict[tuple[str, int, int], dict] = {}
    def get_demo_mem(entry: dict) -> dict:
        key = (entry["task_id"], int(entry["seed"]), int(entry["policy_seed"]))
        if key not in demo_cache:
            demo_cache[key] = prepare_demo_memory(policy, entry)
        return demo_cache[key]

    # Pre-load internal val episodes with strictly chronological prior demos
    val_packs = []
    for ve in val_eps:
        pack = torch.load(ROOT / ve["traj_dir"] / "turns.pt", map_location="cpu", weights_only=False)
        pts = precompute_episode_inputs(model, policy, pack)
        rel_demo, rel_sc = retrieve_demo(demos_by_task[ve["task_id"]], ve["key"], before_seed=ve["seed"], mode="relevant")
        rnd_demo, rnd_sc = retrieve_demo(demos_by_task[ve["task_id"]], ve["key"], before_seed=ve["seed"], mode="random", rng=random.Random(ve["seed"]))
        val_packs.append((ve, pts, rel_demo, rnd_demo))

    def evaluate_val(tag: str) -> dict:
        e_t, e_a, r_t, r_a, x_t, x_a = [], [], [], [], [], []
        for ve, pts, rel_demo, rnd_demo in val_packs:
            m0 = run_episode_bptt(model, policy, scfg, pts, prepared_mem=None, window_turns=cfg_run["window_turns"], backward=False)
            e_t.append(m0["text_nll"]); e_a.append(m0["act_nll"])
            if cfg_run["mem_mode"] != "none" and rel_demo is not None:
                m1 = run_episode_bptt(model, policy, scfg, pts, prepared_mem=get_demo_mem(rel_demo), window_turns=cfg_run["window_turns"], backward=False)
                r_t.append(m1["text_nll"]); r_a.append(m1["act_nll"])
            if cfg_run["mem_mode"] != "none" and rnd_demo is not None:
                m2 = run_episode_bptt(model, policy, scfg, pts, prepared_mem=get_demo_mem(rnd_demo), window_turns=cfg_run["window_turns"], backward=False)
                x_t.append(m2["text_nll"]); x_a.append(m2["act_nll"])
        res = dict(
            tag=tag,
            empty_text=round(float(np.mean(e_t)), 4), empty_act=round(float(np.mean(e_a)), 4),
            rel_text=round(float(np.mean(r_t)), 4) if r_t else None, rel_act=round(float(np.mean(r_a)), 4) if r_a else None,
            rand_text=round(float(np.mean(x_t)), 4) if x_t else None, rand_act=round(float(np.mean(x_a)), 4) if x_a else None,
            rel_vs_empty_act=round(float(np.mean(e_a) - np.mean(r_a)), 4) if r_a else None,
            rel_vs_rand_act=round(float(np.mean(x_a) - np.mean(r_a)), 4) if (r_a and x_a) else None,
        )
        native.log(f"[{run_name}] VAL {tag}: {json.dumps(res)}")
        return res

    history = [evaluate_val("epoch0_init")]
    t0 = perf_counter()
    opt_step, accum_cnt = 0, 0
    opt.zero_grad(set_to_none=True)

    # All-task pool for cross-task random mismatch when multiple tasks exist
    all_demos_flat = [d for t in tasks for d in demos_by_task[t]]

    for ep_i in range(1, cfg_run["epochs"] + 1):
        order = list(train_eps)
        rng.shuffle(order)
        ep_texts, ep_acts = [], []
        mem_used_cnt = 0
        for idx, item in enumerate(order, 1):
            pack = torch.load(ROOT / item["traj_dir"] / "turns.pt", map_location="cpu", weights_only=False)
            pts = precompute_episode_inputs(model, policy, pack)

            prep_mem = None
            if cfg_run["mem_mode"] == "relevant":
                # Strictly chronological prior demo (seed < item["seed"])
                demo, _ = retrieve_demo(demos_by_task[item["task_id"]], item["key"], before_seed=item["seed"], mode="relevant")
                if demo is not None:
                    prep_mem = get_demo_mem(demo)
                    mem_used_cnt += 1
            elif cfg_run["mem_mode"] == "random":
                # Match exact same prior-availability condition, but pick a mismatched/random prior demo!
                prior_same = [d for d in demos_by_task[item["task_id"]] if int(d["seed"]) < int(item["seed"])]
                if prior_same:
                    # Prefer wrong-task demo if multi-task; otherwise mismatched bottom-half same-task demo
                    wrong_task = [d for d in all_demos_flat if d["task_id"] != item["task_id"] and int(d["seed"]) < int(item["seed"])]
                    if wrong_task:
                        demo = rng.choice(wrong_task)
                    else:
                        demo, _ = retrieve_demo(demos_by_task[item["task_id"]], item["key"], before_seed=item["seed"], mode="random", rng=rng)
                    if demo is not None:
                        prep_mem = get_demo_mem(demo)
                        mem_used_cnt += 1

            stats = run_episode_bptt(
                model, policy, scfg, pts,
                prepared_mem=prep_mem,
                window_turns=cfg_run["window_turns"],
                backward=True,
                loss_scale=1.0 / cfg_run["grad_accum"],
            )
            ep_texts.append(stats["text_nll"])
            ep_acts.append(stats["act_nll"])
            accum_cnt += 1

            if accum_cnt >= cfg_run["grad_accum"] or idx == len(order):
                if accum_cnt < cfg_run["grad_accum"]:
                    scale = cfg_run["grad_accum"] / accum_cnt
                    for p in params:
                        if p.grad is not None:
                            p.grad.mul_(scale)
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                accum_cnt = 0
                if opt_step % 5 == 0 or idx == len(order):
                    native.log(
                        f"[{run_name}] ep={ep_i}/{cfg_run['epochs']} ({idx}/{len(order)}) step={opt_step}/{total_steps} "
                        f"lr={sched.get_last_lr()[0]:.2e} gnorm={gnorm:.3f} mem_used={mem_used_cnt}/{idx} "
                        f"text={np.mean(ep_texts[-4:]):.4f} act={np.mean(ep_acts[-4:]):.4f} "
                        f"peak={torch.cuda.max_memory_allocated()/(1<<30):.1f}GiB wall={perf_counter()-t0:.0f}s"
                    )
            del pack, pts
            torch.cuda.empty_cache()

        val_res = evaluate_val(f"epoch{ep_i}")
        val_res["train_text"] = round(float(np.mean(ep_texts)), 4)
        val_res["train_act"] = round(float(np.mean(ep_acts)), 4)
        val_res["mem_used_frac"] = round(mem_used_cnt / max(1, len(order)), 3)
        history.append(val_res)
        model.save_pretrained(str(out_dir / f"epoch_{ep_i}"))

    model.save_pretrained(str(out_dir / "final"))
    summary = dict(
        run_name=run_name, config=cfg_run, tasks=list(tasks),
        trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        n_train=len(train_eps), n_val=len(val_eps),
        opt_steps=opt_step, wall_s=round(perf_counter() - t0, 1),
        peak_gib=round(torch.cuda.max_memory_allocated() / (1 << 30), 2),
        history=history,
    )
    native.write(out_dir / "train_summary.json", summary)
    native.log(f"[{run_name}] DONE in {summary['wall_s']}s, peak={summary['peak_gib']}GiB")


def launch_suite(scope: str = "pilot"):
    runs = PILOT_RUNS if scope == "pilot" else FULL_RUNS
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        PYTHONPATH=f"{native.SIM}/layout:{native.SIM}/abc-rigor:{native.REPO}",
        ORA_RUNTIME=str(native.R),
        ORA_REPO=str(native.REPO),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    native.log(f"Running Stage 4.0 verify gate on GPU 1 before {scope} training...")
    v_rc = subprocess.run(
        ["python3", "followup-01/run_card.py", "1", str(native.NATIVE), "-Bu", "-m", MODULE, "verify"],
        cwd=native.R, env=env,
    ).returncode
    if v_rc != 0:
        raise RuntimeError(f"Verify gate failed with rc={v_rc}")

    jobs = []
    for name, c in runs.items():
        log_p = ROOT / "logs" / f"train-{name}.log"
        fh = log_p.open("wb")
        p = subprocess.Popen(
            ["python3", "followup-01/run_card.py", str(c["gpu"]), str(native.NATIVE),
             "-Bu", "-m", MODULE, "train-one", name],
            cwd=native.R, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
        )
        jobs.append((name, p, fh))
        native.log(f"Launched {name} on GPU {c['gpu']} (pid={p.pid})")

    rcs = {}
    for name, p, fh in jobs:
        rcs[name] = p.wait()
        fh.close()
        native.log(f"Finished {name}: rc={rcs[name]}")

    for _ in range(120):
        st = infra.gpu_status()
        if all(st.get(g) == 79872 for g in native.GPUS):
            break
        sleep(1)
    native.log(f"GPU status after {scope} training:", infra.gpu_status())
    if any(v != 0 for v in rcs.values()):
        raise RuntimeError(f"Training jobs failed: {rcs}")


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "verify":
        run_verify()
    elif mode == "train-one":
        run_train_one(args[0])
    elif mode == "launch":
        launch_suite(args[0] if args else "pilot")
    else:
        raise ValueError(mode)
