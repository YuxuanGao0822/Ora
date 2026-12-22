"""Phase 1N. Replay a single real knapsack rollout with the PEFT adapters disabled.

Usage under run_card.py 1: venv-native/bin/python -IBu replay.py SHA EPISODE [--tokenwise]
The default, differentiable shape is one causal LM forward per turn. Incremental
replay is diagnostic only. Neither command performs a backward pass or update.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = Path("/data1/workspace/gaoyuxuan2/ora-runtime/followup-05-rl-native")
REVISION = "88b958391af7f29bcbbd166727d104d45391b713"
TASK = "reasoning_pnp_d_knapsack"
CHANNELS = ("think", "action", "done")
BLOCK = 32


def checked(path, expected=None):
    assert path.is_absolute() and path.is_relative_to(ROOT) and path.resolve(strict=True) == path
    raw = path.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Rollout artifact checksum mismatch for {path.name}")
    return raw


def episode_info(path):
    raw = checked(path / "shas.json")
    shas = json.loads(raw)
    summary = json.loads(checked(path / "summary.json", shas["summary.json"]))
    assert summary["revision"] == REVISION and summary["task"] == TASK
    assert summary["status"] == "complete" and 20 <= summary["seed"] < 120
    assert not summary["guard"] and not summary["adaptive"] and summary["max_chunks"] == 300
    assert summary["sampling"] == dict(text_temperature=0.6, text_top_k=20,
                                       action_temperature=0.5, action_top_k=25)
    assert summary["route"] == dict(temperature=0.5, top_k=25, sampled=True)
    assert re.fullmatch("[a-f0-9]{40}", summary["sha"])
    files = [f"turn-{i:04d}.pt" for i in range(1, summary["turns"] + 1)]
    assert files and set(files) == {p.name for p in path.glob("turn-*.pt")}
    assert set(files) == {name for name in shas if name.startswith("turn-") and name.endswith(".pt")}
    return summary, files, shas, hashlib.sha256(raw).hexdigest()


def load_turn(path, expected):
    import torch
    assert shutil.disk_usage(ROOT).free >= 200 << 30
    return torch.load(io.BytesIO(checked(path, expected)), map_location="cpu", weights_only=True)


def validate_turn(t, s, policy, kernel):
    """Validate known inputs and the entire generation mask, including the unconsumed token."""
    import torch
    from distribution import audit_turn

    n, steps, ids, pos = t["n_input"], t["steps"], t["ids"], t["positions"]
    assert t["turn"] == s.turn + 1 and t["resident_before"] == s.resident_tokens
    assert t["next_position_before"] == s.next_position
    assert t["force"] == (policy.protocol.think_token_id if s.turn == 0 else None)
    assert t["evicted"] == (t["kind"] == "action")
    assert n > 1 and steps and ids.ndim == 1 and ids.numel() == n + len(steps) - 1
    assert pos.shape == (3, ids.numel()) and pos.dtype == ids.dtype == torch.long
    assert ids[n:].tolist() == [r["token"] for r in steps[:-1]]
    assert n + s.resident_tokens + len(steps) <= s.cfg.max_context_tokens
    first_position = int(pos[:, :n].max()) + 1
    assert int(pos[:, :n].min()) == s.next_position
    generated_pos = torch.arange(len(steps) - 1) + first_position
    assert torch.equal(pos[:, n:], generated_pos.expand(3, -1))
    mask = audit_turn(kernel, steps, n, t["force"], t["kind"])
    assert list(mask) == list(t["policy_token_mask"]) and len(mask) == n + len(steps)
    assert not any(mask[:n]) and list(mask[n:]) == [r["mask"] for r in steps]
    assert all(r["kind"] != "forced" or r["mask"] == 0 for r in steps)
    grid, visual = t["image_grid_thw"], t["visual_features"]
    assert t["image_token_id"] == policy.image_token_id and grid.shape == (3, 3)
    image_count = int((ids[:n] == policy.image_token_id).sum())
    merge = policy.adapter._hf_config.vision_config.spatial_merge_size
    assert image_count == int(grid.prod(dim=-1).sum()) // (merge ** 2)
    assert image_count > 0 and visual.shape == (image_count, policy.hidden_size)
    assert visual.dtype == torch.bfloat16 and torch.isfinite(visual).all()
    return first_position + len(steps) - 1


def state_signature(s, validate=False):
    """State tensor identity, storage and version before/after KV-only crop."""
    import torch
    from transformers.cache_utils import LinearAttentionLayer
    result, finite = [], []
    for layer in s.cache.layers:
        if type(layer) is not LinearAttentionLayer:
            continue
        for key in ("conv_states", "recurrent_states"):
            values = getattr(layer, key)
            assert isinstance(values, dict) and values[0] is not None
            v = values[0]
            if validate:
                finite.append(torch.isfinite(v).all())
            result.append((id(v), v.data_ptr(), v.numel(), None if v.is_inference() else v._version))
    assert len(result) == 48 and len(s._kv) == 8
    if validate and not torch.stack(finite).all():
        raise FloatingPointError(f"Non-finite GDN state on turn {s.turn + 1}")
    return result


def embed(base, t):
    # Match Qwen3_5Model.forward exactly for a precomputed visual pooler output.
    # Only the prefill contains image placeholders. A generated ID identical to
    # image_token_id must NOT be treated as another camera embedding.
    embeddings = base.get_input_embeddings()(t["ids"].to("cuda")[None])
    placeholders = t["ids"] == t["image_token_id"]
    placeholders[t["n_input"]:] = False
    image_mask = placeholders.to("cuda")[None, :, None].expand_as(embeddings)
    return embeddings.masked_scatter(image_mask, t["visual_features"].to(embeddings))


def forward_turn(model, s, t, next_position, *, tokenwise=False):
    """Return [decisions, hidden] aligned to each next-token prediction.

    The batched path leaves autograd enabled when called in a grad context.
    Stateful truncated BPTT must separately isolate writes to the mutable cache.
    """
    import torch
    base = model.get_base_model()
    x = embed(base, t)
    pos = t["positions"].to("cuda")[:, None, :]
    n, length = t["n_input"], t["ids"].numel()

    def forward(i, j):
        out = base.model.language_model(
            input_ids=None, position_ids=pos[:, :, i:j].contiguous(), attention_mask=None,
            past_key_values=s.cache, inputs_embeds=x[:, i:j], use_cache=True, return_dict=True)
        assert out.past_key_values is s.cache
        return out.last_hidden_state[0]

    if tokenwise:
        assert not torch.is_grad_enabled(), "Incremental recurrent FLA is forward-only"
        # Avoid retaining the entire long prefill through a final-row view.
        hs = [forward(0, n)[-1:].clone()]
        hs.extend(forward(i, i + 1) for i in range(n, length))
        hidden = torch.cat(hs, dim=0)
    elif t.get("canary_mode") == "split" and length - n >= 2:
        # The first suffix decision is predicted by the last observation row.
        # Never send a length-1 suffix to the forward-only fused recurrent kernel.
        route = forward(0, n)[-1:].clone()
        hidden = torch.cat((route, forward(n, length)), dim=0)
    else:
        hidden = forward(0, length)[n - 1:]
    assert hidden.shape == (len(t["steps"]), x.shape[-1])
    before = state_signature(s, validate=True)
    s._commit(length, next_position, t["evicted"])
    assert before == state_signature(s)
    assert s.resident_tokens == t["resident_after"] and s.next_position == t["next_position_after"]
    s.turn += 1
    return hidden


def iter_replay(model, policy, cfg, episode_dir, tokenwise=False):
    """Yield (turn, aligned_hidden, kernel, session) for each sequential turn."""
    from distribution import Kernel
    from hf_session import HFSession

    summary, files, shas, _ = episode_info(episode_dir)
    kernel = Kernel(policy.protocol, policy.terminal_b_id, policy.newline_token_id, policy.terminal_id)
    s = HFSession(model, cfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id),
                  "disabled-adapter-replay", summary["policy_seed"])
    asyncio.run(s.open())
    try:
        for name in files:
            t = load_turn(episode_dir / name, shas[name])
            assert t["seed"] == summary["seed"] and t["policy_seed"] == s.seed
            next_position = validate_turn(t, s, policy, kernel)
            hidden = forward_turn(model, s, t, next_position, tokenwise=tokenwise)
            yield t, hidden, kernel, s
    finally:
        asyncio.run(s.close())


def distributions(model, t, hidden, kernel, block=BLOCK):
    """Compute actual top-k after masking, never project back onto the rollout support."""
    import torch
    active = [i for i, r in enumerate(t["steps"]) if r["mask"]]
    for start in range(0, len(active), block):
        indices = active[start:start+block]
        records = [t["steps"][i] for i in indices]
        inputs = hidden.index_select(0, torch.tensor(indices, device=hidden.device))
        logits = model.get_base_model().lm_head(inputs.unsqueeze(0))[0]
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"Non-finite logits on turn {t['turn']}, active offset {start}")
        yield indices, records, kernel.replay_many(logits, records)


def aggregates(rows):
    if not rows:
        return dict(token_count=0, mean_entropy=None, mean_abs_diff=None, max_abs_diff=None,
                    kl_ref_init=None, kl_to_ref=None, grad_norm=None, pass_alignment=False)
    finite = [r for r in rows if not r["missing"]]
    exact = [r for r in rows if r["kl_to_ref"] is not None]
    k3 = [r["k3"] for r in rows if r["k3"] is not None]
    n = len(rows)
    assert all(row["abs_diff"] is not None for row in finite)
    ave = statistics.mean
    values = dict(
        token_count=n, finite_count=len(finite), sampled_missing=n-len(finite),
        support_changes=sum(not r["support_equal"] for r in rows),
        dropped_support_rows=sum(bool(r["dropped"]) for r in rows),
        expanded_support_rows=sum(bool(r["added"]) for r in rows),
        done_252173=sum(r["token"] == 252173 for r in rows),
        mean_entropy=ave(r["old_entropy"] for r in rows),
        replay_mean_entropy=ave(r["entropy"] for r in rows),
        mean_abs_diff=ave(r["abs_diff"] for r in finite) if len(finite) == n else None,
        max_abs_diff=max(r["abs_diff"] for r in finite) if len(finite) == n else None,
        kl_ref_init=ave(k3) if len(k3) == n else None, k3_undefined_count=n-len(k3),
        kl_to_ref=ave(r["kl_to_ref"] for r in exact) if len(exact) == n else None,
        infinite_exact_kl_count=n-len(exact),
        finite_only_mean_abs_diff=ave(r["abs_diff"] for r in finite) if finite else None,
        finite_only_max_abs_diff=max(r["abs_diff"] for r in finite) if finite else None,
        finite_only_k3=ave(k3) if k3 else None,
        grad_norm=None)
    values["pass_alignment"] = (
        len(finite) == n and len(exact) == n and len(k3) == n and values["mean_abs_diff"] < .01
        and values["kl_ref_init"] < .01 and values["kl_to_ref"] < .01)
    return values


def group(rows):
    return {channel: aggregates([r for r in rows if r["channel"] == channel]) for channel in CHANNELS}


def line(file, value):
    print(json.dumps(value, allow_nan=False, separators=(",", ":")), file=file)


def run(model, policy, cfg, args, out):
    import torch
    from distribution import compare_many

    source, _, _, manifest = episode_info(args.episode)
    start = time.monotonic()
    rows, counts = [], collections.Counter()
    # Hold transformer hidden states fixed and change only head projection
    # and categorical grouping. This diagnoses batching drift independently
    # of GDN recurrence, attention layouts and eviction.
    single_head = []
    forced, prefill = collections.Counter(), 0
    print("REPLAY", source["sha"], source["seed"], source["turns"], flush=True)
    with (out / "tokens.jsonl").open("x") as tokens, (out / "turns.jsonl").open("x") as turns:
        for t, hidden, kernel, s in iter_replay(model, policy, cfg, args.episode, args.tokenwise):
            current = []
            counts[t["kind"]] += 1
            prefill += t["n_input"]
            forced.update(step["reason"] for step in t["steps"] if not step["mask"])
            for indices, records, ds in distributions(model, t, hidden, kernel, 1 if args.tokenwise else BLOCK):
                cmp = compare_many(ds, records)
                for i, old, comparison in zip(indices, records, cmp, strict=True):
                    row = dict(turn=t["turn"], step=i, token=old["token"], channel=old["channel"],
                               kind=old["kind"], slot=old["slot"], old_lp=old["lp"],
                               old_entropy=old["entropy"], **comparison)
                    assert row["channel"] in CHANNELS
                    line(tokens, row)
                    current.append(row)
            assert len(current) == sum(t["policy_token_mask"])
            rows.extend(current)
            metrics = aggregates(current)
            line(turns, dict(
                turn=s.turn, kind=t["kind"], evicted=t["evicted"], n_input=t["n_input"],
                consumed=t["ids"].numel(), visual_tokens=t["visual_features"].shape[0],
                next_position=s.next_position, resident=s.resident_tokens,
                channels=group(current), overall=metrics))
            turns.flush()
            tokens.flush()
            if s.turn <= 2 or s.turn % 25 == 0 or t["kind"] != "action":
                print("TURN", s.turn, t["kind"], len(current), "mean", metrics["mean_abs_diff"],
                      "finite", metrics.get("finite_only_mean_abs_diff"), "elapsed",
                      round(time.monotonic()-start, 2), flush=True)
            if not args.tokenwise:
                cursor = 0
                for indices, records, ds in distributions(model, t, hidden, kernel, 1):
                    rec = records[0]
                    assert indices[0] == current[cursor]["step"]
                    cmp = compare_many(ds, records)[0]
                    single_head.append(dict(turn=t["turn"], step=indices[0], token=rec["token"],
                                            channel=rec["channel"], old_entropy=rec["entropy"], **cmp))
                    cursor += 1
                assert cursor == len(current)
    torch.cuda.synchronize()
    assert sum(counts.values()) == source["turns"]
    assert counts["action"] == source["chunks"]
    assert counts["text"] + counts["truncated"] == source["reasoning_turns"]
    assert counts["done"] == int(source["emitted_done_252173"]) == sum(r["token"] == 252173 for r in rows)
    channels = group(rows)
    if single_head:
        assert len(rows) == len(single_head)
        with (out / "single_head.jsonl").open("x") as f:
            for row in single_head:
                line(f, row)
    assert sum(c["token_count"] for c in channels.values()) == len(rows)
    assert all(channels[c]["token_count"] == source["channels"][c]["token_count"] for c in CHANNELS)
    result = dict(
        commit=args.sha, rollout_commit=source["sha"], revision=REVISION, task=TASK, seed=source["seed"],
        episode=str(args.episode), rollout_shas_sha256=manifest, wall_seconds=time.monotonic()-start,
        mode="tokenwise_diagnostic" if args.tokenwise else "teacher_forced_turn",
        head_block=1 if args.tokenwise else BLOCK, projection_arm="all_lm", adapter_disabled=True,
        token_count=len(rows), turn_counts=counts, evicted_actions=counts["action"],
        sampled_252173=sum(r["token"] == 252173 for r in rows),
        masked_input_count=prefill, forced_counts=forced,
        verified_masks_and_positions=True, full_kv_layers=8, gdn_layers_preserved=24,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / (1 << 30),
        peak_reserved_gib=torch.cuda.max_memory_reserved() / (1 << 30),
        channels=channels, overall=aggregates(rows),
        teacher_with_single_head=group(single_head) if single_head else None,
        lora_projection_sizes={name: sum(p.numel() for k,p in model.named_parameters()
                                         if ".lora_" in k and f".{name}." in k)
                               for name in ("linear_attn", "self_attn")},
        alignment_pass=(not args.tokenwise and all(c["pass_alignment"] for c in channels.values())),
        notes=[
            "Forward-only alignment. No backward, optimizer or weight update. grad_norm is unmeasured.",
            "Single-head control reuses whole-turn hidden states but scores one decision at a time.",
            "Inputs, absolute M-RoPE positions and sampled prefixes from one real trajectory. ViT bypassed.",
            "Policy mask includes the final prediction even when its token is not consumed by the LM.",
            "done covers stochastic route choices plus 252173. It is not a count of episode terminations.",
            "kl_ref_init is the observed mean of Schulman k3 with reference=replay and policy=rollout.",
            "kl_to_ref is exact conditional KL(rollout||replay). Lost support gives +infinity encoded as null.",
            "Missing sampled tokens have -infinite new logprob. No finite-only statistic can pass alignment.",
            "Tokenwise diagnostic cannot pass the train-shape check. A pass here is not Gate 1N approval."],
        output_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.jsonl")})
    with (out / "summary.json").open("x") as f:
        print(json.dumps(result, allow_nan=False, indent=2), file=f)
    print("ALIGNMENT", result["alignment_pass"], json.dumps(channels, allow_nan=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    parser.add_argument("episode", type=Path)
    parser.add_argument("--tokenwise", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(HERE))
    from adapters import check, load_model
    check(args.sha)
    episode_info(args.episode)
    mode = "tokenwise" if args.tokenwise else "teacher"
    out = ROOT / f"replay-{mode}-{time.time_ns()}"
    out.mkdir()
    print("REPLAY_DIR", out, flush=True)
    for name, part in dict(HOME="home", XDG_CACHE_HOME="xdg", HF_HOME="hf", TORCH_HOME="torch",
                           TMPDIR="tmp", TRITON_CACHE_DIR="triton", TORCHINDUCTOR_CACHE_DIR="inductor",
                           TORCH_EXTENSIONS_DIR="ext", CUDA_CACHE_PATH="cuda", NUMBA_CACHE_DIR="numba",
                           MPLCONFIGDIR="mpl", TORCH_COMPILE_DEBUG_DIR="debug").items():
        directory = ROOT / "cache" / part
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(directory)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1",
                      MKL_NUM_THREADS="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    model, policy, cfg = load_model("all_lm")
    try:
        import torch
        os.chdir(out)
        # Keep tensor version counters enabled for the before/after eviction checks.
        with model.disable_adapter(), torch.no_grad():
            result = run(model, policy, cfg, args, out)
    finally:
        policy.encoder.close()
    if not args.tokenwise and not result["alignment_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
