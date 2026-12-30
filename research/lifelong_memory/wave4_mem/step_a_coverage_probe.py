"""Train-only, frozen Step A intervention at the first divergent action.

Run --check-only on CPU before using --out under run_card.py 1. Nothing is
written to the trajectory bank. Indices in this module are one-based chunks.
"""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import tstar_policy_probe as t
from .injection_sensitivity_probe import digest, require, w

dose = t.dose
BASELINE = t.AUDIT.with_name("tstar-policy-probe-25pairs.json")
SCHEMES = ("orig16", "fixed16_swap_tstar", "uniform32", "early20_tail12",
           "early20_tail12_mask_tstar")
FIELDS = ("act_slots", "vis_views", "vis_delta", "state_norm", "state_delta", "meta")


def schedules(n, target):
    """Swap nearest (earlier wins a tie). Mask a newly restored action with
    the preceding transition, duplicating it in place to preserve 32 positions.
    """
    require(n >= 32 and 1 <= target <= 20, "Unexpected window")
    orig = np.linspace(1, n, 16).round().astype(int).tolist()
    uniform = np.linspace(1, n, 32).round().astype(int).tolist()
    early = list(range(1, 21)) + np.linspace(21, n, 12).round().astype(int).tolist()
    swap, mask = orig.copy(), early.copy()
    if target not in orig:
        swap[min(range(16), key=lambda i: abs(orig[i]-target))] = target
        mask[target-1] = target-1
    return dict(zip(SCHEMES, (orig, swap, uniform, early, mask), strict=True))


def inputs():
    pairs, records, plan = t.inputs()
    old = w.native.read(BASELINE)
    require(all(v == old["plan"][k] for k, v in plan.items() if k != "revision"),
            "Changed donor, model or paired input")
    plan.update(baseline_sha256=digest(BASELINE), schemes=list(SCHEMES),
                shared_mask="Target scene schedule for both prior failure and donor",
                positions="Linear interpolation 16 to 32, align_corners=True")
    requests = {}
    for pair, r, prior in zip(pairs, records, old["rows"], strict=True):
        donor = plan["sources"][str(pair.seed)]["random"]
        require(pair.seed == prior["seed"] and int(donor["seed"]) in w.FIXED_TRAIN_ENV_SEEDS
                and int(donor["seed"]) != pair.seed, "Not a Train mismatch")
        for entry in (pair.fail, donor):
            key = entry["traj_dir"]
            requests.setdefault(key, []).append(pair.seed)
    plan["failure_tapes"] = {d: digest(dose.ROOT / d / "turns.pt") for d in requests}
    return pairs, records, plan, requests, old


def prepare(path, targets):
    fail = dose.cf.load_record(dict(traj_dir=path))
    require(not fail["final_success"] and fail["seed"] in w.FIXED_TRAIN_ENV_SEEDS
            and fail["task_id"] == dose.arena.TASK
            and path.endswith(f"/seed-{fail['seed']}-p{fail['policy_seed']}"), "Invalid Train failure")
    n = len(fail["obs_by_chunk"]) - 1
    actions = {x["chunk_idx"]: x["generated"][:5] for x in fail["turns"] if x["kind"] == "action"}
    require(n == 159 and set(fail["obs_by_chunk"]) == set(range(1, n+2))
            and all(len(actions[i]) == 5 for i in range(1, n+1)), "Incomplete transition tape")
    grids = {seed: schedules(n, c) for seed, c in targets.items()}
    union = sorted({i for g in grids.values() for grid in g.values() for i in grid})
    require(union[-1] == n, "Preserve temporal normalization")
    # Keep every text turn and every original observation. Filtering only
    # actions makes native linspace enumerate the complete requested union.
    turns = [x for x in fail["turns"] if x["kind"] != "action" or x["chunk_idx"] in union]
    return dict(fail, turns=turns), grids, union, actions


def select(rich, grid):
    lookup = {c: i for i, c in enumerate(rich["transition_chunks"])}
    idx = [lookup[c] for c in grid]
    return dict({k: rich[k][idx] for k in FIELDS}, transition_chunks=grid,
                cot_segs=rich["cot_segs"], task_emb=rich["task_emb"])


def encode(enc, rich, emb):
    steps = len(rich["transition_chunks"])
    if steps == 16:
        return enc(rich, emb)
    require(steps == 32 and enc.step_pos.shape[1] == 16, "Bad position geometry")
    pos = F.interpolate(enc.step_pos.transpose(1, 2), size=32, mode="linear",
                        align_corners=True).transpose(1, 2).contiguous()
    return torch.func.functional_call(enc, {"step_pos": pos}, (rich, emb))


def encoder(name):
    enc = w.RichLatentMemoryFormer(k_lat=32)
    enc.load_state_dict(torch.load(dose.folder(name) / "rich_encoder.pt", weights_only=True,
                                   map_location="cpu"))
    return enc.eval().requires_grad_(False)


def matched(name, inputs):
    """Same CPU embedding rows, FP32 encoder and FP64 slot matching as the original probe."""
    from safetensors import safe_open
    enc = encoder(name)
    with safe_open(w.native.MODEL / "model.safetensors", framework="pt", device="cpu") as f:
        table = f.get_slice("model.language_model.embed_tokens.weight")
        ids = torch.cat([r["act_slots"] for batch in inputs.values() for r in batch])
        lo, hi = int(ids.min()), int(ids.max())+1
        require(0 <= lo < hi <= table.get_shape()[0], "Bad FSQ IDs")
        weight = table[lo:hi]

        def embed(x):
            return F.embedding(x-lo, weight)

        means = {}
        for scheme, batch in inputs.items():
            require(len(batch) == 25, "Mean needs all 25 scenes")
            z = torch.cat([encode(enc, r, embed) for r in batch])
            mu, stats = dose.mp.matched_mean(z)
            if scheme == "orig16":
                require(stats["bf16_sha256"] == dose.MEANS[name], "Mean drift")
            means[scheme] = mu.bfloat16()
    return means


def latent_shift(z, original):
    x, y = z.double().flatten(), original.double().flatten()
    return dict(cos=float(F.cosine_similarity(x, y, dim=0)),
                relative_l2=float((x-y).norm()/y.norm()))


def key(z):
    return hashlib.sha256(dose.prefix_bytes(z)).hexdigest()


@torch.no_grad()
def evaluate(ora, pts, z, row):
    """Fork once after scoring the first unequal slot. No batch-size change."""
    net, policy = ora.backend.engine, ora.backend.policy
    base = net.get_base_model()
    hf = dose.fresh(net, policy, ora.backend.session_cfg)
    asyncio.run(hf.open())
    try:
        dose.prefill(ora, hf, z)
        for pt in pts[:-1]:
            w._forward_turn(net, hf, pt)
        pt = pts[-1]
        pos = pt["obs_pos"].to(hf.device) + hf.next_position
        emb = w._turn_embeds(base, pt, hf.device)[:, :pt["n_input"]]
        start = int(pos.max()) + 1
        split = row["slots_different"][0]-1
        require(len(hf._slots) == 5 and 0 <= split < 5, "Bad FSQ split")

        def step(cache, i, x, position):
            h = base.model.language_model(inputs_embeds=x, position_ids=position.reshape(3, 1, -1),
                                          past_key_values=cache, use_cache=True,
                                          return_dict=True).last_hidden_state[:, -1:]
            return base.lm_head(h)[0, 0].index_select(0, hf._slots[i])

        def advance(cache, tokens, i):
            x = net.get_input_embeddings()(torch.tensor([[tokens[i-1]]], device=hf.device))
            return step(cache, i, x, torch.full((3, 1), start+i-1, device=hf.device, dtype=torch.long))

        shared = [step(hf.cache, 0, emb, pos)]
        for i in range(1, split+1):
            shared.append(advance(hf.cache, row["fsq_win"], i))
        scores = []
        for side in ("fsq_win", "fsq_fail"):
            tokens = row[side]
            cache = deepcopy(hf.cache) if side == "fsq_win" and split < 4 else hf.cache
            logits = shared + [advance(cache, tokens, i) for i in range(split+1, 5)]
            scores.append(t.logps(logits, hf._slots, tokens))
        return dict(plus=scores[0], minus=scores[1], views=t.scores(*scores, row["slots_different"]))
    finally:
        asyncio.run(hf.close())

def build_bank(ora, requests, targets):
    bank = {}
    for i, (path, seeds) in enumerate(requests.items(), 1):
        tape, grids, union, actions = prepare(path, {s: targets[s] for s in seeds})
        rich = w.extract_rich_experience(ora.backend.engine, ora.backend.policy, tape, num_steps=len(union))
        require(rich["transition_chunks"] == union and rich["act_slots"].tolist() ==
                [actions[j] for j in union], "Not exact one-chunk transitions")
        original = grids[seeds[0]]["orig16"]
        if (dose.ROOT / path / "rich_exp_v3.pt").exists():
            stored = dose.cf.load_record(dict(traj_dir=path), "rich_exp_v3.pt")
            require(stored["transition_chunks"] == original, "Unexpected original sampling")
            reference = select(rich, original)
            for k in (*FIELDS, "cot_segs", "task_emb"):
                require(torch.equal(reference[k], stored[k]), f"Re-extraction drift {path} {k}")
        for seed, g in grids.items():
            bank[path, seed] = {scheme: select(rich, grid) for scheme, grid in g.items()}
        w.native.log("exact transitions", i, "/", len(requests), path, len(union))
    return bank


def check_anchor(result, old):
    for field in ("latent_sha256", "plus", "minus"):
        require(result[field] == old[field], f"orig16 drift: {field}")


@torch.no_grad()
def run(ora, inputs_checked, out):
    from peft import PeftModel
    pairs, records, plan, requests, old = inputs_checked
    net = PeftModel.from_pretrained(ora.backend.engine, str(dose.folder(t.REF)), is_trainable=False)
    ora.backend.engine = net
    for name in t.MODELS[1:]:
        net.load_adapter(str(dose.folder(name)), adapter_name=name, is_trainable=False)
    net.eval().requires_grad_(False)
    targets = {r["seed"]: r["t_star"] for r in records}
    bank = build_bank(ora, requests, targets)
    batches = {g: [bank[p.fail["traj_dir"], p.seed][g] for p in pairs] for g in SCHEMES}
    means, encs = {}, {}
    for name in dose.MODELS:
        means[name] = matched(name, batches)
        encs[name] = encoder(name).to("cuda:0")
        w.native.log("Mean", name, {k: key(v) for k, v in means[name].items()})
    emb = net.get_base_model().get_input_embeddings()
    for pair, r, prior in zip(pairs, records, old["rows"], strict=True):
        tape = t.aligned(*dose.cf.checked_pair(pair), r)
        pts = w.precompute_episode_inputs(net, ora.backend.policy, tape)
        require(pts[-1]["chunk_idx"] == r["t_star"] and pts[-1]["kind"] == "action"
                and not pts[-1]["forced_opening"] and not any(r["tstar_repeat_guard_fired"]), "Bad endpoint")
        rel = bank[pair.fail["traj_dir"], pair.seed]
        rnd = bank[plan["sources"][str(pair.seed)]["random"]["traj_dir"], pair.seed]
        row = {k: r[k] for k in ("seed", "t_star", "slots_different", "fsq_win", "fsq_fail")}
        row.update(grids={g: rel[g]["transition_chunks"] for g in SCHEMES}, models={})
        for name in dose.MODELS:
            net.set_adapter(name, inference_mode=True)
            net.eval().requires_grad_(False)
            require(net.active_adapters == [name] and not any(p.requires_grad for p in net.parameters()),
                    "Check frozen adapter")
            cache, anchors, arms = {}, {}, {}
            for g in SCHEMES:
                require(row["grids"][g] == rnd[g]["transition_chunks"], "Unequal source schedules")
                zs = dict(Empty=None, Relevant=encode(encs[name], rel[g], emb).bfloat16(),
                          Random=encode(encs[name], rnd[g], emb).bfloat16(), Mean=means[name][g].to("cuda:0"))
                if g == "orig16":
                    anchors = zs
                arms[g] = {}
                for arm, z in zs.items():
                    h = key(z) if z is not None else None
                    if h not in cache:
                        cache[h] = evaluate(ora, pts, z, r)
                    result = dict(latent_sha256=h, **cache[h])
                    if z is not None:
                        result["shift_vs_orig16"] = latent_shift(z, anchors[arm])
                    if g == "orig16":
                        check_anchor(result, prior["models"][name][arm])
                    arms[g][arm] = result
            row["models"][name] = arms
            w.native.log("Step A", pair.seed, name, "orig16 exact", len(cache), "unique inputs")
        dose.save(out / f"seed-{pair.seed}.json", row)
    dose.save(out / "complete.json", dict(seeds=list(targets), plan_sha256=dose.sha(plan)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-only", action="store_true")
    group.add_argument("--out", type=Path)
    opt = parser.parse_args()
    checked = inputs()
    pairs, records, plan, requests, old = checked
    targets = {r["seed"]: r["t_star"] for r in records}
    if opt.check_only:
        for pair, r in zip(pairs, records, strict=True):
            t.aligned(*dose.cf.checked_pair(pair), r)
        for path, seeds in requests.items():
            prepare(path, {s: targets[s] for s in seeds})
        batch = [dose.cf.load_record(p.fail, "rich_exp_v3.pt") for p in pairs]
        for name in dose.MODELS:
            matched(name, {"orig16": batch})
        require(not torch.cuda.is_initialized(), "GPU touched in CPU preflight")
        print(json.dumps(dict(plan_sha256=dose.sha(plan), failures=len(requests),
                              hits={g: sum(x in schedules(159, x)[g] for x in targets.values())
                                    for g in SCHEMES})))
        return
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "1" and
            opt.out.resolve().parent == (dose.ROOT / "scratch").resolve(), "Expected GPU 1 and scratch")
    opt.out.mkdir(exist_ok=False)
    dose.save(opt.out / "plan.json", plan)
    w.native.log("Step A plan", dose.sha(plan))
    from ..icl.cot_injector import FrozenOra
    ora = FrozenOra(w.native.MODEL)
    try:
        run(ora, checked, opt.out)
    finally:
        ora.shutdown()
    w.native.log("Step A complete")


if __name__ == "__main__":
    main()
