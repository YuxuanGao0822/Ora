"""Frozen Train-only event probe. No updates, rollouts or lookahead in the replay.

Run --check-only without CUDA first. Pass --out to a fresh scratch directory
under a single run_card lease. Each branch teacher-forces its own FSQ prefix.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from statistics import fmean

import torch

from . import injection_sensitivity_probe as dose
from .injection_sensitivity_probe import digest, require, w

REF = "w411_memless_fail"
MODELS = (REF, "memless_dpo_ep1", *dose.MODELS)
VIEWS = ("full", "diff", "first")
AUDIT = Path(__file__).resolve().parents[1] / "evidence/phase_a/event-aligned-tstar-audit-25pairs.json"


def aligned(win, fail, row):
    """Validate every stored input up to the target, including signed zeros."""
    t = row["t_star"]
    require(row["pre_action_history_exact"] and win["prompt"] == fail["prompt"], "Prompt/history")
    prefixes = []
    for pack, key in ((win, "fsq_win"), (fail, "fsq_fail")):
        prefix = []
        for turn in pack["turns"]:
            prefix.append(turn)
            if turn["kind"] == "action" and turn["chunk_idx"] == t:
                break
        actions = [x for x in prefix if x["kind"] == "action"]
        require([x["chunk_idx"] for x in actions] == list(range(1, t+1))
                and prefix[-1]["generated"][:5] == row[key] and len(row[key]) == 5,
                "Action history or target")
        prefixes.append(prefix)
    require(prefixes[0][:-1] == prefixes[1][:-1], "Diverged before t*")
    slots = [i for i, (x, y) in enumerate(zip(row["fsq_win"], row["fsq_fail"], strict=True), 1) if x != y]
    require(slots and slots == row["slots_different"], "FSQ mask")
    obs = {}
    for c in range(1, t+1):
        a, b = win["obs_by_chunk"][c], fail["obs_by_chunk"][c]
        require(len(a["images"]) == 3 and a["images"] == b["images"]
                and len(a["state"]) == len(b["state"]) == 20
                and struct.pack("<20d", *a["state"]) == struct.pack("<20d", *b["state"]),
                f"Input mismatch at chunk {c}")
        obs[c] = a
    return dict(win, turns=prefixes[0], obs_by_chunk=obs)


def candidate(pt, tokens):
    require(len(tokens) == 5 and len(pt["targets"]) >= 5, "Expected five slots")
    y = list(tokens) + list(pt["targets"][5:])
    x = pt["full_ids"]
    return dict(pt, targets=y, full_ids=torch.cat((x[:pt["n_input"]], x.new_tensor(y[:-1]))))


def logps(logits, supports, tokens):
    """Condition on Act. Normalize only over the legal codebook per slot."""
    require(len(logits) == len(supports) == len(tokens) == 5, "Expected five distributions")
    out = []
    for x, ids, tok in zip(logits, supports, tokens, strict=True):
        v, support = x.detach().cpu().double(), ids.cpu()
        loc = (support == tok).nonzero().flatten()
        require(v.ndim == 1 and v.shape == support.shape and len(loc) == 1
                and torch.isfinite(v).all(), "Invalid FSQ distribution or target")
        out.append(float(v.log_softmax(0)[loc.item()]))
    return out


def scores(plus, minus, slots):
    require(len(plus) == len(minus) == 5 and slots and list(slots) == sorted(set(slots))
            and 1 <= slots[0] <= slots[-1] <= 5, "Invalid positions")
    result = {}
    for name, indices in zip(VIEWS, (range(1, 6), slots, slots[:1]), strict=True):
        p, m = (math.fsum(x[i-1] for i in indices) for x in (plus, minus))
        result[name] = dict(plus=p, minus=m, pref=p-m)
    return result


def evaluate(ora, turns, z, row):
    """Use the single-sequence anchored decoder for both candidates.

    Up through the first changed slot the two distributions must agree
    exactly. Thereafter each branch conditions on its own previous tokens,
    even when the token scored at a later position is identical.
    """
    slots = row["slots_different"]
    values, prefix = [], None
    for key in ("fsq_win", "fsq_fail"):
        tokens = row[key]
        tape = [*turns[:-1], candidate(turns[-1], tokens)]
        logits, supports = dose.anchored(ora, tape, z, teacher=True)
        shared = [x.cpu() for x in logits[:slots[0]]]
        if prefix is not None:
            require(all(torch.equal(a, b) for a, b in zip(prefix, shared, strict=True)),
                    f"Unequal common-prefix logits at {row['seed']}")
        prefix = shared
        values.append(logps(logits, supports, tokens))
    return dict(plus=values[0], minus=values[1], views=scores(*values, slots))


def summarize(rows):
    """All signs and averages are over scenes. Do not treat the 39 slots as IID."""
    def measure(xs):
        return dict(mean=fmean(xs), positive=sum(x > 0 for x in xs), zero=xs.count(0))

    summary = {}
    for view in VIEWS:
        summary[view] = {}
        for name in MODELS:
            cells = {}
            for arm in rows[0]["models"][name]:
                entries = []
                for row in rows:
                    r = row["models"]
                    value = r[name][arm]["views"][view]
                    value["reward"] = value["pref"] - r[REF]["Empty"]["views"][view]["pref"]
                    entries.append(value)
                cells[arm] = {k: measure([x[k] for x in entries]) for k in entries[0]}
            gains = {}
            if name in dose.MODELS:
                for arm in dose.OTHER:
                    vals = [r["models"][name] for r in rows]
                    gains[arm] = {k: measure([v["Relevant"]["views"][view][k] -
                                             v[arm]["views"][view][k] for v in vals])
                                  for k in ("plus", "pref")}
            summary[view][name] = dict(arms=cells, relevant_minus=gains)
    return summary


def inputs():
    audit = w.native.read(AUDIT)
    index = dose.ROOT / "bank_index.json"
    require(audit["split"] == "train" and digest(index) == audit["bank_index_sha256"], "Bank mismatch")
    bank = w.native.read(index)
    pairs = dose.cf.training_pairs(bank)
    records = audit["rows"]
    require(len(records) == len(pairs) == 25 and sum(r["t_star"] for r in records) == 156
            and sum(len(r["slots_different"]) for r in records) == 39, "Unexpected event set")
    weights = {}
    for name in MODELS:
        filenames = ["adapter_model.safetensors", "adapter_config.json"]
        if name in dose.MODELS:
            filenames.append("rich_encoder.pt")
        weights[name] = {f: digest(dose.folder(name) / f) for f in filenames}
    sources = {}
    for pair, row in zip(pairs, records, strict=True):
        for key, entry in (("win", pair.win), ("fail", pair.fail)):
            require(row["seed"] == pair.seed and row[key]["traj_dir"] == entry["traj_dir"]
                    and digest(dose.ROOT / entry["traj_dir"] / "turns.pt") == row[key]["sha256"],
                    f"Changed Train input {pair.seed}")
        donor = dose.donors(bank, pair.seed)
        path = dose.ROOT / donor["traj_dir"] / "rich_exp_v3.pt"
        if not path.exists():
            path = path.with_name("turns.pt")
        sources[str(pair.seed)] = dict(
            relevant_sha256=digest(dose.ROOT / pair.fail["traj_dir"] / "rich_exp_v3.pt"),
            random=dict(seed=donor["seed"], policy_seed=donor["policy_seed"], traj_dir=donor["traj_dir"],
                        file=path.name, sha256=digest(path)))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=AUDIT.parent, text=True).strip()
    return pairs, records, dict(revision=revision, input_audit_sha256=digest(AUDIT),
                                weights=weights, means=dose.MEANS, sources=sources)

@torch.no_grad()
def run(ora, pairs, records, plan, means, out):
    from peft import PeftModel

    backend = ora.backend
    backend.engine = net = PeftModel.from_pretrained(backend.engine, str(dose.folder(REF)), is_trainable=False)
    encoders = {}
    for name in MODELS[1:]:
        net.load_adapter(str(dose.folder(name)), adapter_name=name, is_trainable=False)
        if name in means:
            enc = w.RichLatentMemoryFormer(k_lat=32)
            enc.load_state_dict(torch.load(dose.folder(name) / "rich_encoder.pt", weights_only=True,
                                           map_location="cpu"))
            encoders[name] = enc.eval().requires_grad_(False).to("cuda:0")
    net.eval().requires_grad_(False)
    results = []
    for pair, r in zip(pairs, records, strict=True):
        tape = aligned(*dose.cf.checked_pair(pair), r)
        # The ViT and token embedding table are frozen across all five adapters.
        pts = w.precompute_episode_inputs(net, backend.policy, tape)
        require(pts[-1]["kind"] == "action" and pts[-1]["chunk_idx"] == r["t_star"]
                and not pts[-1]["forced_opening"] and not any(r["tstar_repeat_guard_fired"]), "Bad endpoint")
        rel = dose.cf.load_record(pair.fail, "rich_exp_v3.pt")
        source = plan["sources"][str(pair.seed)]
        row = {k: r[k] for k in ("seed", "t_star", "slots_different", "fsq_win", "fsq_fail")}
        row["models"] = {}
        for name in MODELS:
            adapter = "default" if name == REF else name
            net.set_adapter(adapter, inference_mode=True)
            net.eval().requires_grad_(False)
            require(net.active_adapters == [adapter] and not any(x.requires_grad for x in net.parameters()),
                    f"Unfrozen or inactive adapter {name}")
            keys, memory = {"Empty": "Empty"}, {"Empty": None}
            if name in means:
                scales, memory = dose.encoded(ora, encoders[name], means[name].to("cuda:0"), rel, source["random"])
                keys = scales["1.0"]
                require(keys["Mean"] == dose.MEANS[name] and len(set(keys.values())) == 4, "Bad memory binding")
            row["models"][name] = {
                arm: dict(latent_sha256=None if arm == "Empty" else key, **evaluate(ora, pts, memory[key], r))
                for arm, key in keys.items()
            }
        results.append(row)
        dose.save(out / f"seed-{pair.seed}.json", row)
        w.native.log("t*", pair.seed, r["t_star"], len(results), "/25", "14 conditions verified")
    require(len(results) == 25 and len({x["seed"] for x in results}) == 25, "Incomplete cohort")
    summary = summarize(results)
    doc = dict(plan=plan, scope="Train B0. 25 paired scenes. 156 common input chunks. No rollout or update.",
               units="Natural log probability summed per event given Act. full=5 slots, diff=unequal slots, "
                     "first=first unequal slot. Legal BF16 logits normalized in float64. "
                     "pref=plus-minus. reward=pref minus w411_memless_fail Empty pref without beta. "
                     "Gains=Relevant minus named arm. Positive/zero counts and means over 25 scenes.",
               replay="Identical teacher history through first unequal slot logits (checked bitwise). "
                      "Then branch-specific FSQ histories. Relevant uses prior failure rich_exp_v3. "
                      "Mean includes all 25 Train failures. One deterministic other-scene Train donor per target.",
               summary=summary, rows=results)
    with (out / "tstar-policy-probe-25pairs.json").open("x") as f:
        json.dump(doc, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--check-only", action="store_true")
    args.add_argument("--out", type=Path)
    opt = parser.parse_args()
    pairs, records, plan = inputs()
    means = {m: dose.mean_prefix(m) for m in dose.MODELS}
    if opt.check_only:
        for pair, row in zip(pairs, records, strict=True):
            aligned(*dose.cf.checked_pair(pair), row)
        require(not torch.cuda.is_initialized(), "CPU preflight initialized CUDA")
        print(json.dumps(dict(plan_sha256=dose.sha(plan), pairs=len(records), means=dose.MEANS)))
        return
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "3", "Expected run_card.py 3")
    require((dose.ROOT / "scratch").resolve() in opt.out.resolve().parents, "Use a fresh scratch directory")
    opt.out.mkdir(parents=False, exist_ok=False)
    dose.save(opt.out / "plan.json", plan)
    w.native.log("t* plan", dose.sha(plan))
    from ..icl.cot_injector import FrozenOra
    ora = FrozenOra(w.native.MODEL)
    try:
        run(ora, pairs, records, plan, means, opt.out)
    finally:
        ora.shutdown()
    w.native.log("t* complete")


if __name__ == "__main__":
    main()
