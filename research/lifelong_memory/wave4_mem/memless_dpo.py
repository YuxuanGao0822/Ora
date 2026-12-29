"""Memory-free control for the frozen A0 recipe. Train split only.

Use run_card.py for verify/train. check-data validates the actual A0 ledger
on CPU. Rich records participate only in the inherited alignment check.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
from types import SimpleNamespace

import torch

from . import cf_dpo as cf
from . import wave4_1_1 as w


SOURCE = "w411_memless_fail"
RUN = "memless_dpo_fsq_mean"
A0 = "cf_dpo_w411_memless_fail_a0_fsq_mean"
OBJ = cf.Objective(score_mode="fsq_mean", bc_mode="split", lambda_dpo_init=.02, lambda_ct=0.)
CFG = {k: v for k, v in w.W411_RUNS[SOURCE].items() if k != "gpu"}
BRANCHES = ("chosen", "rejected")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def objective():
    return {k: v for k, v in asdict(OBJ).items() if k not in ("gamma", "lambda_ct")}


def batches(pairs):
    # A0's order RNG is independent of both mismatch and BC dropout streams.
    order = random.Random(CFG["seed"])
    canonical = sorted(pairs, key=lambda p: p.seed)
    size = CFG["grad_accum"]
    for epoch in range(1, CFG["epochs"] + 1):
        plan = order.sample(canonical, len(canonical))
        for start in range(0, len(plan), size):
            yield epoch, plan[start:start + size]


def check_data(pairs):
    directory = w.ROOT / "checkpoints"
    a0 = directory / A0
    manifest = w.native.read(a0 / "manifest.json")
    cfg = manifest["train_config"]
    require(CFG["arm"] == "all_lm" and CFG["rep"] == "none" and CFG["enc_lr"] == 0, "Bad control")
    for k in ("arm", "lr", "epochs", "window_turns", "grad_accum", "seed", "w_motor", "w_think"):
        require(CFG[k] == cfg[k], f"A0 config drift: {k}")
    require(manifest["source"] == SOURCE and manifest["args"]["init_mode"] == "clean_memless"
            and manifest["rng_seeds"]["order"] == CFG["seed"] == 42, "Wrong A0 baseline")
    require(all(manifest["objective"][k] == v for k, v in objective().items()), "Objective drift")
    pair_audit = cf.audit_pairs(pairs)
    require(pair_audit == manifest["pair_audit"], "Pair or initial mask drift")
    logs = [json.loads(line) for line in (a0 / "updates.jsonl").read_text().splitlines()]
    plan = list(batches(pairs))
    require(len(logs) == len(plan) == 28, "Expected 28 updates")
    # A scalar on CPU suffices to check the actual optimizer scheduler sequence.
    scalar = torch.nn.Parameter(torch.zeros(()))
    opt, sched = cf.optimizer_schedule([dict(params=[scalar], lr=CFG["lr"])], len(plan))
    for step, ((epoch, batch), row) in enumerate(zip(plan, logs, strict=True), 1):
        require((row["epoch"], row["step"], row["lr"][0]) == (epoch, step, sched.get_last_lr()[0]),
                f"Schedule drift at step {step}")
        require([(q["win"], q["fail"]) for q in row["pairs"]] ==
                [(p.win["traj_dir"], p.fail["traj_dir"]) for p in batch], f"Batch drift at step {step}")
        opt.step()
        sched.step()
    source = directory / SOURCE / "final"
    state = cf.adapter_state(source)
    other = cf.adapter_state(a0 / "epoch_1")
    require(state.keys() == other.keys() and all(state[k].shape == other[k].shape for k in state),
            "LoRA key or shape drift")
    count = sum(v.numel() for v in state.values())
    require(count == 18_112_512, "Unexpected trainable parameter count")
    return dict(pair_audit=pair_audit, matched_steps=len(plan), trainable=count, tensors=len(state),
                reference_adapter_sha256=hashlib.sha256((source / "adapter_model.safetensors").read_bytes()).hexdigest(),
                objective=objective(), train_config=CFG, train_seeds=pair_audit["seeds"])


def run_pair(replay, reference=None, *, scale=1., log_forward=False):
    def recorded(branch, **kw):
        require(branch in BRANCHES, "Unexpected memory branch")
        stats = replay(branch, **kw)
        if log_forward and not kw["backward"]:
            w.native.log("step=1 forward", branch, json.dumps(stats, allow_nan=False))
        return stats
    return cf.backward_pair(recorded, reference, OBJ, scale=scale, memless=True)


def train(engine, pairs, checked, *, verify_only=False):
    """Step 1's first scheduled pair doubles as the no-update verification gate.

    Cache both scores from the unchanged policy on that batch. Score all
    remaining pairs before optimizer.step. No second resident 9B is needed.
    """
    require(engine.encoder is None and engine.cfg == CFG, "Expected the memory-free W411 loader")
    groups = list(engine.groups())
    params = groups[0]["params"]
    require(len(groups) == 1 and len(params) == 304 and sum(p.numel() for p in params) == checked["trainable"],
            "Unexpected trainable parameters")
    plan = list(batches(pairs))
    opt, sched = cf.optimizer_schedule(groups, len(plan))
    out = w.ROOT / "checkpoints" / RUN
    if not verify_only:
        out.mkdir(exist_ok=False)
    manifest = dict(**checked, source=SOURCE, run_id=RUN, reference=SOURCE + "/final",
                    sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                                text=True).strip(),
                    eval=dict(rep="none"), rng_seeds=dict(order=CFG["seed"]), all_contexts_empty=True,
                    optimizer="AdamW", weight_decay=.01, max_grad_norm=1.,
                    dpo_traj="Different teacher-forced histories, scored on conditional FSQ only.",
                    dpo_init="Common initial state and opening, distinct first actions only.")
    refs = {}
    for step, (epoch, batch) in enumerate(plan, 1):
        opt.zero_grad(set_to_none=True)
        detail = []
        for i, pair in enumerate(batch):
            first = step == 1 and i == 0
            if first:
                w.native.log("step=1 verify and first pair", pair.seed)
            report = run_pair(engine.prepare(pair), None if step == 1 else refs[pair.seed],
                              scale=1 / len(batch), log_forward=first)
            if step == 1:
                refs[pair.seed] = cf.reference_record(report["branches"], OBJ)
            if first:
                norm = float(torch.nn.utils.clip_grad_norm_(params, math.inf, error_if_nonfinite=True))
                require(norm > 0 and report["init_active"] and report["preference"] == 0
                        and report["preference_init"] == 0, "Step 1 verification failed")
                gate = dict(seed=pair.seed, norms=dict(lora=norm * len(batch)), **report)
                print(json.dumps(gate, allow_nan=False), flush=True)
                if verify_only:
                    opt.zero_grad(set_to_none=True)
                    return gate
                manifest["gate"] = gate
                w.native.write(out / "manifest.json", manifest)
            detail.append(dict(win=pair.win["traj_dir"], fail=pair.fail["traj_dir"],
                               empty_bc=True, **report))
        if step == 1:
            for pair in pairs:
                if pair.seed not in refs:
                    refs[pair.seed] = engine.reference(pair, OBJ)
                    json.dumps(refs[pair.seed], allow_nan=False)
                    w.native.log(f"frozen reference {len(refs)}/{len(pairs)}", pair.seed)
            w.native.write(out / "reference.json", refs)
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
        lr = sched.get_last_lr()
        opt.step()
        sched.step()
        row = dict(epoch=epoch, step=step, grad_norm=norm, lr=lr, pairs=detail)
        with (out / "updates.jsonl").open("a") as log:
            print(json.dumps(row, allow_nan=False), file=log)
        w.native.log(f"[{RUN}] epoch={epoch} step={step}/{len(plan)} gnorm={norm:.4f}")
        if step == len(plan) or plan[step][0] != epoch:
            engine.save(out / f"epoch_{epoch}")
    engine.save(out / "final")
    w.native.write(out / "train_summary.json", dict(**manifest, opt_steps=len(plan), n_train=len(pairs)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check-data", "verify", "train"))
    mode = parser.parse_args(argv).mode
    if mode == "train" and (w.ROOT / "checkpoints" / RUN).exists():
        raise FileExistsError(RUN)
    pairs = cf.training_pairs(w.native.read(w.ROOT / "bank_index.json"))
    checked = check_data(pairs)
    print(json.dumps(checked, allow_nan=False), flush=True)
    if mode != "check-data":
        torch.manual_seed(CFG["seed"])
        engine = cf.W411Replay(SimpleNamespace(model=SOURCE, init_mode="checkpoint"))
        train(engine, pairs, checked, verify_only=mode == "verify")


if __name__ == "__main__":
    main()
