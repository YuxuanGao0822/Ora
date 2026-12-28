"""Stage A1. Clean-start CF-DPO with a VICReg-style floor on Train failure features.

check-data audits the 25 paired failures and calibrates on CPU. Use run_card.py
for verify (no step) or train (includes verify). No extra policy replays.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import islice
import json
import math
import random
import subprocess

import torch
from torch.nn import functional as F

from . import cf_dpo as cf, cf_encoder_audit, wave4_1_1 as w


BATCH = 8
EPS = 1e-8
TAU_VAR = 0.25
# Calibrated on both the fresh encoder and the W411 Latent final checkpoint.
# Slot correlations are already large at initialization, so keep their weight small.
LAMBDA_VAR = 0.01
LAMBDA_COV = 0.002
DEFAULTS = cf.Objective(score_mode="fsq_mean", lambda_dpo_init=.02, lambda_ct=.4)
FEATURES = ("vis_views", "vis_delta", "state_norm", "state_delta", "meta",
            "cot_segs", "task_emb", "act_slots")


def anti_loss(u, *, tau_var=TAU_VAR, lambda_var=LAMBDA_VAR, lambda_cov=LAMBDA_COV):
    """Unit slots [B,K,H]. Population variance gives mean_h(s²) = residual + EPS.

    The floor acts coordinate by coordinate. An aggregate residual above tau²
    alone cannot switch off every hinge. Pairwise cosine is diagnostic only.
    """
    if u.ndim != 3 or min(u.shape) < 2:
        raise ValueError("Expected B x K x H with at least two samples, slots and features")
    b, k, h = u.shape
    with torch.no_grad():
        lengths = u.norm(dim=-1)
        if not torch.allclose(lengths, torch.ones_like(lengths), rtol=1e-5, atol=1e-6):
            raise ValueError("Expected finite unit slots before out_scale")

    residual = u - u.mean(dim=0)
    s = (h * residual.square().mean(dim=0) + EPS).sqrt()
    var = (tau_var - s).relu().mean()
    # Flatten B,H within each slot. Only the K x K correlation matrix is needed.
    x = residual.transpose(0, 1).flatten(1)
    x = x * (x.square().sum(dim=1, keepdim=True) + EPS).rsqrt()
    corr = x @ x.T
    cov = corr[~torch.eye(k, dtype=torch.bool, device=u.device)].square().mean()
    loss = lambda_var * var + lambda_cov * cov
    with torch.no_grad():
        vectors = F.normalize(u.flatten(1), dim=-1)
        gram = vectors @ vectors.T
        cosine = (gram.sum() - gram.diagonal().sum()) / (b * (b - 1))
        energy = residual.square().sum(-1).mean() / lengths.square().mean()
        metrics = dict(anti_var=var.item(), anti_cov=cov.item(), anti_loss=loss.item(),
                       batch_residual_energy=energy.item(), batch_pairwise_cos=cosine.item(),
                       var_active_fraction=(s < tau_var).float().mean().item())
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError(metrics)
    return loss, metrics


def unit_features(enc, memories, embed):
    """Vectorize RichLatentMemoryFormer.forward through out_proj, before its scalar.

    W411.forward inserts a singleton batch dimension. Use its actual modules
    with batched inputs and expanded queries, even when out_scale is exactly 0.
    """
    device = enc.queries.device

    def stack(name, dtype=torch.float32):
        return torch.stack([m[name] for m in memories]).to(device=device, dtype=dtype)

    with torch.no_grad():
        actions = embed(stack("act_slots", torch.long)).float()
    views = enc.vis_proj(enc.vis_norm(stack("vis_views"))) + enc.view_pos
    vision = enc.vis_fuse(views.flatten(2)) + enc.vdelta_proj(enc.vdelta_norm(stack("vis_delta")))
    slots = enc.act_proj(enc.act_norm(actions)) + enc.slot_pos
    state = enc.state_mlp(torch.cat([stack(n) for n in ("state_norm", "state_delta", "meta")], -1))
    steps = vision + enc.act_fuse(slots.flatten(2)) + state + enc.step_pos
    cot = enc.cot_proj(enc.cot_norm(stack("cot_segs"))) + enc.cot_pos
    task = enc.task_proj(enc.task_norm(stack("task_emb")))
    kv = torch.cat([task, steps, cot], dim=1)
    q = enc.queries.expand(len(memories), -1, -1)
    for block in enc.blocks:
        q = block(q, kv)
    return F.normalize(enc.out_proj(enc.out_norm(q)), dim=-1)


def failure_bank(pairs):
    """Only the paired Train failures. Never rebuild or modify a cache."""
    bank = {}
    for p in pairs:
        e = p.fail
        expected = f"trajs/{e['task_id']}/seed-{p.seed}-p{e['policy_seed']}"
        if (p.seed in bank or p.seed not in w.FIXED_TRAIN_ENV_SEEDS or e["seed"] != p.seed
                or e["task_id"] not in w.PILOT_TASKS or e["role"] != "train"
                or e["final_success"] or e["traj_dir"] != expected):
            raise ValueError(f"Invalid Train failure at {p.seed}")
        rich = torch.load(w.ROOT / expected / "rich_exp_v3.pt", weights_only=True,
                          map_location="cpu", mmap=True)
        if rich["is_win"] or rich["prompt"] != e["prompt"] or rich["act_slots"].shape != (16, 5):
            raise ValueError(f"Invalid failure cache at {p.seed}")
        bank[p.seed] = {name: rich[name] for name in FEATURES}
    if len(bank) != 25:
        raise ValueError("Expected 25 distinct paired failures")
    return bank


def anti_seeds(current, bank, rng):
    """Keep all policy examples. A0's 25th pair needs seven extra failures."""
    remaining = sorted(set(bank) - set(current))
    if not 1 <= len(current) <= 4 or len(remaining) != len(bank) - len(current):
        raise ValueError("Expected 1 to 4 distinct paired Train seeds")
    return list(current) + rng.sample(remaining, BATCH - len(current))


def rng_seeds(seed):
    return dict(order=seed, mismatches=seed + 1, bc_dropout=seed + 2, anti=seed + 3)


def batches(args, pairs, bank):
    """Advance A0's three random streams unchanged across epoch boundaries."""
    streams = {k: random.Random(v) for k, v in rng_seeds(args.seed).items()}
    for epoch in range(1, args.epochs + 1):
        plan = cf.epoch_plan(pairs, streams["order"], args.dropout,
                             negative_rng=streams["mismatches"], dropout_rng=streams["bc_dropout"])
        for start in range(0, len(plan), 4):
            batch = plan[start:start + 4]
            seeds = anti_seeds([p.seed for p, _, _ in batch], bank, streams["anti"])
            yield epoch, batch, seeds, start + len(batch) == len(plan)


def _norm(tensors):
    return float(torch.nn.utils.get_total_norm([x for x in tensors if x is not None],
                                               error_if_nonfinite=True))


def anti_pass(enc, embed, memories, args, *, accumulate=False, probe_pull=False):
    """One encoder batch, no language model call. Measure both terms before clipping."""
    u = unit_features(enc, memories, embed)
    loss, metrics = anti_loss(u, tau_var=args.tau_var, lambda_var=args.lambda_var,
                              lambda_cov=args.lambda_cov)
    params = [p for p in enc.parameters() if p.requires_grad and p is not enc.out_scale]
    grads = torch.autograd.grad(loss, params, retain_graph=probe_pull)
    metrics["enc_grad_norm_anti"] = _norm(grads)
    if probe_pull:
        # CPU calibration only. Directional derivative of residual energy in
        # the direction -grad(L_anti), without an optimizer or a weight update.
        energy = (u - u.mean(0)).square().sum(-1).mean()
        de = torch.autograd.grad(energy, params)
        slope = -math.fsum(float((g * h).sum()) for g, h in zip(grads, de, strict=True))
        metrics["residual_descent_slope"] = slope
    if accumulate:
        # The scalar amplitude may dominate the policy norm. Compare directions
        # on the actual shared parameter set as well as the entire encoder.
        features = _norm(p.grad for p in params)
        scale = enc.out_scale.grad
        amplitude = 0. if scale is None else abs(scale.item())
        metrics.update(enc_grad_norm_policy=math.hypot(features, amplitude),
                       enc_grad_norm_policy_features=features, enc_grad_abs_out_scale=amplitude)
        # Policy gradients already include 1/len(batch). Add the mean regularizer once.
        with torch.no_grad():
            for p, g in zip(params, grads, strict=True):
                if p.grad is None:
                    p.grad = g
                else:
                    p.grad.add_(g)
        metrics["enc_grad_norm_combined"] = _norm(p.grad for p in enc.parameters())
    return metrics


def calibrate(args, pairs, bank):
    """CPU only. Compare the entire fixed bank and the actual seven epoch-one batches."""
    from safetensors import safe_open

    ids = torch.stack([m["act_slots"] for m in bank.values()])
    lo, hi = int(ids.min()), int(ids.max()) + 1
    with safe_open(w.native.MODEL / "model.safetensors", framework="pt", device="cpu") as f:
        table = f.get_slice("model.language_model.embed_tokens.weight")
        if lo < 0 or hi > table.get_shape()[0]:
            raise ValueError("Invalid FSQ token")
        weight = table[lo:hi]

    def embed(tokens):
        return F.embedding(tokens - lo, weight)

    plan = [seeds for _, _, seeds, _ in islice(batches(args, pairs, bank), math.ceil(len(pairs) / 4))]
    result = {}
    for name in ("fresh", "w411_latent_fail"):
        enc = cf.fresh_encoder(args.seed, args.init_out_scale)
        if name != "fresh":
            path = w.ROOT / "checkpoints" / name / "final" / "rich_encoder.pt"
            enc.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        all_train = anti_pass(enc, embed, list(bank.values()), args, probe_pull=True)
        steps = [dict(seeds=seeds, **anti_pass(enc, embed, [bank[s] for s in seeds], args, probe_pull=True))
                 for seeds in plan]
        result[name] = dict(all_train=all_train, epoch_1_batches=steps)
    return result


def verify(engine, pairs, obj, args, bank):
    """A0's actual replay gate clears gradients. Probe the regularizer separately."""
    gate = cf.verify(engine, pairs, obj)
    seeds = anti_seeds([gate["seed"]], bank, random.Random(rng_seeds(args.seed)["anti"]))
    diag = anti_pass(engine.encoder, engine.model.get_input_embeddings(), [bank[s] for s in seeds], args)
    policy, anti = gate["norms"]["encoder"], diag["enc_grad_norm_anti"]
    if diag["anti_loss"] > 0 and not anti > 0:
        raise RuntimeError("Active anti-collapse loss has no gradient")
    if anti >= policy:
        raise RuntimeError(f"Check A1 weights before training: anti={anti}, policy={policy}")
    return dict(**gate, anti_seeds=seeds, enc_grad_norm_policy=policy, **diag)


def output_dir(args):
    return w.ROOT / "checkpoints" / f"cf_dpo_a1_{args.model}_{args.run_id}"


def train(engine, pairs, obj, args, gate, bank):
    """Same frozen reference, pair replay, optimizer and scheduler as A0."""
    cfg = engine.cfg
    if cfg["grad_accum"] != 4 or cfg["k_lat"] != 32:
        raise ValueError("A1 requires the W411 4-pair, 32-slot recipe")
    out = output_dir(args)
    out.mkdir(parents=True, exist_ok=False)
    audit = cf.audit_pairs(pairs)
    manifest = dict(
        source=args.model, args=vars(args), objective=asdict(obj), gate=gate,
        sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=w.native.REPO, text=True).strip(),
        train_config=cfg, train_seeds=[p.seed for p in pairs], rng_seeds=rng_seeds(args.seed),
        pair_audit=audit, n_distinct_init=audit["n_distinct_init"], n_eligible_init=audit["n_eligible_init"],
        initial_geometry=engine.initial_geometry, dropout_target="MC-FBC only",
        spans="Conditional FSQ (5 slots), unforced route, sampled text",
        dpo_traj="Teacher-forced trajectory proxy with divergent histories and observations.",
        dpo_init="Chunk-1 FSQ with identical memory, o0 and pre-action history. Mask ties and "
                 "unmatched openings. Eventual success is a label, not causal evidence.",
        regularizers=["one-sided coordinate std floor", "squared off-diagonal slot correlations"],
        anti=dict(batch=BATCH, eps=EPS, tau_var=args.tau_var, lambda_var=args.lambda_var,
                  lambda_cov=args.lambda_cov, features="unit slots before out_scale",
                  sampling="Current failures plus distinct Train supplement (4+4, tail 1+7)"),
        eval=dict(rep=cfg["rep"], k_lat=cfg["k_lat"], video_budget=cfg.get("video_budget")))
    w.native.write(out / "manifest.json", manifest)
    refs = {p.seed: engine.reference(p, obj) for p in pairs}
    w.native.write(out / "reference.json", refs)
    groups = list(engine.groups())
    parameters = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(pairs) / cfg["grad_accum"])
    warmup = max(2, int(steps * 0.1))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.55 + 0.45 * math.cos(math.pi * (step - warmup) / max(1, steps - warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    embed = engine.model.get_input_embeddings()
    with (out / "updates.jsonl").open("x") as log:
        for step, (epoch, batch, seeds, last) in enumerate(batches(args, pairs, bank), 1):
            opt.zero_grad(set_to_none=True)
            detail = []
            for pair, other, drop in batch:
                report = cf.backward_pair(engine.prepare(pair, other), refs[pair.seed], obj,
                                          drop=drop, scale=1 / len(batch))
                detail.append(dict(win=pair.win["traj_dir"], fail=pair.fail["traj_dir"],
                                   random=other["traj_dir"], empty_bc=drop, **report))
            diag = anti_pass(engine.encoder, embed, [bank[s] for s in seeds], args, accumulate=True)
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True))
            policy_loss = math.fsum(r["loss"] for r in detail) / len(batch)
            row = dict(epoch=epoch, step=step, grad_norm=norm, lr=sched.get_last_lr(), pairs=detail,
                       anti_seeds=seeds, policy_loss=policy_loss, loss=policy_loss + diag["anti_loss"], **diag)
            line = json.dumps(row, allow_nan=False)
            opt.step()
            sched.step()
            print(line, file=log, flush=True)
            w.native.log(f"[{out.name}] epoch={epoch} step={step}/{steps} gnorm={norm:.4f}",
                         json.dumps(diag, allow_nan=False))
            if last:
                engine.save(out / f"epoch_{epoch}")
                geometry = cf_encoder_audit.append_epoch(out, epoch)
                w.native.log("Train encoder", json.dumps(geometry, allow_nan=False))
    engine.save(out / "final")
    w.native.write(out / "train_summary.json", dict(**manifest, opt_steps=steps, n_train=len(pairs)))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("check-data", "verify", "train"))
    parser.add_argument("--model", default="w411_memless_fail", choices=("w411_memless_fail",))
    parser.add_argument("--init-mode", default="clean_memless", choices=("clean_memless",))
    parser.add_argument("--init-out-scale", type=float, default=.02)
    parser.add_argument("--run-id", default="a1_fsq_mean")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=.2)
    parser.add_argument("--tau-var", type=float, default=TAU_VAR)
    parser.add_argument("--lambda-var", type=float, default=LAMBDA_VAR)
    parser.add_argument("--lambda-cov", type=float, default=LAMBDA_COV)
    for key, value in asdict(DEFAULTS).items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, str):
            parser.add_argument(flag, choices=(value,), default=value)
        else:
            parser.add_argument(flag, type=float, default=value)
    args = parser.parse_args(argv)
    if (any(not math.isfinite(x) or x < 0 for x in vars(args).values() if isinstance(x, float))
            or args.dropout > 1 or args.epochs <= 0 or not args.init_out_scale
            or not args.beta_init or not args.beta or not args.run_id or "/" in args.run_id):
        parser.error("Invalid A1 run ID, scale, objective or training parameters")
    return args, cf.Objective(**{k: getattr(args, k) for k in asdict(DEFAULTS)})


def main(argv=None):
    args, obj = parse_args(argv)
    if args.mode == "train" and output_dir(args).exists():
        raise FileExistsError(output_dir(args))
    pairs = cf.training_pairs(w.native.read(w.ROOT / "bank_index.json"))
    bank = failure_bank(pairs)
    if args.mode == "check-data":
        report = cf.audit_pairs(pairs)
        folder = w.ROOT / "checkpoints" / args.model / "final"
        report.update(args=vars(args), objective=asdict(obj), adapter_tensors=len(cf.adapter_state(folder)),
                      initial_geometry=cf_encoder_audit.audit_encoder(cf.fresh_encoder(args.seed, args.init_out_scale)),
                      calibration=calibrate(args, pairs, bank))
        print(json.dumps(report, allow_nan=False))
        return
    torch.manual_seed(args.seed)
    engine = cf.W411Replay(args)
    gate = verify(engine, pairs, obj, args, bank)
    print(json.dumps(gate, allow_nan=False), flush=True)
    if args.mode == "train":
        train(engine, pairs, obj, args, gate, bank)


if __name__ == "__main__":
    main()
