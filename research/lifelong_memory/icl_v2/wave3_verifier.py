"""Wave 3.1: Experience-Trained Before+After Outcome Verifier on Ora-BF16 (5-Fold Parallel CV).

Evaluates two zero-leakage architectures using the 180 saved Support episodes (seeds 1000..1019)
strictly on HARD final frames (never inflating validation metrics with easy initial frames):
  - 3.1a (hidden-probe): Frozen Ora-BF16 Layer-31 last-token hidden state h in R^4096 over
    [final-0, final-1, final-2, initial-0, task_prompt] + 5-fold L2-logistic regression.
  - 3.1b (lora-cv): Adapter-Switched Full-Attention Verifier LoRA (r=16 on the 8 full_attention
    layers q/k/v/o_proj ONLY; 24 GDN layers, ViT, and FSQ motor head 100% frozen). Trained on
    binary logit (logit_NO - logit_YES) = P(INCOMPLETE | obs_init, obs_final, task).
    All 5 folds train in parallel across GPUs 1, 3, 4, 5, 6 (~5 minutes wall clock!).
  - 3.1c (train-full): Trains the final deployment Verifier LoRA on all 180 Support episodes
    (seeds 1000..1019, strictly disjoint from query seeds 2100..2220) once CV passes Go gate.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter, sleep

import numpy as np

from ..icl import lifelong_runner as native
from ..icl import opening_probe as infra
from .bank import TIERS

V1_ROOT = native.R / "lifelong-icl-v1"
ROOT = native.R / "lifelong-wave3-verifier"
MODULE = "research.lifelong_memory.icl_v2.wave3_verifier"
FOCUS_4 = (
    "hang_mug_on_mug_rack",
    "load_plates_into_dish_rack",
    "sweep_away_paper_scraps_from_table",
    "put_plastic_bottles_in_bin",
)


def verifier_prompt(instruction: str) -> str:
    return (
        f"Task: {instruction}\n"
        "The attached image shows the initial overhead view before execution. "
        "The three robot camera images show the current tabletop state.\n"
        "Compare the current state against the initial view and task goal. "
        "Is the task completely and stably finished with every required object properly placed? "
        "Answer ONLY YES or NO."
    )


def build_manifest() -> list[dict]:
    """Load all 180 Support episodes with deterministic 5-fold seed split (zero seed leakage)."""
    items = []
    for task_id in TIERS:
        for seed in range(1000, 1020):
            src = V1_ROOT / "support" / task_id / f"B0-{seed}.json"
            fdir = V1_ROOT / "frames" / "support" / task_id / f"B0-{seed}"
            if src.exists() and (fdir / "final-0.jpg").exists() and (fdir / "initial-0.jpg").exists():
                row = native.read(src)
                items.append(dict(
                    task_id=task_id,
                    tier=TIERS[task_id],
                    seed=seed,
                    fold=(seed - 1000) % 5,  # 4 seeds per task per fold -> 36 val episodes/fold
                    prompt=row["prompt"],
                    final_success=bool(row["final_success"]),
                    fdir=str(fdir),
                ))
    return items


def prepare_before_after(policy, native_ns, instruction: str, initial_0_jpg: bytes, current_3_jpgs: list[bytes]):
    """Build exact native 4-image PreparedTurn ([current_0,1,2] + attached initial_0) on CUDA."""
    import torch
    from ora.inference.streaming.backend import StreamingChat, StreamingObservation
    from ora.robot.protocol import ChatAttachment, decode_jpeg_rgb

    rgb = tuple(decode_jpeg_rgb(j, shape) for j, shape in zip(current_3_jpgs, native_ns.SHAPES, strict=True))
    obs = StreamingObservation(
        0, 0, 2000.0, rgb, np.empty(0, np.float32), proprioception_enabled=False,
    )
    chat = StreamingChat(
        verifier_prompt(instruction),
        obs,
        ChatAttachment("image", "initial.jpg", initial_0_jpg),
        enable_thinking=False,
    )
    turn = policy.prepare_media(chat, prompt="", token_budget=16384)
    policy.encoder._observation_layouts.clear()
    policy.encoder._positions.clear()
    ids = torch.cat([turn.input_ids, torch.tensor([policy.reply_start_id], dtype=torch.long)])
    pos_last = torch.full((3, 1), int(turn.position_ids.max()) + 1, dtype=torch.long)
    pos = torch.cat([turn.position_ids, pos_last], dim=1)
    return ids, pos, turn.pixel_values, turn.image_grid_thw


def yes_no_token_ids(tok) -> tuple[int, int]:
    yes_ids = tok.encode("YES", add_special_tokens=False)
    no_ids = tok.encode("NO", add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise RuntimeError(f"Expected single-token YES/NO, got {yes_ids}, {no_ids}")
    return int(yes_ids[0]), int(no_ids[0])


def compute_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """y_true=1 means INCOMPLETE/FAIL (positive trigger for <fold>); y_true=0 means COMPLETE/WIN."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return dict(n=len(y), n_fail=int(len(pos)), n_win=int(len(neg)), auroc=None)
    auroc = float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))
    # Thresholds for <=5% FPR, <=10% FPR, and max balanced accuracy
    thrs = sorted(set(s.tolist()) | {float(s.min()) - 1e-4, float(s.max()) + 1e-4, 0.0})
    best_ba = (0.0, 0.0, 0.0, 0.0)
    best_fpr05 = (-1.0, 0.0, 1.0)
    best_fpr10 = (-1.0, 0.0, 1.0)
    for thr in thrs:
        tpr = float(np.mean(pos >= thr))
        fpr = float(np.mean(neg >= thr))
        ba = 0.5 * (tpr + 1.0 - fpr)
        if ba > best_ba[0]:
            best_ba = (ba, thr, tpr, fpr)
        if fpr <= 0.05 + 1e-9 and tpr > best_fpr05[0]:
            best_fpr05 = (tpr, thr, fpr)
        if fpr <= 0.10 + 1e-9 and tpr > best_fpr10[0]:
            best_fpr10 = (tpr, thr, fpr)
    tpr0 = float(np.mean(pos >= 0.0))
    fpr0 = float(np.mean(neg >= 0.0))
    return dict(
        n=len(y), n_fail=int(len(pos)), n_win=int(len(neg)),
        auroc=round(auroc, 4),
        at_0=dict(tpr=round(100 * tpr0, 1), fpr=round(100 * fpr0, 1), ba=round(50 * (tpr0 + 1 - fpr0), 1)),
        at_fpr05=dict(tpr=round(100 * max(0.0, best_fpr05[0]), 1), fpr=round(100 * best_fpr05[2], 1), thr=round(best_fpr05[1], 4)),
        at_fpr10=dict(tpr=round(100 * max(0.0, best_fpr10[0]), 1), fpr=round(100 * best_fpr10[2], 1), thr=round(best_fpr10[1], 4)),
        best_ba=dict(ba=round(100 * best_ba[0], 1), tpr=round(100 * best_ba[2], 1), fpr=round(100 * best_ba[3], 1), thr=round(best_ba[1], 4)),
    )


# ==================== 3.1a: FROZEN LAYER-31 HIDDEN-STATE LINEAR PROBE ====================

def run_hidden_shard(gpu_idx: int, total_gpus: int):
    import torch
    from ..icl.cot_injector import FrozenOra

    items = build_manifest()
    shard = [it for i, it in enumerate(items) if i % total_gpus == gpu_idx]
    out_dir = ROOT / "hidden_feats"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [it for it in shard if not (out_dir / f"{it['task_id']}-{it['seed']}.npz").exists()]
    native.log(f"hidden-shard {gpu_idx}/{total_gpus}: {len(todo)} of {len(shard)}")
    if not todo:
        return

    ora = FrozenOra(native.MODEL)
    model, policy = ora.backend.engine, ora.backend.policy
    yes_id, no_id = yes_no_token_ids(policy.tokenizer)
    try:
        for k, it in enumerate(todo, 1):
            fdir = Path(it["fdir"])
            init_imgs = [(fdir / f"initial-{i}.jpg").read_bytes() for i in range(3)]
            fin_imgs = [(fdir / f"final-{i}.jpg").read_bytes() for i in range(3)]
            vecs, diffs = {}, {}
            with torch.inference_mode():
                for tag, cur_imgs in (("final", fin_imgs), ("initial", init_imgs)):
                    ids, pos, pix, grid = prepare_before_after(policy, ora.native, it["prompt"], init_imgs[0], cur_imgs)
                    out = model(
                        input_ids=ids.unsqueeze(0).to("cuda:0"),
                        position_ids=pos.unsqueeze(1).to("cuda:0"),
                        pixel_values=pix,
                        image_grid_thw=grid.to("cuda:0"),
                        use_cache=False,
                        output_hidden_states=True,
                        logits_to_keep=1,
                        return_dict=True,
                    )
                    h = out.hidden_states[-1][0, -1].float().cpu().numpy()
                    lg = out.logits[0, -1].float()
                    vecs[tag] = h
                    diffs[tag] = float((lg[no_id] - lg[yes_id]).item())
            np.savez_compressed(
                out_dir / f"{it['task_id']}-{it['seed']}.npz",
                h_final=vecs["final"].astype(np.float16),
                h_initial=vecs["initial"].astype(np.float16),
                zero_shot_diff_final=np.float32(diffs["final"]),
                zero_shot_diff_initial=np.float32(diffs["initial"]),
            )
            torch.cuda.empty_cache()
            if k % 10 == 0 or k == len(todo):
                native.log(f"hidden-shard {gpu_idx}: {k}/{len(todo)}")
    finally:
        ora.shutdown()


def fit_l2_logreg(X: np.ndarray, y: np.ndarray, sample_w: np.ndarray, reg: float = 10.0, steps: int = 300) -> tuple[np.ndarray, float]:
    """Clean pure-numpy L-BFGS/Newton L2-regularized logistic regression (zero sklearn dependency)."""
    n, d = X.shape
    # Standardize columns using training stats outside; here assume already normalized
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    # Mini-stepped Adam-style / Newton-CG via PyTorch LBFGS on CPU (fast & exact!)
    import torch
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    wt = torch.tensor(sample_w, dtype=torch.float32)
    W = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    B = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([W, B], lr=0.5, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = Xt @ W + B
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, reduction="none") * wt).mean()
        loss = loss + 0.5 * (reg / n) * (W @ W)
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach().numpy(), float(B.detach().item())


def evaluate_hidden_probe():
    """Evaluate zero-shot Before+After logit AND 5-fold OOF Layer-31 Linear Probe strictly on HARD final frames."""
    items = build_manifest()
    out_dir = ROOT / "hidden_feats"
    X_fin, X_init, y_fin, folds, tasks, zs_diffs = [], [], [], [], [], []
    for it in items:
        pack = np.load(out_dir / f"{it['task_id']}-{it['seed']}.npz")
        X_fin.append(pack["h_final"].astype(np.float32))
        X_init.append(pack["h_initial"].astype(np.float32))
        y_fin.append(int(not it["final_success"]))  # 1 = FAIL/INCOMPLETE, 0 = WIN/COMPLETE
        folds.append(it["fold"])
        tasks.append(it["task_id"])
        zs_diffs.append(float(pack["zero_shot_diff_final"]))
    X_fin = np.stack(X_fin)
    X_init = np.stack(X_init)
    y_fin = np.array(y_fin)
    folds = np.array(folds)
    zs_diffs = np.array(zs_diffs)

    # Also build task one-hot so the linear head can have per-task bias if helpful
    task_list = list(TIERS.keys())
    t_oh = np.zeros((len(items), len(task_list)), dtype=np.float32)
    for i, t in enumerate(tasks):
        t_oh[i, task_list.index(t)] = 1.0

    results = dict(zero_shot_before_after=dict(
        ALL=compute_metrics(y_fin, zs_diffs),
        FOCUS_4=compute_metrics(y_fin[[t in FOCUS_4 for t in tasks]], zs_diffs[[t in FOCUS_4 for t in tasks]]),
    ))

    for reg in (1.0, 10.0, 50.0):
        oof = np.zeros(len(items), dtype=np.float64)
        for f in range(5):
            tr = folds != f
            va = folds == f
            # Standardize using train fold ONLY (zero leakage)
            mu = X_fin[tr].mean(axis=0, keepdims=True)
            sd = X_fin[tr].std(axis=0, keepdims=True) + 1e-5
            Xf_tr = np.concatenate([(X_fin[tr] - mu) / sd, t_oh[tr]], axis=1)
            Xi_tr = np.concatenate([(X_init[tr] - mu) / sd, t_oh[tr]], axis=1)
            Xtr = np.concatenate([Xf_tr, Xi_tr], axis=0)
            ytr = np.concatenate([y_fin[tr], np.ones(tr.sum(), dtype=np.int32)], axis=0)
            # Class-balanced weights on hard final frames + 0.25 weight on easy initial negatives
            pos_ratio = y_fin[tr].mean()
            w_fin = np.where(y_fin[tr] == 1, 0.5 / max(pos_ratio, 0.05), 0.5 / max(1 - pos_ratio, 0.05))
            w_init = np.full(tr.sum(), 0.25, dtype=np.float64)
            sw = np.concatenate([w_fin, w_init], axis=0)
            W, B = fit_l2_logreg(Xtr, ytr, sw, reg=reg)
            Xva = np.concatenate([(X_fin[va] - mu) / sd, t_oh[va]], axis=1)
            oof[va] = Xva @ W + B

        per_task = {}
        for t in FOCUS_4:
            m = np.array([tk == t for tk in tasks])
            per_task[t] = compute_metrics(y_fin[m], oof[m])
        f4 = np.array([tk in FOCUS_4 for tk in tasks])
        results[f"linear_probe_reg{reg:g}"] = dict(
            ALL=compute_metrics(y_fin, oof),
            FOCUS_4=compute_metrics(y_fin[f4], oof[f4]),
            per_task=per_task,
        )
        # Save best OOF predictions for inspection
        if reg == 10.0:
            native.write(ROOT / "hidden_probe_oof_reg10.json", [
                dict(task_id=items[i]["task_id"], seed=items[i]["seed"], fold=int(folds[i]),
                     final_success=items[i]["final_success"], score=round(float(oof[i]), 4),
                     zs_diff=round(float(zs_diffs[i]), 4))
                for i in range(len(items))
            ])

    native.write(ROOT / "hidden_probe_summary.json", results)
    native.log("HIDDEN_PROBE_SUMMARY:", json.dumps(results, ensure_ascii=False))


# ==================== 3.1b: ADAPTER-SWITCHED FULL-ATTENTION VERIFIER LoRA ====================

def train_lora_fold(fold_id: int, epochs: int = 4, lr: float = 1e-4, full_train: bool = False):
    """Train Full-Attention Verifier LoRA on 1 fold (or all 180 Support episodes if full_train=True)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from ..icl.cot_injector import FrozenOra

    torch.manual_seed(2026 + fold_id)
    random.seed(2026 + fold_id)
    items = build_manifest()
    if full_train:
        train_items = items
        val_items = []
        tag = "full_support"
    else:
        train_items = [it for it in items if it["fold"] != fold_id]
        val_items = [it for it in items if it["fold"] == fold_id]
        tag = f"fold_{fold_id}"

    native.log(f"LoRA {tag}: train_eps={len(train_items)}, val_eps={len(val_items)}, epochs={epochs}, lr={lr}")
    t0 = perf_counter()
    ora = FrozenOra(native.MODEL)
    policy = ora.backend.policy
    yes_id, no_id = yes_no_token_ids(policy.tokenizer)

    # Pre-cache all prepared inputs on CPU once (super fast training epochs!)
    def make_sample(it: dict, use_final: bool, weight: float):
        fdir = Path(it["fdir"])
        init0 = (fdir / "initial-0.jpg").read_bytes()
        cur = [(fdir / f"{'final' if use_final else 'initial'}-{i}.jpg").read_bytes() for i in range(3)]
        ids, pos, pix, grid = prepare_before_after(policy, ora.native, it["prompt"], init0, cur)
        label = float(not it["final_success"]) if use_final else 1.0  # 1.0 = INCOMPLETE/FAIL
        return dict(
            task_id=it["task_id"], seed=it["seed"], use_final=use_final,
            label=label, weight=weight,
            ids=ids.cpu(), pos=pos.cpu(), pix=pix.cpu(), grid=grid.cpu(),
        )

    pos_rate = sum(not it["final_success"] for it in train_items) / max(1, len(train_items))
    w_pos = 0.5 / max(pos_rate, 0.05)
    w_neg = 0.5 / max(1.0 - pos_rate, 0.05)

    train_samples = []
    for it in train_items:
        w_hard = w_pos if (not it["final_success"]) else w_neg
        train_samples.append(make_sample(it, use_final=True, weight=w_hard))
        # Include 50% of initial-as-incomplete pairs with modest weight (0.25) so model learns before==after -> incomplete
        if (it["seed"] % 2 == 0):
            train_samples.append(make_sample(it, use_final=False, weight=0.25))
    val_samples = [make_sample(it, use_final=True, weight=1.0) for it in val_items]
    native.log(f"LoRA {tag}: cached {len(train_samples)} train + {len(val_samples)} val samples in {perf_counter()-t0:.1f}s")

    # Configure PEFT LoRA strictly on the 8 Full-Attention layers (q/k/v/o_proj only exist on full_attn!)
    base = ora.backend.engine
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    native.log(f"LoRA {tag}: trainable={trainable:,} / {total_p:,} ({100*trainable/total_p:.3f}%)")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    grad_accum = 4
    total_steps = max(1, math.ceil(len(train_samples) / grad_accum) * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    epoch_preds = {}
    try:
        for ep in range(1, epochs + 1):
            model.train()
            random.shuffle(train_samples)
            opt.zero_grad()
            losses = []
            for step_i, smp in enumerate(train_samples, 1):
                out = model(
                    input_ids=smp["ids"].unsqueeze(0).to("cuda:0"),
                    position_ids=smp["pos"].unsqueeze(1).to("cuda:0"),
                    pixel_values=smp["pix"].to("cuda:0"),
                    image_grid_thw=smp["grid"].to("cuda:0"),
                    use_cache=False,
                    logits_to_keep=1,
                    return_dict=True,
                )
                lg = out.logits[0, -1].float()
                diff = lg[no_id] - lg[yes_id]  # > 0 predicts INCOMPLETE/FAIL
                target = torch.tensor(smp["label"], device="cuda:0", dtype=torch.float32)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(diff, target) * smp["weight"]
                (loss / grad_accum).backward()
                losses.append(float(loss.item()))
                if step_i % grad_accum == 0 or step_i == len(train_samples):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
            torch.cuda.empty_cache()

            if val_samples:
                model.eval()
                preds = []
                with torch.inference_mode():
                    for smp in val_samples:
                        out = model(
                            input_ids=smp["ids"].unsqueeze(0).to("cuda:0"),
                            position_ids=smp["pos"].unsqueeze(1).to("cuda:0"),
                            pixel_values=smp["pix"].to("cuda:0"),
                            image_grid_thw=smp["grid"].to("cuda:0"),
                            use_cache=False,
                            logits_to_keep=1,
                            return_dict=True,
                        )
                        lg = out.logits[0, -1].float()
                        score = float((lg[no_id] - lg[yes_id]).item())
                        preds.append(dict(
                            task_id=smp["task_id"], seed=smp["seed"], fold=fold_id,
                            final_success=(smp["label"] == 0.0), score=round(score, 4),
                        ))
                m = compute_metrics(
                    np.array([int(not p["final_success"]) for p in preds]),
                    np.array([p["score"] for p in preds]),
                )
                epoch_preds[str(ep)] = preds
                native.log(f"LoRA {tag} ep={ep}/{epochs} loss={np.mean(losses):.4f} val_auroc={m['auroc']} val_ba0={m['at_0']['ba']} val_fpr0={m['at_0']['fpr']} ({perf_counter()-t0:.0f}s)")
            else:
                native.log(f"LoRA {tag} ep={ep}/{epochs} loss={np.mean(losses):.4f} ({perf_counter()-t0:.0f}s)")

        if full_train:
            save_dir = ROOT / "adapter_full_support"
            model.save_pretrained(str(save_dir))
            native.write(save_dir / "train_meta.json", dict(
                epochs=epochs, lr=lr, n_support_eps=len(train_items),
                trainable_params=trainable, elapsed_s=round(perf_counter() - t0, 1),
            ))
            native.log(f"Saved full-support Verifier LoRA to {save_dir}")
        else:
            native.write(ROOT / "lora_cv" / f"fold_{fold_id}.json", dict(
                fold=fold_id, epochs=epochs, lr=lr, trainable_params=trainable,
                elapsed_s=round(perf_counter() - t0, 1), epoch_preds=epoch_preds,
            ))
    finally:
        ora.shutdown()


def summarize_lora_cv():
    fold_files = [native.read(ROOT / "lora_cv" / f"fold_{f}.json") for f in range(5)]
    summary = {}
    epochs = sorted(fold_files[0]["epoch_preds"].keys(), key=int)
    for ep in epochs:
        all_p = [p for ff in fold_files for p in ff["epoch_preds"][ep]]
        y = np.array([int(not p["final_success"]) for p in all_p])
        s = np.array([p["score"] for p in all_p])
        f4 = np.array([p["task_id"] in FOCUS_4 for p in all_p])
        per_task = {}
        for t in FOCUS_4:
            m = np.array([p["task_id"] == t for p in all_p])
            per_task[t] = compute_metrics(y[m], s[m])
        summary[f"epoch_{ep}"] = dict(
            ALL=compute_metrics(y, s),
            FOCUS_4=compute_metrics(y[f4], s[f4]),
            per_task=per_task,
        )
    native.write(ROOT / "lora_cv_summary.json", summary)
    native.log("LORA_CV_SUMMARY:", json.dumps(summary, ensure_ascii=False))


def launch_5gpu(mode_fn: str, extra_per_gpu: list[list[str]]):
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    run_card = native.R / "followup-01" / "run_card.py"
    procs = []
    for idx, gpu in enumerate(native.GPUS):
        log_path = ROOT / "logs" / f"{mode_fn}-gpu{gpu}.log"
        cmd = [
            sys.executable, str(run_card), str(gpu),
            str(native.NATIVE), "-Bu", "-m", MODULE, mode_fn, *extra_per_gpu[idx],
        ]
        env = dict(
            os.environ,
            PYTHONPATH=str(native.REPO),
            PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        )
        f = log_path.open("w")
        procs.append((gpu, subprocess.Popen(cmd, cwd=str(native.R), env=env, stdout=f, stderr=subprocess.STDOUT), f))
    exits = {}
    for gpu, proc, f in procs:
        exits[gpu] = proc.wait()
        f.close()
    for _ in range(120):
        st = infra.gpu_status()
        if all(st.get(g) == 79872 for g in native.GPUS):
            break
        sleep(1)
    native.log(f"GPU status after {mode_fn}:", infra.gpu_status())
    if any(code != 0 for code in exits.values()):
        raise RuntimeError(f"{mode_fn} failed: {exits}")


if __name__ == "__main__":
    native.ROOT = ROOT
    infra.ROOT = ROOT
    infra.MODULE = MODULE
    mode, *args = sys.argv[1:]
    if mode == "hidden-probe":
        launch_5gpu("hidden-shard", [[str(i), str(len(native.GPUS))] for i in range(len(native.GPUS))])
        evaluate_hidden_probe()
    elif mode == "hidden-shard":
        run_hidden_shard(int(args[0]), int(args[1]))
    elif mode == "lora-cv":
        epochs = int(args[0]) if args else 4
        lr = float(args[1]) if len(args) > 1 else 1e-4
        launch_5gpu("lora-fold", [[str(i), str(epochs), str(lr)] for i in range(5)])
        summarize_lora_cv()
    elif mode == "lora-fold":
        train_lora_fold(int(args[0]), epochs=int(args[1]), lr=float(args[2]), full_train=False)
    elif mode == "train-full":
        epochs = int(args[0]) if args else 4
        lr = float(args[1]) if len(args) > 1 else 1e-4
        # Run on GPU 1 via run_card.py
        (ROOT / "logs").mkdir(parents=True, exist_ok=True)
        run_card = native.R / "followup-01" / "run_card.py"
        cmd = [
            sys.executable, str(run_card), str(native.GPUS[0]),
            str(native.NATIVE), "-Bu", "-m", MODULE, "train-full-worker", str(epochs), str(lr),
        ]
        env = dict(
            os.environ, PYTHONPATH=str(native.REPO), PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        )
        subprocess.run(cmd, cwd=str(native.R), env=env, check=True)
        for _ in range(120):
            st = infra.gpu_status()
            if all(st.get(g) == 79872 for g in native.GPUS):
                break
            sleep(1)
        native.log("GPU status after train-full:", infra.gpu_status())
    elif mode == "train-full-worker":
        train_lora_fold(0, epochs=int(args[0]), lr=float(args[1]), full_train=True)
    else:
        raise ValueError(mode)
