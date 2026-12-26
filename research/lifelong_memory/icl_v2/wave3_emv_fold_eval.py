"""Wave 3.2 Closed-Loop Benchmark: Experience-Memory Verifier + Gated Mid-Episode <fold> (EMV-Fold).

Single frozen Ora-BF16 backbone (zero motor weight updates, zero t=0 opening perturbation tax)
paired with a 16 KB Support-trained Layer-31 Linear Completion Verifier (W in R^4096, reg=50,
zero task-ID input, OOF-calibrated 5% FPR threshold tau=+0.821).

4-Arm Causal Matrix across 3 tasks x 20 unseen seeds (2200..2212, 2214..2220) = 240 episodes:
  - E0:      Native Frozen Ora (zero intervention; bit-for-bit B0)
  - E_blind: Blind Idle-Triggered <fold> (tau=-inf; proves GDN=0 start-state prior harms wins)
  - E1:      EMV-Fold (16 KB Experience-Memory Verifier gates bare <fold> recovery, max 2 folds)
  - E2:      EMV-Fold + Active Experience (same gate + Top-1 V2.1 Failure Card retrieved from live RGB)
"""
from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import json
from multiprocessing.connection import Connection, Pipe, wait
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, perf_counter, sleep

import numpy as np

from ..icl import lifelong_runner as native
from ..icl import opening_probe as infra
from ..icl.opening_probe_spec import opening_metrics
from .audit_v2 import block_bootstrap_ci, exact_sign_flip_p
from .bank import ExperienceBank
from .retriever import make_key, retrieve
from .wave3_verifier import (
    ROOT as VER_ROOT,
    build_manifest,
    fit_l2_logreg,
    prepare_before_after,
)

V21_ROOT = native.R / "lifelong-icl-v2_1"
ROOT = native.R / "lifelong-wave3-emv-fold"
HEAD_PATH = VER_ROOT / "emv_linear_head_reg50.npz"
MODULE = "research.lifelong_memory.icl_v2.wave3_emv_fold_eval"

TASKS = (
    "hang_mug_on_mug_rack",         # Tier 1: B0 ~25%, 87% silent-idle fails, OOF AUROC 0.978 (92% TPR @ 0% FPR)
    "turn_mug_right_side_up",       # Tier 3/Med: silent-idle fails, OOF AUROC 0.917 (50% TPR @ 0% FPR)
    "put_plastic_bottles_in_bin",   # Tier 3: B0 ~90%, safety / non-inferiority stress test (0% OOF FPR)
)
SEEDS = tuple(s for s in range(2200, 2221) if s != 2213)
ARMS = ("E0", "E_blind", "E1", "E2")

# Strictly Support-OOF calibrated global 5% FPR threshold (from Wave 3.1a 5-fold CV, reg=50, no task_oh)
OOF_THRESHOLD = 0.821
IDLE_WINDOW = 20          # ~3.3 s of stillness
IDLE_PATH_M = 0.03        # combined L+R arm travel < 3 cm over 20 chunks
MIN_CHECK_CHUNK = 50
MAX_FOLD_CHUNK = 710
CHECK_COOLDOWN = 70
MAX_FOLDS = 2
HARD_TIMEOUT = 8 * 3600
EPISODE_TIMEOUT = 3600


def configure():
    native.ROOT = ROOT
    infra.ROOT = ROOT
    infra.MODULE = MODULE
    infra.Station = native.Station


def destination(row: dict) -> Path:
    return ROOT / "eval" / row["task_id"] / f"{row['arm']}-{row['seed']}.json"


def fit_and_save_head():
    """Fit universal 4096->1 linear verifier head strictly on Support 1000..1019 (zero query leakage)."""
    items = build_manifest()
    out_dir = VER_ROOT / "hidden_feats"
    Xf = np.stack([np.load(out_dir / f"{it['task_id']}-{it['seed']}.npz")["h_final"].astype(np.float32) for it in items])
    Xi = np.stack([np.load(out_dir / f"{it['task_id']}-{it['seed']}.npz")["h_initial"].astype(np.float32) for it in items])
    y = np.array([int(not it["final_success"]) for it in items])

    mu = Xf.mean(axis=0, keepdims=True)
    sd = Xf.std(axis=0, keepdims=True) + 1e-5
    A_tr = (Xf - mu) / sd
    B_tr = (Xi - mu) / sd
    Xtr = np.concatenate([A_tr, B_tr], axis=0)
    ytr = np.concatenate([y, np.ones(len(y), dtype=np.int32)], axis=0)
    pr = y.mean()
    w_fin = np.where(y == 1, 0.5 / max(pr, 0.05), 0.5 / max(1.0 - pr, 0.05))
    sw = np.concatenate([w_fin, np.full(len(y), 0.25)], axis=0)
    W, B = fit_l2_logreg(Xtr, ytr, sw, reg=50.0)
    HEAD_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(HEAD_PATH, W=W.astype(np.float32), b=np.float32(B), mu=mu.astype(np.float32), sd=sd.astype(np.float32), threshold=np.float32(OOF_THRESHOLD))
    native.log(f"Saved 16 KB EMV linear head to {HEAD_PATH} (n_support={len(items)}, thr={OOF_THRESHOLD}, ||W||={float(np.linalg.norm(W)):.3f})")


def load_head() -> dict:
    pack = np.load(HEAD_PATH)
    return dict(
        W=pack["W"].astype(np.float32),
        b=float(pack["b"]),
        mu=pack["mu"].astype(np.float32).reshape(-1),
        sd=pack["sd"].astype(np.float32).reshape(-1),
        threshold=float(pack["threshold"]),
    )


def score_current_state(ora, head: dict, instruction: str, initial_0_jpg: bytes, current_3_jpgs: list[bytes]) -> float:
    """Stateless 40ms frozen Layer-31 forward pass (does NOT touch live GDN/KV session)."""
    import torch

    model, policy = ora.backend.engine, ora.backend.policy
    with torch.inference_mode():
        ids, pos, pix, grid = prepare_before_after(policy, ora.native, instruction, initial_0_jpg, current_3_jpgs)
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
    z = (h - head["mu"]) / head["sd"]
    return float(z @ head["W"] + head["b"])


def is_robot_idle(states: list[list[float]]) -> bool:
    """Pure proprioception check: both arms < IDLE_PATH_M travel & 0 gripper flips over last IDLE_WINDOW chunks."""
    if len(states) < IDLE_WINDOW + 1:
        return False
    w = np.asarray(states[-(IDLE_WINDOW + 1):], dtype=np.float32).reshape(-1, 2, 10)
    path = float(np.linalg.norm(np.diff(w[:, :, :3], axis=0), axis=2).sum())
    closed = w[:, :, 9] >= 0.5
    flips = int((closed[:-1] != closed[1:]).sum())
    return path < IDLE_PATH_M and flips == 0


def build_design(sha: str) -> list[dict]:
    rows = []
    for task in TASKS:
        for seed in SEEDS:
            order = ARMS[seed % len(ARMS):] + ARMS[:seed % len(ARMS)]
            for arm in order:
                rows.append(dict(task_id=task, seed=seed, arm=arm, sha=sha, split="eval"))
    return rows


async def interact_emv(ora, wire, head: dict, spec: dict, prompt: str, frame: dict):
    tok = ora.backend.policy.tokenizer
    task, arm = spec["task_id"], spec["arm"]
    initial = dict(
        initial_state=frame["state"],
        initial_image_sha256=[hashlib.sha256(x).hexdigest() for x in frame["images"]],
    )
    initial_0_jpg = frame["images"][0]

    # Pre-load task Support bank for E2 active mid-episode retrieval
    # (hang_mug Tier 1 has 13 failure cards; turn_mug/put_bottles Tier 3 have 12/19 verified success cards)
    exp_bank = None
    if arm == "E2":
        bpath = V21_ROOT / "banks" / "support" / f"{task}.jsonl"
        if bpath.exists():
            fb = ExperienceBank(task, bpath)
            if fb.cards:
                exp_bank = fb

    # EVERY arm starts 100% identically to native B0 (zero t=0 opening perturbation tax!)
    opened = await ora.open_motor(prompt, "", "think")
    all_fresh = bool(opened["fresh"])
    all_released = True
    first_opening_metrics = None
    segment_openings = []
    fold_events = []
    verifier_checks = []
    folds = 0
    last_check_chunk = 0
    chunk_idx = 0
    update, changes, states, limit = None, 0, [], False
    total_thoughts, total_r_tokens = 0, 0
    final_think = ""
    peak_gib = 0.0

    def harvest_session_thoughts(session_hf):
        nonlocal first_opening_metrics, total_thoughts, total_r_tokens, final_think
        om = opening_metrics(session_hf.trace, tok, session_hf.protocol.stop_token_id)
        if first_opening_metrics is None:
            first_opening_metrics = om
        segment_openings.append(dict(
            segment=len(segment_openings),
            opening_text=om.get("opening_text", ""),
            opening_tokens=om.get("opening_tokens", 0),
        ))
        for turn in session_hf.trace:
            if turn.get("prefill") or turn["kind"] == "action":
                continue
            ids = [i for i in turn["ids"][1:] if i not in (session_hf.protocol.stop_token_id, session_hf.protocol.done_token_id)]
            if ids:
                txt = tok.decode(ids, skip_special_tokens=True).strip()
                total_thoughts += 1
                total_r_tokens += len(ids)
                final_think = txt

    async def do_fold(cur_frame: dict, reason: str, v_score: float | None):
        nonlocal folds, last_check_chunk, all_fresh, all_released, peak_gib
        harvest_session_thoughts(ora.stream.session)
        ended_mid = await ora.close_episode()
        all_released &= bool(ended_mid["released"])
        peak_gib = max(peak_gib, float(ended_mid["peak_allocated_gib"]))
        ora.native.torch.cuda.empty_cache()

        suffix, hit_ids, top1 = "", [], None
        if arm == "E2" and exp_bank is not None:
            key = make_key(ora, prompt, cur_frame["images"])
            ora.backend.policy.encoder._observation_layouts.clear()
            ora.backend.policy.encoder._positions.clear()
            hit = retrieve(exp_bank, key, tok, "B3_always", seed=spec["seed"] + folds, top_k=1, use_mmr=False)
            suffix, hit_ids, top1 = hit.suffix, hit.ids, hit.top1_score

        fold_prompt = prompt + suffix if suffix else prompt
        op_new = await ora.open_motor(fold_prompt, "", "think")
        all_fresh &= bool(op_new["fresh"])
        folds += 1
        last_check_chunk = chunk_idx
        fold_events.append(dict(
            fold_num=folds, chunk=chunk_idx, reason=reason,
            verifier_score=round(v_score, 4) if v_score is not None else None,
            hit_ids=hit_ids, top1_score=top1,
        ))

    try:
        while True:
            chunk_idx += 1
            states.append(frame["state"])

            # Check for silent-idle BEFORE stepping (zero t=0 tax; triggers only after chunk >= 50)
            if (
                arm != "E0"
                and folds < MAX_FOLDS
                and MIN_CHECK_CHUNK <= chunk_idx <= MAX_FOLD_CHUNK
                and (chunk_idx - last_check_chunk) >= CHECK_COOLDOWN
                and is_robot_idle(states)
            ):
                last_check_chunk = chunk_idx
                if arm == "E_blind":
                    v_score, trig = None, True
                else:
                    v_score = score_current_state(ora, head, prompt, initial_0_jpg, frame["images"])
                    trig = v_score >= head["threshold"]
                verifier_checks.append(dict(
                    chunk=chunk_idx, trigger_source="idle",
                    score=round(v_score, 4) if v_score is not None else None,
                    triggered=trig,
                ))
                if trig:
                    await do_fold(frame, "idle", v_score)

            try:
                if update:
                    await ora.relay(update, frame)
                    changes += 1
                answer = await ora.step(**frame)
                actions = answer["actions"]
            except RuntimeError as exc:
                if "context budget exhausted" not in str(exc):
                    raise
                actions, limit = None, True

            # Also intercept premature <done> if arm != E0 and verifier says INCOMPLETE!
            if (
                actions is None
                and not limit
                and arm != "E0"
                and folds < MAX_FOLDS
                and chunk_idx <= MAX_FOLD_CHUNK
            ):
                if arm == "E_blind":
                    v_score, trig = None, True
                else:
                    v_score = score_current_state(ora, head, prompt, initial_0_jpg, frame["images"])
                    trig = v_score >= head["threshold"]
                verifier_checks.append(dict(
                    chunk=chunk_idx, trigger_source="early_done",
                    score=round(v_score, 4) if v_score is not None else None,
                    triggered=trig,
                ))
                if trig:
                    await do_fold(frame, "early_done", v_score)
                    answer = await ora.step(**frame)
                    actions = answer["actions"]

            wire.send((actions, limit))
            reply = infra.receive(wire, EPISODE_TIMEOUT)
            if "outcome" in reply:
                break
            frame, update = reply["frame"], reply["update"]
    finally:
        if ora.stream is not None:
            harvest_session_thoughts(ora.stream.session)
            ended = await ora.close_episode()
            all_released &= bool(ended["released"])
            peak_gib = max(peak_gib, float(ended["peak_allocated_gib"]))

    stats = native.motion(states + [reply["last"]["state"]])
    result = dict(
        **initial,
        prompt=prompt,
        **(first_opening_metrics or {}),
        threshold=head["threshold"] if arm in ("E1", "E2") else None,
        n_checks=len(verifier_checks),
        n_folds=folds,
        verifier_checks=verifier_checks,
        fold_events=fold_events,
        segment_openings=segment_openings,
        prompt_updates=changes,
        reasoning_turns=total_thoughts,
        reasoning_tokens=total_r_tokens,
        final_think=final_think,
        done=ora.done,
        reset=all_fresh and all_released,
        kv_layers=opened["kv_layers"],
        gdn_layers=opened["gdn_layers"],
        peak_gib=peak_gib,
        motion=stats,
        regrasp_count=sum(stats["closes"]),
    )
    wire.send(result)
    ora.native.torch.cuda.empty_cache()


async def emv_policy(fd: int):
    from ..icl.cot_injector import FrozenOra

    head = load_head()
    ora = FrozenOra(native.MODEL)
    try:
        with Connection(fd) as wire:
            wire.send(dict(ready=True))
            while job := infra.receive(wire, HARD_TIMEOUT):
                await interact_emv(ora, wire, head, **job)
    finally:
        ora.shutdown()


def emv_lane(fd: int):
    with Connection(fd) as ctl, infra.policy_worker() as (wire, ready):
        world = infra.make_station()
        try:
            ctl.send(ready)
            while spec := infra.receive(ctl, HARD_TIMEOUT):
                native.log("start", spec["task_id"], spec["arm"], spec["seed"])
                ctl.send(world.trial(wire, spec))
        finally:
            world.station.close()


@contextmanager
def emv_pool(deadline: float):
    env = dict(
        os.environ,
        PYTHONPATH=f"{native.SIM}/layout:{native.SIM}/abc-rigor:{native.REPO}",
        ORA_RUNTIME=str(native.R),
        ORA_REPO=str(native.REPO),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        ABC_PREFETCH="0",
        ABC_MJB_CACHE="0",
        ABC_SIM_CACHE_DIR=str(ROOT / "cache"),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="2",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    wires, jobs = [], []
    try:
        for gpu in native.GPUS:
            parents, children = zip(*(Pipe() for _ in range(3)))
            wires.extend(parents)
            fds = tuple(c.fileno() for c in children)
            with (ROOT / "logs" / f"emv-gpu{gpu}.log").open("ab") as out:
                jobs.append(subprocess.Popen(
                    ["python3", "followup-01/run_card.py", str(gpu), str(native.STATION),
                     "-Bu", "-m", MODULE, "card", *map(str, fds)],
                    cwd=native.R, env=env, pass_fds=fds, stdout=out,
                    stderr=subprocess.STDOUT, start_new_session=True,
                ))
            for child in children:
                child.close()
        ready = [infra.receive(w, max(1, deadline - monotonic())) for w in wires]
        if any(not isinstance(r, dict) or not r.get("ready") for r in ready):
            raise RuntimeError(f"Worker ready check failed: {ready}")
        yield wires, jobs
    finally:
        for w in wires:
            try:
                w.send(None)
            except (BrokenPipeError, OSError):
                pass
            w.close()
        for p in jobs:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
        native.log("card exits", [p.returncode for p in jobs])


def run_eval(sha: str):
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    if not HEAD_PATH.exists():
        fit_and_save_head()
    with (ROOT / "eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = build_design(sha)
        native.write(ROOT / "eval_manifest.json", dict(
            sha=sha, tasks=list(TASKS), seeds=list(SEEDS), arms=list(ARMS),
            threshold=OOF_THRESHOLD, max_folds=MAX_FOLDS, idle_window=IDLE_WINDOW,
            idle_path_m=IDLE_PATH_M, total=len(rows),
        ))
        remaining = [r for r in rows if not (destination(r).exists() and native.read(destination(r)).get("reset"))]
        native.log(f"Wave3 EMV-Fold eval: remaining {len(remaining)} of {len(rows)} (thr={OOF_THRESHOLD}, max_folds={MAX_FOLDS})")
        start = monotonic()
        try:
            if remaining:
                with emv_pool(start + 1800) as (wires, jobs):
                    queue, busy, free = deque(remaining), {}, list(wires)
                    while queue or busy:
                        now = monotonic()
                        if now - start > HARD_TIMEOUT or any(now - t > EPISODE_TIMEOUT for _, t in busy.values()):
                            raise TimeoutError("Wave3 EMV-Fold eval timeout")
                        if any(p.poll() is not None for p in jobs):
                            raise RuntimeError("GPU worker exited unexpectedly")
                        while free and queue:
                            w = free.pop()
                            spec = queue.popleft()
                            busy[w] = (spec, monotonic())
                            w.send(spec)
                        for w in wait(busy, timeout=5):
                            row = infra.receive(w, 1)
                            spec, _ = busy.pop(w)
                            if not row.get("reset"):
                                raise RuntimeError(f"Reset failed for {spec}")
                            native.write(destination(row), row)
                            free.append(w)
                            done_cnt = len(rows) - len(queue) - len(busy)
                            native.log(
                                f"complete {done_cnt}/{len(rows)} {row['task_id']} {row['arm']} {row['seed']} "
                                f"win={row['final_success']} ever={row['ever_success']} fsc={row['first_success_chunk']} "
                                f"checks={row['n_checks']} folds={row['n_folds']} wall={row['wall_s']:.1f}s"
                            )
        finally:
            for _ in range(120):
                st = infra.gpu_status()
                if all(st.get(g) == 79872 for g in native.GPUS):
                    break
                sleep(1)
            native.log("GPU status after Wave3 EMV-Fold eval:", infra.gpu_status())
    run_audit(ROOT, ROOT / "evidence")


def run_audit(root: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    by = defaultdict(lambda: defaultdict(dict))
    files = sorted((root / "eval").glob("*/*.json"))
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        by[d["task_id"]][d["arm"]][int(d["seed"])] = d

    summary_rows, contrast_rows = [], []
    contrasts = [("E1", "E0"), ("E2", "E0"), ("E_blind", "E0"), ("E1", "E_blind"), ("E2", "E_blind"), ("E2", "E1")]
    tasks = [t for t in TASKS if all(a in by[t] for a in ARMS)]
    for t in tasks:
        common = sorted(set.intersection(*(set(by[t][a].keys()) for a in ARMS)))
        for a in ARMS:
            ds = [by[t][a][s] for s in common]
            n = len(ds)
            wins = sum(bool(d["final_success"]) for d in ds)
            evers = sum(bool(d["ever_success"]) for d in ds)
            fscs = [d["first_success_chunk"] for d in ds if d.get("first_success_chunk") is not None]
            summary_rows.append(dict(
                task_id=t, arm=a, n=n, wins=wins, win_rate=round(100 * wins / n, 2) if n else 0.0,
                evers=evers, ever_rate=round(100 * evers / n, 2) if n else 0.0,
                mean_checks=round(float(np.mean([d.get("n_checks", 0) for d in ds])), 2) if ds else 0.0,
                mean_folds=round(float(np.mean([d.get("n_folds", 0) for d in ds])), 2) if ds else 0.0,
                folded_eps=sum(1 for d in ds if d.get("n_folds", 0) > 0),
                mean_fsc=round(float(np.mean(fscs)), 1) if fscs else None,
            ))
        for trt, ctl in contrasts:
            diffs = [100.0 * (int(by[t][trt][s]["final_success"]) - int(by[t][ctl][s]["final_success"])) for s in common]
            ci = block_bootstrap_ci(diffs)
            contrast_rows.append(dict(
                scope=t, contrast=f"{trt}-{ctl}", n=len(common),
                rescues=sum(1 for x in diffs if x > 0), regressions=sum(1 for x in diffs if x < 0),
                delta_pp=round(float(np.mean(diffs)), 2) if diffs else 0.0,
                ci_lo=ci[0], ci_hi=ci[1], p_sign_flip=exact_sign_flip_p(diffs),
            ))

    if tasks:
        all_seeds = sorted(set.intersection(*(set.intersection(*(set(by[t][a].keys()) for a in ARMS)) for t in tasks)))
        if all_seeds:
            for trt, ctl in contrasts:
                col, resc, regr = [], 0, 0
                for s in all_seeds:
                    sd = []
                    for t in tasks:
                        d_pp = 100.0 * (int(by[t][trt][s]["final_success"]) - int(by[t][ctl][s]["final_success"]))
                        sd.append(d_pp)
                        if d_pp > 0: resc += 1
                        elif d_pp < 0: regr += 1
                    col.append(float(np.mean(sd)))
                ci = block_bootstrap_ci(col)
                contrast_rows.append(dict(
                    scope="ALL", contrast=f"{trt}-{ctl}", n=len(all_seeds) * len(tasks),
                    rescues=resc, regressions=regr, delta_pp=round(float(np.mean(col)), 2),
                    ci_lo=ci[0], ci_hi=ci[1], p_sign_flip=exact_sign_flip_p(col),
                ))

    for name, rows in [("summary.csv", summary_rows), ("contrasts.csv", contrast_rows)]:
        if rows:
            with (out_dir / name).open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    report = dict(total_files=len(files), summary=summary_rows, contrasts=contrast_rows)
    (out_dir / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    configure()
    mode, *args = sys.argv[1:]
    if mode == "fit-head":
        fit_and_save_head()
    elif mode == "eval":
        run_eval(args[0])
    elif mode == "audit":
        print(json.dumps(run_audit(ROOT, ROOT / "evidence"), indent=2, ensure_ascii=False))
    elif mode == "card":
        infra.card(list(map(int, args)))
    elif mode == "lane":
        emv_lane(int(args[0]))
    elif mode == "policy":
        asyncio.run(emv_policy(int(args[0])))
    else:
        raise ValueError(mode)
