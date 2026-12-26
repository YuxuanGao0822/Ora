"""Wave 2 Closed-Loop Benchmark: ROMA Hybrid Memory Decoupling (EPMD / KV-Only Video Memory).

Evaluates 4 causal arms on hang_mug_on_mug_rack + load_plates_into_dish_rack (seeds 2100..2119, 160 episodes):
  - M0: Native Frozen Ora (KV=0, GDN=0)
  - M1: Compact Demo Video in BOTH 8 Full-Attn KV & 24 GDN (token_budget=1024, zero_gdn=False)
  - M2: ROMA Decoupled Memory — Same-Task Video in 8 Full-Attn KV ONLY, 24 GDN Zeroed (zero_gdn=True)
  - M3: Decoupled Cross-Task Control — Wrong-Task Video in 8 Full-Attn KV ONLY, 24 GDN Zeroed (zero_gdn=True)

Seeds 2100..2109 match Step 4 (D0/D1/D2) identically; seeds 2100..2119 match Step 2 (C0/C1/C2) identically.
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
from .wave2_probes import VID_ROOT, inject_video_decoupled

ROOT = native.R / "lifelong-wave2-kv-video"
MODULE = "research.lifelong_memory.icl_v2.wave2_kv_eval"
TASKS = ("hang_mug_on_mug_rack", "load_plates_into_dish_rack")
SEEDS = tuple(range(2100, 2120))  # 20 verified valid seeds per task (160 episodes total)
ARMS = ("M0", "M1", "M2", "M3")
TOKEN_BUDGET = 1024
HARD_TIMEOUT = 6 * 3600
EPISODE_TIMEOUT = 3600


def configure():
    native.ROOT = ROOT
    infra.ROOT = ROOT
    infra.MODULE = MODULE
    infra.Station = native.Station


def destination(row: dict) -> Path:
    return ROOT / "eval" / row["task_id"] / f"{row['arm']}-{row['seed']}.json"


def build_design(sha: str) -> list[dict]:
    rows = []
    for task in TASKS:
        for seed in SEEDS:
            order = ARMS[seed % len(ARMS):] + ARMS[:seed % len(ARMS)]
            for arm in order:
                rows.append(dict(
                    task_id=task, seed=seed, arm=arm, sha=sha,
                    split="eval", token_budget=TOKEN_BUDGET,
                ))
    return rows


async def interact_kv(ora, wire, spec: dict, prompt: str, frame: dict):
    from ..icl.experience_retriever import make_key as v1_make_key
    from ..icl.video_pilot import select as video_select

    tok = ora.backend.policy.tokenizer
    task, arm = spec["task_id"], spec["arm"]
    initial = dict(
        initial_state=frame["state"],
        initial_image_sha256=[hashlib.sha256(x).hexdigest() for x in frame["images"]],
    )
    t_ret = perf_counter()
    entry, retrieval = None, None
    if arm != "M0":
        bank_index = native.read(VID_ROOT / "bank" / "index.json")
        key = v1_make_key(ora, prompt, frame["images"])
        ora.backend.policy.encoder._observation_layouts.clear()
        ora.backend.policy.encoder._positions.clear()
        sel_mode = "D1" if arm == "M3" else "D2"
        entry, retrieval = video_select(bank_index, task, sel_mode, key)
    retrieval_ms = round((perf_counter() - t_ret) * 1000.0, 2)

    opened = await ora.open_motor(prompt, "", "think")
    hf = ora.stream.session
    vid_audit = None
    update, changes, states, limit = None, 0, [], False
    try:
        if entry is not None:
            zero_gdn = arm in ("M2", "M3")
            vid_audit = await inject_video_decoupled(
                ora, entry, VID_ROOT, token_budget=int(spec.get("token_budget", TOKEN_BUDGET)), zero_gdn=zero_gdn,
            )
        while True:
            states.append(frame["state"])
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
            wire.send((actions, limit))
            reply = infra.receive(wire, EPISODE_TIMEOUT)
            if "outcome" in reply:
                break
            frame, update = reply["frame"], reply["update"]
    finally:
        ended = await ora.close_episode()

    # For M1/M2/M3, trace[0] is the video prefill turn (prefill=True); filter it for opening_metrics!
    motor_trace = [t for t in hf.trace if not t.get("prefill")]
    thoughts, lengths = [], []
    for turn in motor_trace:
        if turn["kind"] == "action":
            continue
        ids = [i for i in turn["ids"][1:] if i not in (hf.protocol.stop_token_id, hf.protocol.done_token_id)]
        if ids:
            thoughts.append(tok.decode(ids, skip_special_tokens=True).strip())
            lengths.append(len(ids))
    stats = native.motion(states + [reply["last"]["state"]])
    result = dict(
        **initial,
        prompt=prompt,
        retrieval_ms=retrieval_ms,
        demo_seed=entry["seed"] if entry else None,
        demo_task=entry["task_id"] if entry else None,
        retrieval=retrieval,
        video_tokens=vid_audit["video_tokens"] if vid_audit else 0,
        zeroed_gdn_layers=vid_audit["zeroed_gdn_layers"] if vid_audit else 0,
        kv_after_prefill=vid_audit["kv_lengths_after"][0] if vid_audit else 0,
        video_prefill_ms=vid_audit["elapsed_ms"] if vid_audit else 0.0,
        **opening_metrics(motor_trace, tok, hf.protocol.stop_token_id),
        prefill_ms=hf.prefill_ms,
        prompt_updates=changes,
        reasoning_turns=len(thoughts),
        reasoning_tokens=sum(lengths),
        final_think=thoughts[-1] if thoughts else "",
        done=ora.done,
        reset=opened["fresh"] and ended["released"],
        kv_layers=opened["kv_layers"],
        gdn_layers=opened["gdn_layers"],
        peak_gib=ended["peak_allocated_gib"],
        motion=stats,
        regrasp_count=sum(stats["closes"]),
    )
    wire.send(result)
    ora.native.torch.cuda.empty_cache()


async def kv_policy(fd: int):
    from ..icl.cot_injector import FrozenOra

    ora = FrozenOra(native.MODEL)
    try:
        with Connection(fd) as wire:
            wire.send(dict(ready=True))
            while job := infra.receive(wire, HARD_TIMEOUT):
                await interact_kv(ora, wire, **job)
    finally:
        ora.shutdown()


def kv_lane(fd: int):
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
def kv_pool(deadline: float):
    """3 lanes per GPU across all 5 GPUs (15 parallel lanes); 860 KV tok adds <0.3 GiB/lane."""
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
            with (ROOT / "logs" / f"kv-gpu{gpu}.log").open("ab") as out:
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
    with (ROOT / "eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = build_design(sha)
        native.write(ROOT / "eval_manifest.json", dict(
            sha=sha, tasks=list(TASKS), seeds=list(SEEDS), arms=list(ARMS),
            token_budget=TOKEN_BUDGET, total=len(rows),
        ))
        remaining = [r for r in rows if not (destination(r).exists() and native.read(destination(r)).get("reset"))]
        native.log(f"Wave2 KV-Video eval: remaining {len(remaining)} of {len(rows)}")
        start = monotonic()
        try:
            if remaining:
                with kv_pool(start + 1800) as (wires, jobs):
                    queue, busy, free = deque(remaining), {}, list(wires)
                    while queue or busy:
                        now = monotonic()
                        if now - start > HARD_TIMEOUT or any(now - t > EPISODE_TIMEOUT for _, t in busy.values()):
                            raise TimeoutError("Wave2 KV eval timeout")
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
                                f"clean={row['opening_clean']} kv={row['kv_after_prefill']} gdn0={row['zeroed_gdn_layers']} "
                                f"wall={row['wall_s']:.1f}s"
                            )
        finally:
            for _ in range(120):
                st = infra.gpu_status()
                if all(st.get(g) == 79872 for g in native.GPUS):
                    break
                sleep(1)
            native.log("GPU status after Wave2 KV eval:", infra.gpu_status())
    run_audit(ROOT, ROOT / "evidence")


def run_audit(root: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    by = defaultdict(lambda: defaultdict(dict))
    files = sorted((root / "eval").glob("*/*.json"))
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        by[d["task_id"]][d["arm"]][int(d["seed"])] = d

    summary_rows, contrast_rows = [], []
    contrasts = [("M2", "M0"), ("M1", "M0"), ("M3", "M0"), ("M2", "M1"), ("M2", "M3"), ("M1", "M3")]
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
                mean_fsc=round(float(np.mean(fscs)), 1) if fscs else None,
                clean_openings=sum(bool(d.get("opening_clean", True)) for d in ds),
                mean_kv_prefill=round(float(np.mean([d.get("kv_after_prefill", 0) for d in ds])), 1),
                mean_gdn_zeroed=round(float(np.mean([d.get("zeroed_gdn_layers", 0) for d in ds])), 1),
            ))
        for trt, ctl in contrasts:
            diffs = [100.0 * (int(by[t][trt][s]["final_success"]) - int(by[t][ctl][s]["final_success"])) for s in common]
            ci = block_bootstrap_ci(diffs)
            both = [by[t][trt][s]["first_success_chunk"] - by[t][ctl][s]["first_success_chunk"]
                    for s in common if by[t][trt][s]["final_success"] and by[t][ctl][s]["final_success"]
                    and by[t][trt][s]["first_success_chunk"] is not None and by[t][ctl][s]["first_success_chunk"] is not None]
            contrast_rows.append(dict(
                scope=t, contrast=f"{trt}-{ctl}", n=len(common),
                rescues=sum(1 for x in diffs if x > 0), regressions=sum(1 for x in diffs if x < 0),
                delta_pp=round(float(np.mean(diffs)), 2) if diffs else 0.0,
                ci_lo=ci[0], ci_hi=ci[1], p_sign_flip=exact_sign_flip_p(diffs),
                both_win_k=len(both), paired_dfsc=round(float(np.mean(both)), 1) if both else None,
            ))

    if len(tasks) == len(TASKS):
        all_seeds = sorted(set.intersection(*(set.intersection(*(set(by[t][a].keys()) for a in ARMS)) for t in tasks)))
        for label, s_filter in [("ALL_2100_2119", all_seeds), ("STEP4_2100_2109", [s for s in all_seeds if s < 2110])]:
            if not s_filter:
                continue
            for trt, ctl in contrasts:
                col, resc, regr, both = [], 0, 0, []
                for s in s_filter:
                    sd = []
                    for t in tasks:
                        d_pp = 100.0 * (int(by[t][trt][s]["final_success"]) - int(by[t][ctl][s]["final_success"]))
                        sd.append(d_pp)
                        if d_pp > 0: resc += 1
                        elif d_pp < 0: regr += 1
                        if (by[t][trt][s]["final_success"] and by[t][ctl][s]["final_success"]
                                and by[t][trt][s]["first_success_chunk"] is not None
                                and by[t][ctl][s]["first_success_chunk"] is not None):
                            both.append(by[t][trt][s]["first_success_chunk"] - by[t][ctl][s]["first_success_chunk"])
                    col.append(float(np.mean(sd)))
                ci = block_bootstrap_ci(col)
                contrast_rows.append(dict(
                    scope=label, contrast=f"{trt}-{ctl}", n=len(s_filter) * len(tasks),
                    rescues=resc, regressions=regr, delta_pp=round(float(np.mean(col)), 2),
                    ci_lo=ci[0], ci_hi=ci[1], p_sign_flip=exact_sign_flip_p(col),
                    both_win_k=len(both), paired_dfsc=round(float(np.mean(both)), 1) if both else None,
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
    if mode == "eval":
        run_eval(args[0])
    elif mode == "audit":
        print(json.dumps(run_audit(ROOT, ROOT / "evidence"), indent=2, ensure_ascii=False))
    elif mode == "card":
        infra.card(list(map(int, args)))
    elif mode == "lane":
        kv_lane(int(args[0]))
    elif mode == "policy":
        asyncio.run(kv_policy(int(args[0])))
    else:
        raise ValueError(mode)
