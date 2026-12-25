"""Amax runner for V2 Experience ICL: offline bank build (from saved Support) & closed-loop eval."""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import contextmanager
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

from ..icl import lifelong_runner as native
from ..icl import opening_probe as infra
from ..icl.opening_probe_spec import opening_metrics
from .bank import ExperienceBank, TIERS, accepts
from .retriever import leave_one_out_stats, make_key, retrieve
from .writer import write_experience_card

V1_ROOT = native.R / "lifelong-icl-v1"
ROOT = native.R / "lifelong-icl-v2"
MODULE = "research.lifelong_memory.icl_v2.runner"

PILOT_TASKS = (
    "hang_mug_on_mug_rack",              # Tier 1: Failure-only
    "load_plates_into_dish_rack",        # Tier 2: Mixed
    "sweep_away_paper_scraps_from_table",# Tier 2: Mixed
    "put_plastic_bottles_in_bin",        # Tier 3: Success-only (efficiency + non-inferiority)
)
PILOT_SEEDS = range(2200, 2220)          # Completely fresh seeds disjoint from 1000..1019, 2000..2019, 2100..2119
PILOT_ARMS = ("B0", "B2", "B3", "B3_always")
DEFAULT_LOO_QUANTILE = 35.0
DEFAULT_TOP_K = 1
HARD_TIMEOUT = 10 * 3600
EPISODE_TIMEOUT = 3600


def calibrated_thresholds(tasks: tuple[str, ...], quantile: float = DEFAULT_LOO_QUANTILE) -> dict[str, float]:
    """Compute zero-leakage per-task abstention thresholds strictly from Support LOO top-1 scores."""
    thresholds = {}
    for task_id in tasks:
        bank = ExperienceBank(task_id, bank_file(task_id))
        loo = leave_one_out_stats(bank)
        scores = loo.get("top1_scores") or []
        if scores:
            import numpy as np
            thresholds[task_id] = round(float(np.percentile(scores, quantile)), 4)
        else:
            thresholds[task_id] = 0.0
    return thresholds


def configure():
    native.ROOT = ROOT
    infra.ROOT = ROOT
    infra.MODULE = MODULE
    infra.Station = native.Station


def bank_file(task_id: str) -> Path:
    return ROOT / "banks" / "support" / f"{task_id}.jsonl"


def eval_destination(row: dict) -> Path:
    return ROOT / "eval" / row["task_id"] / f"{row['arm']}-{row['seed']}.json"


# -------------------- Phase 1: Offline V2 Bank Build (Zero MuJoCo) --------------------

def run_build_bank_shard(gpu_idx: int, total_gpus: int, tasks: list[str]):
    """Standalone per-GPU shard launched via run_card.py: builds V2 cards for assigned Support episodes."""
    from ..icl.cot_injector import FrozenOra

    jobs = []
    for task_id in tasks:
        for seed in range(1000, 1020):
            src = V1_ROOT / "support" / task_id / f"B0-{seed}.json"
            if not src.exists():
                continue
            row = native.read(src)
            if not accepts(task_id, bool(row["final_success"])):
                continue
            out = ROOT / "build_items" / task_id / f"B0-{seed}.json"
            if out.exists():
                continue
            jobs.append((task_id, seed, src, V1_ROOT / "frames" / "support" / task_id / f"B0-{seed}", out))

    shard = [j for i, j in enumerate(jobs) if i % total_gpus == gpu_idx]
    native.log(f"build-shard {gpu_idx}/{total_gpus}: {len(shard)} of {len(jobs)} eligible support episodes")
    if not shard:
        return

    async def _run():
        ora = FrozenOra(native.MODEL)
        try:
            for k, (task_id, seed, src, fdir, out) in enumerate(shard, 1):
                t0 = perf_counter()
                row = native.read(src)
                initial = [(fdir / f"initial-{i}.jpg").read_bytes() for i in range(3)]
                final = [(fdir / f"final-{i}.jpg").read_bytes() for i in range(3)]
                evidence = dict(
                    success=bool(row["final_success"]),
                    first_success_chunk=row.get("first_success_chunk"),
                    total_chunks=int(row["total_chunks"]),
                    **row["motion"],
                )
                thoughts = [row[f] for f in ("opening_think", "key_think", "final_think") if row.get(f)]
                card, wlog = await write_experience_card(ora, row["prompt"], thoughts, evidence, initial, final)
                key = make_key(ora, row["prompt"], initial)
                ora.backend.policy.encoder._observation_layouts.clear()
                ora.backend.policy.encoder._positions.clear()
                source = f"support/{task_id}/B0-{seed}"
                full_card = dict(
                    experience_id=f"{source}/1",
                    task_id=task_id,
                    source_episode=source,
                    key=key,
                    **card,
                ) if card is not None else None
                native.write(out, dict(
                    task_id=task_id, seed=seed, ok=bool(wlog.get("ok")),
                    card=full_card, writer_raw=wlog.get("raw", ""),
                    reset=bool(wlog.get("reset")), elapsed_s=round(perf_counter() - t0, 2),
                ))
                ora.native.torch.cuda.empty_cache()
                native.log(f"shard {gpu_idx}: {k}/{len(shard)} {task_id} s={seed} ok={wlog.get('ok')} {perf_counter()-t0:.1f}s")
        finally:
            ora.shutdown()

    asyncio.run(_run())


def run_build_bank(tasks: list[str]):
    """Launch 5 GPU shards via run_card.py, then assemble JSONL banks + LOO retrieval audit."""
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    run_card = native.R / "followup-01" / "run_card.py"
    procs = []
    for idx, gpu in enumerate(native.GPUS):
        log_path = ROOT / "logs" / f"build-gpu{gpu}.log"
        cmd = [
            sys.executable, str(run_card), str(gpu),
            str(native.NATIVE), "-Bu", "-m", MODULE, "build-shard",
            str(idx), str(len(native.GPUS)), *tasks,
        ]
        env = dict(
            os.environ,
            PYTHONPATH=str(native.REPO),
            PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
        )
        f = log_path.open("w")
        procs.append((gpu, subprocess.Popen(cmd, cwd=str(native.R), env=env, stdout=f, stderr=subprocess.STDOUT), f))

    exits = {}
    for gpu, proc, f in procs:
        exits[gpu] = proc.wait()
        f.close()
    if any(code != 0 for code in exits.values()):
        raise RuntimeError(f"Build bank shards failed: {exits}")

    audit = {}
    for task_id in tasks:
        bank = ExperienceBank(task_id, bank_file(task_id))
        bank.cards = []
        eligible, ok_cnt, failed = 0, 0, []
        for seed in range(1000, 1020):
            item_path = ROOT / "build_items" / task_id / f"B0-{seed}.json"
            if not item_path.exists():
                continue
            eligible += 1
            item = native.read(item_path)
            if item["ok"] and item["card"] is not None:
                bank.add(item["card"])
                ok_cnt += 1
            else:
                failed.append(seed)
        bank.save()
        loo = leave_one_out_stats(bank)
        # Check how many lessons are still bare questions vs actionable statements
        q_cnt = sum(1 for c in bank.cards if c["lesson"].strip().endswith("?"))
        uniq = len({c["lesson"].strip().lower() for c in bank.cards})
        audit[task_id] = dict(
            tier=TIERS[task_id],
            eligible=eligible,
            written=len(bank.cards),
            failed_seeds=failed,
            question_lessons=q_cnt,
            unique_lessons=uniq,
            loo_similarity=loo,
            sample_cards=[
                {k: c[k] for k in ("experience_id", "outcome_type", "stage", "context", "executed_action", "observed_outcome", "lesson")}
                for c in bank.cards[:2]
            ],
        )
    native.write(ROOT / "bank_audit.json", audit)
    native.log("V2 bank build complete. Written bank_audit.json")

    for _ in range(120):
        st = infra.gpu_status()
        if all(st.get(g) == 79872 for g in native.GPUS):
            break
        sleep(1)
    native.log("GPU status after bank build:", infra.gpu_status())


# -------------------- Phase 2: Closed-Loop Paired Evaluation --------------------

def eval_design(sha: str, tasks: tuple[str, ...], seeds: range, arms: tuple[str, ...], thresholds: dict[str, float], top_k: int) -> list[dict]:
    rows = []
    for task in tasks:
        thr = float(thresholds[task])
        for seed in seeds:
            order = arms[seed % len(arms):] + arms[:seed % len(arms)]
            for arm in order:
                rows.append(dict(
                    task_id=task, seed=seed, arm=arm, sha=sha,
                    split="eval", injection="user_suffix",
                    min_score=thr, top_k=top_k,
                ))
    return rows


async def interact_eval(ora, wire, spec: dict, prompt: str, frame: dict):
    tok = ora.backend.policy.tokenizer
    task, arm = spec["task_id"], spec["arm"]
    initial = dict(
        initial_state=frame["state"],
        initial_image_sha256=[hashlib.sha256(x).hexdigest() for x in frame["images"]],
    )
    t_ret = perf_counter()
    if arm == "B0":
        hit = retrieve(ExperienceBank(task, bank_file(task)), {}, tok, "B0")
    else:
        bank = ExperienceBank(task, bank_file(task))
        key = make_key(ora, prompt, frame["images"], frame["state"])
        ora.backend.policy.encoder._observation_layouts.clear()
        ora.backend.policy.encoder._positions.clear()
        hit = retrieve(
            bank, key, tok, arm,
            seed=spec["seed"],
            top_k=int(spec.get("top_k", 2)),
            min_score=float(spec.get("min_score", 0.15)),
        )
    retrieval_ms = (perf_counter() - t_ret) * 1000.0
    effective_prompt = prompt + hit.suffix if hit.suffix else prompt

    opened = await ora.open_motor(effective_prompt, "", "think")
    hf = ora.stream.session
    update, changes, states, limit = None, 0, [], False
    try:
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

    thoughts, lengths = [], []
    for turn in hf.trace:
        if turn["prefill"] or turn["kind"] == "action":
            continue
        ids = [i for i in turn["ids"][1:] if i not in (hf.protocol.stop_token_id, hf.protocol.done_token_id)]
        if ids:
            thoughts.append(tok.decode(ids, skip_special_tokens=True).strip())
            lengths.append(len(ids))
    stats = native.motion(states + [reply["last"]["state"]])
    result = dict(
        **initial,
        prompt=prompt,
        effective_prompt=effective_prompt,
        suffix=hit.suffix,
        suffix_tokens=hit.tokens,
        retrieval_ms=round(retrieval_ms, 2),
        hit_ids=hit.ids,
        hit_scores=hit.scores,
        hit_outcomes=hit.outcomes,
        max_score=hit.max_score,
        abstained=hit.abstained,
        target_ids=hit.target_ids,
        target_tokens=hit.target_tokens,
        **opening_metrics(hf.trace, tok, hf.protocol.stop_token_id),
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


async def eval_policy(fd: int):
    from ..icl.cot_injector import FrozenOra

    ora = FrozenOra(native.MODEL)
    try:
        with Connection(fd) as wire:
            wire.send(dict(ready=True))
            while job := infra.receive(wire, HARD_TIMEOUT):
                await interact_eval(ora, wire, **job)
    finally:
        ora.shutdown()


def eval_lane(fd: int):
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
def eval_pool(deadline: float):
    """Launch 3 station/policy lanes per GPU via run_card.py with clean process-group teardown."""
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
            with (ROOT / "logs" / f"eval-gpu{gpu}.log").open("ab") as out:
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


def pending_eval(rows: list[dict]) -> list[dict]:
    rem = []
    for spec in rows:
        p = eval_destination(spec)
        if not p.exists():
            rem.append(spec)
            continue
        row = native.read(p)
        if not row.get("reset"):
            rem.append(spec)
    return rem


def run_eval(sha: str, quantile: float = DEFAULT_LOO_QUANTILE, top_k: int = DEFAULT_TOP_K, tasks: tuple[str, ...] = PILOT_TASKS):
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    with (ROOT / "eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        thresholds = calibrated_thresholds(tasks, quantile=quantile)
        rows = eval_design(sha, tasks, PILOT_SEEDS, PILOT_ARMS, thresholds=thresholds, top_k=top_k)
        native.write(ROOT / "eval_manifest.json", dict(
            sha=sha, tasks=list(tasks), seeds=[min(PILOT_SEEDS), max(PILOT_SEEDS)],
            arms=list(PILOT_ARMS), loo_quantile=quantile, thresholds=thresholds,
            top_k=top_k, total=len(rows),
        ))
        remaining = pending_eval(rows)
        native.log(f"V2 eval: remaining {len(remaining)} of {len(rows)} (quantile={quantile}, thresholds={thresholds}, top_k={top_k})")
        start = monotonic()
        try:
            if remaining:
                with eval_pool(start + 1800) as (wires, jobs):
                    queue, busy, free = deque(remaining), {}, list(wires)
                    while queue or busy:
                        now = monotonic()
                        if now - start > HARD_TIMEOUT or any(now - t > EPISODE_TIMEOUT for _, t in busy.values()):
                            raise TimeoutError("V2 eval timeout")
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
                            native.write(eval_destination(row), row)
                            free.append(w)
                            done_cnt = len(rows) - len(queue) - len(busy)
                            native.log(
                                f"complete {done_cnt}/{len(rows)} {row['task_id']} {row['arm']} {row['seed']} "
                                f"win={row['final_success']} ever={row['ever_success']} fsc={row['first_success_chunk']} "
                                f"abstain={row['abstained']} tok={row['suffix_tokens']} wall={row['wall_s']:.1f}s"
                            )
        finally:
            for _ in range(120):
                st = infra.gpu_status()
                if all(st.get(g) == 79872 for g in native.GPUS):
                    break
                sleep(1)
            native.log("GPU status after eval:", infra.gpu_status())


if __name__ == "__main__":
    configure()
    mode, *args = sys.argv[1:]
    if mode == "build-bank":
        tasks = args if args else list(TIERS.keys())
        run_build_bank(tasks)
    elif mode == "build-shard":
        run_build_bank_shard(int(args[0]), int(args[1]), args[2:])
    elif mode == "eval":
        sha = args[0]
        quantile = float(args[1]) if len(args) > 1 else DEFAULT_LOO_QUANTILE
        top_k = int(args[2]) if len(args) > 2 else DEFAULT_TOP_K
        tasks = tuple(args[3:]) if len(args) > 3 else PILOT_TASKS
        run_eval(sha, quantile=quantile, top_k=top_k, tasks=tasks)
    elif mode == "card":
        infra.card(list(map(int, args)))
    elif mode == "lane":
        eval_lane(int(args[0]))
    elif mode == "policy":
        asyncio.run(eval_policy(int(args[0])))
    else:
        raise ValueError(f"Unknown mode: {mode}")
