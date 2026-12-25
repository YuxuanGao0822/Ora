"""Amax runner for V2.1 Experience ICL: Support bank build, 1-chunk real-session smoke, & 5-arm eval."""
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
ROOT = native.R / "lifelong-icl-v2_1"
MODULE = "research.lifelong_memory.icl_v2.runner"

PILOT_TASKS = (
    "hang_mug_on_mug_rack",               # Tier 1: Failure-only
    "load_plates_into_dish_rack",         # Tier 2: Mixed
    "sweep_away_paper_scraps_from_table", # Tier 2: Mixed
    "put_plastic_bottles_in_bin",         # Tier 3: Success-only (efficiency + non-inferiority)
)
# Verified valid across all 4 PILOT_TASKS (abc_sim DishRackRandomizer deterministically fails on seed=2213)
PILOT_SEEDS = tuple(s for s in range(2200, 2221) if s != 2213)
SMOKE_SEEDS = (9000, 9001)                # Disjoint sanity seeds for real-session opening smoke
PILOT_ARMS = ("B0", "B1", "B2", "B3", "B3_always")
DEFAULT_LOO_QUANTILE = 35.0
DEFAULT_TOP_K = 2
HARD_TIMEOUT = 12 * 3600
EPISODE_TIMEOUT = 3600


def calibrated_thresholds(tasks: tuple[str, ...], quantile: float = DEFAULT_LOO_QUANTILE) -> dict[str, float]:
    """Compute zero-leakage per-task abstention thresholds strictly from Support LOO top-1 scores."""
    import numpy as np

    thresholds = {}
    for task_id in tasks:
        bank = ExperienceBank(task_id, bank_file(task_id))
        loo = leave_one_out_stats(bank)
        scores = loo.get("top1_scores") or []
        thresholds[task_id] = round(float(np.percentile(scores, quantile)), 4) if scores else 0.0
    return thresholds


def configure():
    native.ROOT = ROOT
    infra.ROOT = ROOT
    infra.MODULE = MODULE
    infra.Station = native.Station


def bank_file(task_id: str) -> Path:
    return ROOT / "banks" / "support" / f"{task_id}.jsonl"


def eval_destination(row: dict) -> Path:
    return ROOT / row["split"] / row["task_id"] / f"{row['arm']}-{row['seed']}.json"


# -------------------- Phase 1: Offline V2.1 Bank Build (Zero MuJoCo) --------------------

def run_build_bank_shard(gpu_idx: int, total_gpus: int, tasks: list[str]):
    """Per-GPU shard via run_card.py: builds V2.1 cards from saved Support episodes + chunk_logs."""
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
                prev = native.read(out)
                if prev.get("ok") and prev.get("card") is not None:
                    continue
            clog_path = V1_ROOT / "chunk_log" / "support" / task_id / f"B0-{seed}.json"
            jobs.append((task_id, seed, src, clog_path, V1_ROOT / "frames" / "support" / task_id / f"B0-{seed}", out))

    shard = [j for i, j in enumerate(jobs) if i % total_gpus == gpu_idx]
    native.log(f"build-shard {gpu_idx}/{total_gpus}: {len(shard)} of {len(jobs)} eligible support episodes")
    if not shard:
        return

    async def _run():
        ora = FrozenOra(native.MODEL)
        try:
            for k, (task_id, seed, src, clog_path, fdir, out) in enumerate(shard, 1):
                t0 = perf_counter()
                row = native.read(src)
                clog = native.read(clog_path) if clog_path.exists() else None
                initial = [(fdir / f"initial-{i}.jpg").read_bytes() for i in range(3)]
                final = [(fdir / f"final-{i}.jpg").read_bytes() for i in range(3)]
                evidence = dict(
                    success=bool(row["final_success"]),
                    first_success_chunk=row.get("first_success_chunk"),
                    total_chunks=int(row["total_chunks"]),
                    **row["motion"],
                )
                thoughts = [row[f] for f in ("opening_think", "key_think", "final_think") if row.get(f)]
                card, wlog = await write_experience_card(
                    ora, row["prompt"], thoughts, evidence, initial, final, chunk_log=clog,
                )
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
    """Launch 5 GPU shards via run_card.py, then assemble JSONL banks + LOO audit + 5 samples/task."""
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
    sample_fields = (
        "experience_id", "outcome_type", "stage", "context", "intended_action",
        "motion_facts", "verified_terminal_outcome", "observed_final_state",
        "inferred_lesson", "applicability",
    )
    for task_id in tasks:
        bank = ExperienceBank(task_id, bank_file(task_id))
        bank.cards = []
        eligible, failed = 0, []
        for seed in range(1000, 1020):
            item_path = ROOT / "build_items" / task_id / f"B0-{seed}.json"
            if not item_path.exists():
                continue
            eligible += 1
            item = native.read(item_path)
            if item["ok"] and item["card"] is not None:
                bank.add(item["card"])
            else:
                failed.append(seed)
        bank.save()
        loo = leave_one_out_stats(bank)
        q_cnt = sum(1 for c in bank.cards if c["inferred_lesson"].strip().endswith("?"))
        uniq = len({c["inferred_lesson"].strip().lower() for c in bank.cards})
        first_person = sum(
            1 for c in bank.cards
            if c.get("intended_action", "").lstrip().lower().startswith(("i'll ", "i will ", "i "))
        )
        audit[task_id] = dict(
            tier=TIERS[task_id],
            eligible=eligible,
            written=len(bank.cards),
            failed_seeds=failed,
            question_lessons=q_cnt,
            unique_lessons=uniq,
            first_person_intended=first_person,
            loo_similarity=loo,
            sample_cards=[{k: c.get(k) for k in sample_fields} for c in bank.cards[:5]],
        )
    native.write(ROOT / "bank_audit.json", audit)
    native.log("V2.1 bank build complete. Written bank_audit.json")

    for _ in range(120):
        st = infra.gpu_status()
        if all(st.get(g) == 79872 for g in native.GPUS):
            break
        sleep(1)
    native.log("GPU status after bank build:", infra.gpu_status())


# -------------------- Phase 2: Real-Session Smoke & Closed-Loop Paired Evaluation --------------------

def build_design(
    sha: str,
    tasks: tuple[str, ...],
    seeds,
    arms: tuple[str, ...],
    thresholds: dict[str, float],
    top_k: int,
    split: str,
) -> list[dict]:
    rows = []
    for task in tasks:
        thr = float(thresholds[task])
        for seed in seeds:
            order = arms[seed % len(arms):] + arms[:seed % len(arms)]
            for arm in order:
                rows.append(dict(
                    task_id=task, seed=int(seed), arm=arm, sha=sha,
                    split=split, injection="user_suffix",
                    min_score=thr, top_k=top_k, use_mmr=False,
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
    if arm in ("B0", "B1"):
        hit = retrieve(ExperienceBank(task, bank_file(task)), {}, tok, arm)
    else:
        bank = ExperienceBank(task, bank_file(task))
        key = make_key(ora, prompt, frame["images"])
        ora.backend.policy.encoder._observation_layouts.clear()
        ora.backend.policy.encoder._positions.clear()
        hit = retrieve(
            bank, key, tok, arm,
            seed=spec["seed"],
            top_k=int(spec.get("top_k", DEFAULT_TOP_K)),
            min_score=float(spec.get("min_score", 0.15)),
            use_mmr=bool(spec.get("use_mmr", False)),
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
        top1_score=hit.top1_score,
        top2_score=hit.top2_score,
        injected_count=hit.injected_count,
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
                native.log("start", spec["split"], spec["task_id"], spec["arm"], spec["seed"])
                if spec["split"] == "smoke":
                    # Exactly 1 opening + first FSQ motor chunk execution for fast real-session audit
                    ctl.send(_smoke_trial(world, wire, spec))
                else:
                    ctl.send(world.trial(wire, spec))
        finally:
            world.station.close()


def _smoke_trial(world, wire, spec: dict) -> dict:
    """Real Ora session smoke: full retrieval + opening CoT + 1 real FSQ motor chunk submit."""
    from ..policy import policy_input

    task = spec["task_id"]
    a, suite = world.station, world.suite
    info = a.reset(spec["seed"], task)
    cap = a.capture(jpeg=world.jpeg)
    initial = policy_input(cap)
    prompt = suite.resolve_prompt(task, info["prompt"], suite.cfg.get("prompt_overrides", {}).get(task))
    t0 = perf_counter()
    wire.send(dict(spec=spec, prompt=prompt, frame=initial))
    actions, limit = wire.recv()
    chunk_ok = False
    if actions is not None:
        job = a.submit(actions, speed=1.0, lookahead=False)
        metric = job.done.result(timeout=EPISODE_TIMEOUT)
        a.drain()
        chunk_ok = bool(metric.get("success"))
    final = policy_input(a.capture(jpeg=world.jpeg)) if actions is not None else initial
    wire.send(dict(outcome=None, last=final))
    result = wire.recv()
    result.update(
        **spec,
        total_chunks=int(actions is not None),
        chunk0_success=chunk_ok,
        termination="smoke_1chunk" if actions is not None else ("token_limit" if limit else "task_done"),
        wall_s=round(perf_counter() - t0, 2),
        policy_seed=0,
    )
    return result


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


def pending_rows(rows: list[dict]) -> list[dict]:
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


def _execute_rows(split: str, sha: str, quantile: float, top_k: int, tasks: tuple[str, ...], seeds):
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    with (ROOT / f"{split}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        thresholds = calibrated_thresholds(tasks, quantile=quantile)
        rows = build_design(sha, tasks, seeds, PILOT_ARMS, thresholds=thresholds, top_k=top_k, split=split)
        native.write(ROOT / f"{split}_manifest.json", dict(
            sha=sha, split=split, tasks=list(tasks), seeds=list(seeds),
            arms=list(PILOT_ARMS), loo_quantile=quantile, thresholds=thresholds,
            top_k=top_k, use_mmr=False, total=len(rows),
        ))
        remaining = pending_rows(rows)
        native.log(f"V2.1 {split}: remaining {len(remaining)} of {len(rows)} (quantile={quantile}, thresholds={thresholds}, top_k={top_k})")
        start = monotonic()
        try:
            if remaining:
                with eval_pool(start + 1800) as (wires, jobs):
                    queue, busy, free = deque(remaining), {}, list(wires)
                    while queue or busy:
                        now = monotonic()
                        if now - start > HARD_TIMEOUT or any(now - t > EPISODE_TIMEOUT for _, t in busy.values()):
                            raise TimeoutError(f"V2.1 {split} timeout")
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
                            if split == "smoke":
                                native.log(
                                    f"smoke {done_cnt}/{len(rows)} {row['task_id']} {row['arm']} {row['seed']} "
                                    f"clean={row['opening_clean']} chars={row['chars_preclose']} boxes={row['boxes_preclose']} "
                                    f"inj={row['injected_count']} tok={row['suffix_tokens']} top1={row['top1_score']} "
                                    f"abstain={row['abstained']} act={row['first_action']} wall={row['wall_s']:.1f}s"
                                )
                            else:
                                native.log(
                                    f"complete {done_cnt}/{len(rows)} {row['task_id']} {row['arm']} {row['seed']} "
                                    f"win={row['final_success']} ever={row['ever_success']} fsc={row['first_success_chunk']} "
                                    f"inj={row['injected_count']} tok={row['suffix_tokens']} top1={row['top1_score']} "
                                    f"abstain={row['abstained']} wall={row['wall_s']:.1f}s"
                                )
        finally:
            for _ in range(120):
                st = infra.gpu_status()
                if all(st.get(g) == 79872 for g in native.GPUS):
                    break
                sleep(1)
            native.log(f"GPU status after {split}:", infra.gpu_status())


if __name__ == "__main__":
    configure()
    mode, *args = sys.argv[1:]
    if mode == "build-bank":
        tasks = args if args else list(TIERS.keys())
        run_build_bank(tasks)
    elif mode == "build-shard":
        run_build_bank_shard(int(args[0]), int(args[1]), args[2:])
    elif mode == "smoke":
        sha = args[0]
        quantile = float(args[1]) if len(args) > 1 else DEFAULT_LOO_QUANTILE
        top_k = int(args[2]) if len(args) > 2 else DEFAULT_TOP_K
        tasks = tuple(args[3:]) if len(args) > 3 else PILOT_TASKS
        _execute_rows("smoke", sha, quantile, top_k, tasks, SMOKE_SEEDS)
    elif mode == "eval":
        sha = args[0]
        quantile = float(args[1]) if len(args) > 1 else DEFAULT_LOO_QUANTILE
        top_k = int(args[2]) if len(args) > 2 else DEFAULT_TOP_K
        tasks = tuple(args[3:]) if len(args) > 3 else PILOT_TASKS
        _execute_rows("eval", sha, quantile, top_k, tasks, PILOT_SEEDS)
    elif mode == "card":
        infra.card(list(map(int, args)))
    elif mode == "lane":
        eval_lane(int(args[0]))
    elif mode == "policy":
        asyncio.run(eval_policy(int(args[0])))
    else:
        raise ValueError(f"Unknown mode: {mode}")
