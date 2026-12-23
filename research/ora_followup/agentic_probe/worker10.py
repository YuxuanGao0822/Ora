"""Resident 15-worker runner (5 GPUs x 3 workers) + Gate 0 verifier for followup-10-agentic-probe."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common10 import (
    ARMS, BUDGET, GPUS, HERE, MAX_FOLDS, P, REV, RT, SEEDS, TASKS,
    check, digest, get_fd, owned, prepare, read, write,
)


def make_queue(run: Path, sha: str) -> list[dict]:
    qpath = owned(run / "queue.json")
    if qpath.exists():
        return read(qpath)["jobs"]
    jobs = [
        dict(
            id=f"{arm}__{task}__s{seed:02d}",
            arm=arm,
            task=task,
            seed=seed,
            sha=sha,
        )
        for task in TASKS
        for seed in SEEDS
        for arm in ARMS
    ]
    random.Random(101042).shuffle(jobs)
    write(qpath, dict(sha=sha, revision=REV, count=len(jobs), tasks=list(TASKS), arms=list(ARMS), seeds=list(SEEDS), jobs=jobs))
    return jobs


def claim_job(run: Path, jobs: list[dict]):
    lock_path = owned(run / "queue.lock")
    with lock_path.open("a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        for job in jobs:
            jid = job["id"]
            if (run / "receipts" / f"{jid}.json").exists():
                continue
            claim = run / "claims" / f"{jid}.claim"
            if claim.exists():
                continue
            write(claim, dict(id=jid, pid=os.getpid(), time=time.time()))
            return job
    return None


def run_episode(run: Path, job: dict, env, backbone) -> dict:
    start = time.monotonic()
    arm, task, seed, jid = job["arm"], job["task"], int(job["seed"]), job["id"]
    assert arm in ARMS and task in TASKS and 0 <= seed < 10

    obs = env.reset(seed, task)
    orig_prompt = obs["prompt"]
    backbone.leg = 0
    backbone.start(seed, orig_prompt, suppress_done=(arm == "no_done"))

    ever_success = bool(obs["v1_success"])
    first_success_chunk = 0 if ever_success else None
    max_progress = float(obs["v1_progress"])
    done_attempts = 0
    folds_executed = 0
    success_at_first_done = None
    think_turns = 0
    guard_hits = 0
    stop_reason = "budget"
    fold_notes = []
    tool_readouts = []
    chunks = 0

    ep_dir = owned(run / "episodes" / jid)
    ep_dir.mkdir(parents=True, exist_ok=True)
    trace_path = ep_dir / "trace.jsonl"

    with trace_path.open("w", encoding="utf-8") as tf:
        while chunks < BUDGET:
            if (run / "finish").exists():
                raise RuntimeError("Probe halted")
            actions, done, meta = backbone.step(obs["images"], obs["state"])
            think_turns += int(meta["think_turns"])
            guard_hits += int(meta["guard_fired"])

            if done:
                done_attempts += 1
                cur_succ = bool(obs["v1_success"])
                if done_attempts == 1:
                    success_at_first_done = cur_succ
                tf.write(json.dumps(dict(event="done_attempt", chunk=chunks, attempt=done_attempts,
                                         cur_success=cur_succ, cur_progress=float(obs["v1_progress"]), **meta)) + "\n")
                if arm == "base":
                    stop_reason = "done"
                    break
                if arm == "no_done":
                    raise RuntimeError("no_done arm emitted done token")
                if folds_executed >= MAX_FOLDS:
                    stop_reason = "done_after_max_folds"
                    break

                if arm == "fold":
                    backbone.end()
                    summary = backbone.fold_summary(
                        seed, orig_prompt, obs["images"], obs["state"], [x["summary"] for x in fold_notes]
                    )
                    note = (
                        f"Progress summary before reset: {summary}\n"
                        "Inspect the current tabletop carefully and complete any remaining or misplaced items."
                    )
                    fold_notes.append(dict(chunk=chunks, attempt=done_attempts, summary=summary))
                    backbone.reset_with_note(seed, orig_prompt, note, suppress_done=False)
                    folds_executed += 1
                    tf.write(json.dumps(dict(event="fold", chunk=chunks, fold=folds_executed, summary=summary)) + "\n")
                    continue

                if arm == "fold_tool":
                    tool = env.oracle_tool()
                    tool_readouts.append(dict(chunk=chunks, attempt=done_attempts, **tool))
                    tf.write(json.dumps(dict(event="fold_tool", chunk=chunks, **tool)) + "\n")
                    if tool["complete"]:
                        stop_reason = "tool_complete"
                        break
                    note = f"{tool['text']}\nInspect the current table and execute the required fixes now."
                    backbone.reset_with_note(seed, orig_prompt, note, suppress_done=False)
                    folds_executed += 1
                    continue

            last = (chunks + 1 == BUDGET)
            obs = env.step(actions, last=last)
            chunks += 1
            s_now = bool(obs["v1_success"])
            p_now = float(obs["v1_progress"])
            if s_now and not ever_success:
                ever_success = True
                first_success_chunk = chunks
            if p_now > max_progress:
                max_progress = p_now
            if chunks % 16 == 0 or s_now or last:
                tf.write(json.dumps(dict(event="step", chunk=chunks, success=s_now, progress=p_now,
                                         leg=backbone.leg, resident=meta["resident_tokens"])) + "\n")
            if chunks % 100 == 0:
                print(f"CHUNK {jid} {chunks}/{BUDGET} succ={s_now} prog={p_now:.3f} {time.monotonic()-start:.1f}s", flush=True)

    drained = env.drain()
    backbone.end()
    term_succ = bool(drained["v1_success"])
    final_prog = float(drained["v1_progress"])
    if term_succ and not ever_success:
        ever_success = True
        first_success_chunk = chunks
    if final_prog > max_progress:
        max_progress = final_prog

    receipt = dict(
        **job,
        revision=REV,
        privileged=(arm == "fold_tool"),
        terminal_success=term_succ,
        ever_success=ever_success,
        first_success_chunk=first_success_chunk,
        success_at_first_done=success_at_first_done,
        final_progress=final_prog,
        max_progress=max_progress,
        chunks=chunks,
        stop_reason=stop_reason,
        done_attempts=done_attempts,
        folds_executed=folds_executed,
        think_turns=think_turns,
        guard_hits=guard_hits,
        seconds=round(time.monotonic() - start, 2),
        fold_notes=fold_notes,
        tool_readouts=tool_readouts,
        trace_sha256=digest(trace_path),
    )
    write(run / "receipts" / f"{jid}.json", receipt)
    print(
        f"DONE {jid} term={term_succ} ever={ever_success} prog={final_prog:.3f} "
        f"chunks={chunks} reason={stop_reason} folds={folds_executed} ({receipt['seconds']}s)",
        flush=True,
    )
    return receipt


def gate0(run: Path, sha: str, gpu: str, fd: int) -> None:
    folder = owned(run / "gate0-work")
    folder.mkdir(parents=True, exist_ok=True)
    prepare(folder)
    from agent_backbone import AgentBackbone
    from station10 import Station

    bb = AgentBackbone()
    checks = []
    try:
        with Station(folder, fd) as env:
            for task in TASKS:
                obs = env.reset(0, task)
                tool0 = env.oracle_tool()
                assert isinstance(tool0.get("text"), str) and len(tool0["text"]) > 20, tool0
                bb.leg = 0
                bb.start(0, obs["prompt"], suppress_done=True)
                for _ in range(3):
                    act, done, meta = bb.step(obs["images"], obs["state"])
                    assert not done and act is not None
                    obs = env.step(act, last=False)
                tool3 = env.oracle_tool()
                bb.end()
                summary = bb.fold_summary(0, obs["prompt"], obs["images"], obs["state"], [])
                assert isinstance(summary, str) and len(summary) > 10
                bb.reset_with_note(0, obs["prompt"], f"Summary: {summary}", suppress_done=False)
                act, done, _ = bb.step(obs["images"], obs["state"])
                assert act is not None or done
                env.drain()
                bb.end()
                checks.append(dict(task=task, tool0=tool0["text"][:180], tool3=tool3["text"][:180], summary=summary[:180]))
                print("GATE0_TASK_OK", task, flush=True)
    finally:
        bb.close()
    write(run / "gate0.json", dict(sha=sha, revision=REV, gpu=gpu, pass_all=True, time=time.time(), checks=checks))
    print("GATE0_PASS", time.strftime("%F %T"), flush=True)


def worker_loop(run: Path, sha: str, slot: str, fd: int) -> None:
    folder = owned(run / "workers" / slot)
    folder.mkdir(parents=True, exist_ok=True)
    prepare(folder)
    from agent_backbone import AgentBackbone
    from station10 import Station

    jobs = make_queue(run, sha)
    bb = AgentBackbone()
    try:
        with Station(folder, fd) as env:
            print("READY", slot, flush=True)
            while not (run / "finish").exists():
                job = claim_job(run, jobs)
                if job is None:
                    break
                run_episode(run, job, env, bb)
    finally:
        bb.close()
    print("WORKER_EXIT", slot, flush=True)


def gpu_pool(run: Path, sha: str, gpu: str, fd: int, n_workers: int = 3) -> None:
    children = []
    try:
        for i in range(n_workers):
            slot = f"{gpu}{i}"
            with (run / "logs" / f"{slot}.log").open("a") as out:
                children.append(
                    subprocess.Popen(
                        [sys.executable, "-IBu", str(HERE / "worker10.py"), "slot", sha, run.name, slot],
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        pass_fds=(fd,),
                    )
                )
            time.sleep(1.5)
        while True:
            codes = [p.poll() for p in children]
            if any(c not in (None, 0) for c in codes):
                raise RuntimeError(f"Worker failed on GPU {gpu}: {codes}")
            if all(c == 0 for c in codes):
                return
            time.sleep(1.0)
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            p.wait()


def main() -> None:
    mode, sha, tag, arg = sys.argv[1:5]
    check(sha)
    run = owned(P / tag)
    fd = get_fd()
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if mode == "gate0":
        gate0(run, sha, gpu, fd)
    elif mode == "pool":
        gpu_pool(run, sha, gpu, fd, n_workers=int(arg))
    elif mode == "slot":
        worker_loop(run, sha, arg, fd)
    else:
        raise ValueError(f"Unknown mode {mode}")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
