"""Amax-only Step 1: 600 reset episodes, at most one physical chunk each.

Entry points run in the existing station/native environments. No V1 output path
is used. The controller owns run_card leases until every child has exited.
"""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import contextmanager
import fcntl
import hashlib
from multiprocessing.connection import Connection, Pipe, wait
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, perf_counter, sleep

from .opening_probe_spec import ARMS, SEEDS, TASKS, injection, opening_metrics, token_audit
from .lifelong_runner import R, SIM, MODEL, NATIVE, STATION, REPO, GPUS, Station, log, write
from ..policy import policy_input

ROOT = R / "lifelong-icl-probe"
MODULE = "research.lifelong_memory.icl.opening_probe"
TIMEOUT = 1800


def receive(wire, seconds=TIMEOUT):
    if not wire.poll(seconds):
        raise TimeoutError(f"No worker reply within {seconds}s")
    return wire.recv()


async def probe(ora, spec, prompt, frame):
    tok = ora.backend.policy.tokenizer
    form = injection(spec["task_id"], spec["arm"], prompt)
    opened = await ora.open_motor(form["effective_prompt"], form["prefix"], "think")
    hf = ora.stream.session
    answer, error = {}, None
    try:
        # FreshOra.step reuses this same initial observation through all text
        # turns, and returns immediately after the first decoded action block.
        answer = await ora.step(**frame)
    except RuntimeError as exc:
        if "context budget exhausted" not in str(exc):
            raise
        error = str(exc)
    finally:
        ended = await ora.close_episode()
    metrics = opening_metrics(hf.trace, tok, hf.protocol.stop_token_id)
    result = dict(**form, prompt=prompt, **metrics, trace=hf.trace,
                  prefix_tokens=len(tok.encode(form["prefix"], add_special_tokens=False)),
                  suffix_tokens=len(tok.encode(form["suffix"], add_special_tokens=False)),
                  note_tokens=len(tok.encode(form["note"], add_special_tokens=False)),
                  user_prompt_token_delta=len(tok.encode(form["effective_prompt"], add_special_tokens=False))
                  - len(tok.encode(prompt, add_special_tokens=False)),
                  prefill_ms=hf.prefill_ms, answer=answer, error=error,
                  decoded_action=answer.get("actions"), reset_open=opened, reset_close=ended,
                  reset=opened["fresh"] and ended["released"], policy_seed=0)
    if answer.get("token_ids", []) != result["first_action"]:
        raise RuntimeError("Trace and returned FSQ block disagree")
    ora.native.torch.cuda.empty_cache()
    return result


async def policy(fd):
    from .cot_injector import FrozenOra
    ora = FrozenOra(MODEL)
    try:
        with Connection(fd) as wire:
            wire.send(dict(ready=True, tokens=token_audit(ora.backend.policy.tokenizer)))
            while job := receive(wire):
                wire.send(await probe(ora, **job))
    finally:
        ora.shutdown()


@contextmanager
def policy_worker():
    parent, child = Pipe()
    proc = subprocess.Popen([NATIVE, "-Bu", "-m", MODULE, "policy", str(child.fileno())],
                            env=dict(os.environ, PYTHONPATH=str(REPO)), pass_fds=(child.fileno(),))
    child.close()
    try:
        ready = receive(parent)
        yield parent, ready
        parent.send(None)
    finally:
        parent.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=30)
    if proc.returncode:
        raise RuntimeError(f"Policy exited {proc.returncode}")


def make_station():
    # The frozen station's cold background cache writes JPEGs in place. Keep
    # constructors mutually exclusive so readers cannot see partial images.
    cache = ROOT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "station-init.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return Station()


def lane(fd):
    with Connection(fd) as ctl, policy_worker() as (wire, ready):
        world = make_station()
        a, suite = world.station, world.suite
        try:
            ctl.send(ready)
            while spec := receive(ctl):
                start = perf_counter()
                info = a.reset(spec["seed"], spec["task_id"])
                initial = policy_input(a.capture(jpeg=world.jpeg))
                prompt = suite.resolve_prompt(spec["task_id"], info["prompt"],
                                               suite.cfg.get("prompt_overrides", {}).get(spec["task_id"]))
                wire.send(dict(spec=spec, prompt=prompt, frame=initial))
                row = receive(wire)
                actions = row["decoded_action"]
                chunk = None
                if actions is not None:
                    # Exactly one submit; no lookahead, post-action model call,
                    # writer, retrieval, success-based retry, or second chunk.
                    job = a.submit(actions, speed=1., lookahead=False)
                    metric = job.done.result(timeout=TIMEOUT)
                    a.drain()
                    chunk = dict(index=0, success=bool(metric.get("success")))
                row.update(**spec, abc=suite.cfg["abc_rigor"], total_chunks=int(chunk is not None),
                           chunk=chunk, termination="chunk0_only" if chunk else "no_action",
                           wall_s=perf_counter()-start,
                           initial_state=initial["state"],
                           initial_image_sha256=[hashlib.sha256(x).hexdigest() for x in initial["images"]])
                ctl.send(row)
        finally:
            a.close()


def card(fds):
    jobs = []
    try:
        for fd in fds:
            jobs.append(subprocess.Popen([STATION, "-Bu", "-m", MODULE, "lane", str(fd)], pass_fds=(fd,)))
            os.close(fd)
        codes = [p.wait() for p in jobs]
        if any(codes):
            raise RuntimeError(f"Station failures {codes}")
    finally:
        for p in jobs:
            if p.poll() is None:
                p.terminate()
        for p in jobs:
            p.wait()


@contextmanager
def pool(deadline):
    env = dict(os.environ, PYTHONPATH=f"{SIM}/layout:{SIM}/abc-rigor:{REPO}", ORA_RUNTIME=str(R),
               ORA_REPO=str(REPO), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", ABC_PREFETCH="0", ABC_MJB_CACHE="0",
               ABC_SIM_CACHE_DIR=str(ROOT / "cache"), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    wires, jobs = [], []
    try:
        for gpu in GPUS:
            parents, children = zip(*(Pipe() for _ in range(3)))
            wires.extend(parents)
            fds = tuple(c.fileno() for c in children)
            with (ROOT / "logs" / f"gpu{gpu}.log").open("ab") as out:
                jobs.append(subprocess.Popen(["python3", "followup-01/run_card.py", str(gpu), STATION,
                                              "-Bu", "-m", MODULE, "card", *map(str, fds)],
                                             cwd=R, env=env, pass_fds=fds, stdout=out,
                                             stderr=subprocess.STDOUT, start_new_session=True))
            for child in children:
                child.close()
        ready = [receive(w, max(0, deadline-monotonic())) for w in wires]
        if any(r != ready[0] for r in ready):
            raise RuntimeError("Workers disagree on tokenization")
        write(ROOT / "token_audit.json", ready[0]["tokens"])
        if any(not row["note_in_28_36"] for row in ready[0]["tokens"]):
            raise RuntimeError("Fixed literal outside 28–36 tokens; inspect token_audit.json without rewriting it")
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
                # Only our process group, created above; never the reservation service.
                import signal
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
        log("card exits", [p.returncode for p in jobs])


def frozen_snapshot():
    """Read-only content inventory includes weights, codec, ABC and historical V1."""
    roots = [MODEL, SIM / "abc-rigor", R / "lifelong-icl-v1",
             R / "followup-01/reserve_v2.py", R / "followup-01/run_card.py"]
    rows = {}
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(root)
        for p in sorted(root.rglob("*") if root.is_dir() else [root]):
            if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts:
                continue
            h = hashlib.sha256()
            with p.open("rb") as f:
                for block in iter(lambda: f.read(8 << 20), b""):
                    h.update(block)
            rows[str(p)] = dict(bytes=p.stat().st_size, sha256=h.hexdigest())
    return rows


def gpu_status():
    raw = subprocess.check_output(["nvidia-smi", "-i", ",".join(map(str, GPUS)),
                                   "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
    return {int(g): int(n) for g, n in (line.split(",") for line in raw.strip().splitlines())}


def run(sha):
    if sys.platform != "linux" or R != Path("/data1/workspace/gaoyuxuan2/ora-runtime"):
        raise RuntimeError("This probe is restricted to the designated Amax runtime")
    if subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip() != sha:
        raise RuntimeError("Server HEAD differs from pushed SHA")
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    if (ROOT / "manifest.json").exists():
        raise RuntimeError("Existing probe manifest: inspect it; no silent rerun or overwrite")
    rows = []
    for task in TASKS:
        for seed in SEEDS:
            arms = ARMS[seed % 6:] + ARMS[:seed % 6]
            rows.extend(dict(task_id=task, seed=seed, arm=arm, sha=sha) for arm in arms)
    write(ROOT / "manifest.json", dict(sha=sha, rows=rows, model=str(MODEL), abc=str(SIM / "abc-rigor"),
                                      gpus=GPUS, lanes=15, policy_seed=0, maximum_physical_chunks=1))
    before = frozen_snapshot()
    write(ROOT / "frozen_before.json", before)
    write(ROOT / "gpu_before.json", gpu_status())
    start = monotonic()
    try:
        with pool(start + TIMEOUT) as (wires, jobs):
            queue, busy, free = deque(rows), {}, list(wires)
            while queue or busy:
                if monotonic() - start > TIMEOUT:
                    raise TimeoutError("Step 1 hard timeout (1800s); terminating owned workers")
                if any(p.poll() is not None for p in jobs):
                    raise RuntimeError("A GPU worker exited early; see logs")
                while free and queue:
                    w = free.pop()
                    busy[w] = queue.popleft()
                    w.send(busy[w])
                for w in wait(busy, timeout=5):
                    row = receive(w, 1)
                    spec = busy.pop(w)
                    if any(row[k] != v for k, v in spec.items()):
                        raise RuntimeError("Worker returned wrong cell")
                    write(ROOT / "episodes" / row["task_id"] / f"{row['arm']}-{row['seed']}.json", row)
                    free.append(w)
                    log("probe", len(rows)-len(queue)-len(busy), "/", len(rows), row["task_id"],
                        row["arm"], row["seed"], row["opening_kind"], row["chars_preclose"],
                        row["boxes_preclose"], "chunks", row["total_chunks"])
    finally:
        after = frozen_snapshot()
        write(ROOT / "frozen_after.json", after)
        differences = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
        write(ROOT / "freeze_check.json", dict(unchanged=not differences, differences=differences))
        for _ in range(90):
            status = gpu_status()
            if all(status.get(g) == 79872 for g in GPUS):
                break
            sleep(1)
        write(ROOT / "gpu_after.json", dict(memory_mib=status,
                                           restored=all(status.get(g) == 79872 for g in GPUS)))
        log("frozen changes", differences, "GPU memory", status)
    if differences or not all(status.get(g) == 79872 for g in GPUS):
        raise RuntimeError("Freeze/reservation verification failed")
    log("Step 1 complete; no Step 2 entry point exists in this probe")


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "run":
        run(args[0])
    elif mode == "card":
        card(list(map(int, args)))
    elif mode == "lane":
        lane(int(args[0]))
    elif mode == "policy":
        asyncio.run(policy(int(args[0])))
    else:
        raise ValueError(mode)
