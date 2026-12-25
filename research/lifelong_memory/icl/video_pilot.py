"""Step 4: immutable-support video bank, gated smoke, 60 paired native episodes.

All execution is restricted to Amax; all writes belong to lifelong-icl-video.
"""
from __future__ import annotations

import asyncio
from base64 import b64decode
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
import fcntl
import hashlib
from multiprocessing.connection import Connection, Pipe, wait
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, perf_counter, sleep

import numpy as np

from . import lifelong_runner as native
from . import opening_probe as infra
from .opening_probe_spec import opening_metrics

ROOT = native.R / "lifelong-icl-video"
MODULE = "research.lifelong_memory.icl.video_pilot"
TASKS = ("hang_mug_on_mug_rack", "load_plates_into_dish_rack")
ARMS = ("D0", "D1", "D2")
SEEDS = tuple(range(2100, 2110))
LANES = 2
TIMEOUT = 4 * 3600
EPISODE_TIMEOUT = 3600
read, write, log = native.read, native.write, native.log


def configure():
    native.ROOT = infra.ROOT = ROOT
    infra.MODULE = MODULE
    infra.Station = VideoStation


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def snapshot():
    roots = [native.MODEL, native.SIM / "abc-rigor", *(native.R / s for s in
             ("lifelong-icl-v1", "lifelong-icl-probe", "lifelong-icl-ceiling", "lifelong-icl-verify-probe")),
             native.R / "followup-01/run_card.py", native.R / "followup-01/reserve_v2.py",
             *(native.REPO / s for s in ("ora", "serving", "models"))]
    rows = {}
    for root in roots:
        if not root.exists():
            if root == native.REPO / "models":
                continue
            raise FileNotFoundError(root)
        for p in sorted(root.rglob("*") if root.is_dir() else [root]):
            if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts:
                rows[str(p)] = dict(bytes=p.stat().st_size, sha256=digest(p))
    return rows


class VideoStation(native.Station):
    def trial(self, wire, spec):
        # Native Station.trial remains the sole executor/evaluator. A local
        # budget override bounds collection/smoke; Stage B always receives 768.
        a = self.station
        capture, capture_started, budget = a.capture, a.capture_started, self.suite.budget
        first, frames = {}, []
        collect = spec["split"] == "collection"

        def record(cap):
            if not first:
                first["success"] = bool(cap.get("metrics", {}).get("success"))
            if collect:
                frames.append(np.ascontiguousarray(cap["images"][0].transpose(2, 0, 1)))
            return cap

        def recorded_capture(*args, **kwargs):
            return record(capture(*args, **kwargs))

        def recorded_started(*args, **kwargs):
            pending, out = capture_started(*args, **kwargs), Future()
            def done(f):
                try:
                    out.set_result(record(f.result()))
                except BaseException as exc:
                    out.set_exception(exc)
            pending.add_done_callback(done)
            return out

        a.capture, a.capture_started = recorded_capture, recorded_started
        self.suite.budget = lambda task: spec.get("chunk_cap", budget(task))
        try:
            result = super().trial(wire, spec)
        finally:
            a.capture, a.capture_started, self.suite.budget = capture, capture_started, budget
        result["initial_success"] = first["success"]
        if collect:
            # Captures: initial, each next-chunk observation, final. Keep one
            # per executed chunk, using its end observation for the last item.
            packed = frames[1:result["total_chunks"]+1]
            if len(packed) != result["total_chunks"] or not packed:
                raise RuntimeError("Missing per-chunk top camera frames")
            path = ROOT / "bank" / spec["task_id"] / f"B0-{spec['seed']}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(path)
            np.savez_compressed(path, frames=np.stack(packed), fps=np.array(6., dtype=np.float64))
            result.update(video_path=str(path.relative_to(ROOT)), video_sha256=digest(path),
                          video_frames=len(packed), camera="base_0_rgb (station top/index 0)", fps=6.)
        return result


def visual(key):
    x = np.frombuffer(b64decode(key["k_vis"]), dtype="<f2").astype(np.float32)
    return x / np.linalg.norm(x)


def select(bank, task, arm, key):
    target = task if arm == "D2" else TASKS[1-TASKS.index(task)]
    candidates = sorted((b for b in bank if b["task_id"] == target), key=lambda b: b["seed"])
    if len(candidates) != 5 or not all(b["final_success"] for b in candidates):
        raise RuntimeError("Video retrieval requires exactly five successful support experiences")
    scores = [float(visual(key) @ visual(b["key"])) for b in candidates]
    index = int(np.argmax(scores))
    return candidates[index], dict(method="initial-three-view-frozen-visual-cosine", candidate_seeds=[b["seed"] for b in candidates],
                                   scores=scores, selected_seed=candidates[index]["seed"], selected_task=target)


async def interact(ora, wire, spec, prompt, frame):
    from .experience_retriever import make_key
    from .video_content import inject

    initial = dict(initial_state=frame["state"],
                   initial_image_sha256=[hashlib.sha256(x).hexdigest() for x in frame["images"]])
    started = perf_counter()
    key, entry, retrieval = None, None, None
    if spec["split"] == "collection" or spec["arm"] != "D0":
        key = make_key(ora, prompt, frame["images"])
        ora.backend.policy.encoder._observation_layouts.clear()
        ora.backend.policy.encoder._positions.clear()
    if spec["arm"] != "D0":
        entry, retrieval = select(read(ROOT / "bank/index.json"), spec["task_id"], spec["arm"], key)
        if digest(ROOT / entry["video_path"]) != entry["video_sha256"]:
            raise RuntimeError("Selected experience bytes changed")
    retrieval_ms = (perf_counter()-started)*1000
    opened = await ora.open_motor(prompt, "", "think")
    hf, video = ora.stream.session, None
    update, changes, states, limit = None, 0, [], False
    try:
        if entry is not None:
            video = await inject(ora, frame, entry, ROOT)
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
    if reply["outcome"] is not None:
        raise RuntimeError("No experience-card writing in video pilot")
    tok = ora.backend.policy.tokenizer
    generated = [x for x in hf.trace if not x["prefill"]]
    texts = [tok.decode([i for i in t["ids"][1:] if i not in
             (hf.protocol.stop_token_id, hf.protocol.done_token_id)], skip_special_tokens=False)
             for t in generated if t["kind"] != "action"]
    stats = native.motion(states + [reply["last"]["state"]])
    result = dict(**initial, prompt=prompt, trace=hf.trace, **opening_metrics(generated, tok, hf.protocol.stop_token_id),
                  reset_open=opened, reset_close=ended, reset=opened["fresh"] and ended["released"],
                  peak_gib=ended["peak_allocated_gib"], peak_reserved_gib=ended["peak_reserved_gib"],
                  video=video, retrieval=retrieval, retrieval_ms=retrieval_ms, key=key,
                  demo_path=None if entry is None else entry["video_path"],
                  demo_sha256=None if entry is None else entry["video_sha256"],
                  prefill_ms=hf.prefill_ms, prompt_updates=changes, reasoning_turns=len(texts),
                  reasoning_tokens=sum(len(t["ids"]) for t in generated if t["kind"] != "action"),
                  final_think=texts[-1] if texts else "", motion=stats, regrasp_count=sum(stats["closes"]))
    wire.send(result)
    ora.native.torch.cuda.empty_cache()


async def policy(fd):
    import torch
    from .cot_injector import FrozenOra
    torch.cuda.set_per_process_memory_fraction(34*(1 << 30)/torch.cuda.mem_get_info()[1])
    ora = FrozenOra(native.MODEL)
    try:
        with Connection(fd) as wire:
            wire.send(dict(ready=True))
            while job := infra.receive(wire, TIMEOUT):
                await interact(ora, wire, **job)
    finally:
        ora.shutdown()


def lane(fd):
    with Connection(fd) as ctl, infra.policy_worker() as (wire, ready):
        world = infra.make_station()
        if any(world.suite.budget(t) != 768 for t in TASKS):
            raise RuntimeError("Unexpected native budget")
        try:
            ctl.send(ready)
            while spec := infra.receive(ctl, TIMEOUT):
                log("start", spec)
                ctl.send(world.trial(wire, spec))
        finally:
            world.station.close()


@contextmanager
def pool(stage):
    env = dict(os.environ, PYTHONPATH=f"{native.SIM}/layout:{native.SIM}/abc-rigor:{native.REPO}",
               ORA_RUNTIME=str(native.R), ORA_REPO=str(native.REPO), PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               ABC_PREFETCH="0", ABC_MJB_CACHE="0", ABC_SIM_CACHE_DIR=str(ROOT / "cache"),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2",
               TMPDIR=str(ROOT / "tmp"), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    (ROOT / "tmp").mkdir(exist_ok=True)
    wires, jobs = [], []
    try:
        for gpu in native.GPUS:
            parents, children = zip(*(Pipe() for _ in range(LANES)))
            wires.extend(parents)
            fds = tuple(c.fileno() for c in children)
            with (ROOT / "logs" / f"{stage}-gpu{gpu}.log").open("ab") as output:
                jobs.append(subprocess.Popen(["python3", "followup-01/run_card.py", str(gpu), native.STATION,
                             "-Bu", "-m", MODULE, "card", *map(str, fds)], cwd=native.R, env=env,
                             pass_fds=fds, stdout=output, stderr=subprocess.STDOUT, start_new_session=True))
            for child in children:
                child.close()
        deadline = monotonic()+1800
        for w in wires:
            if infra.receive(w, max(0, deadline-monotonic())) != dict(ready=True):
                raise RuntimeError("Worker readiness mismatch")
        yield wires, jobs
    finally:
        for w in wires:
            try:
                w.send(None)
            except (OSError, EOFError):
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
        write(ROOT / f"{stage}-card-exits.json", [p.returncode for p in jobs])
        log("card exits", [p.returncode for p in jobs])


def dispatch(wires, jobs, rows):
    queue, free, busy, results = deque(), list(wires), {}, []
    for spec in rows:
        path = native.destination(spec)
        if path.exists():
            row = read(path)
            if any(row.get(k) != v for k, v in spec.items()) or not row["reset"]:
                raise RuntimeError(f"Cannot reuse mismatched completed row: {path}")
            results.append(row)
        else:
            queue.append(spec)
    started = monotonic()
    while queue or busy:
        if monotonic()-started > TIMEOUT or any(monotonic()-t > EPISODE_TIMEOUT for _, t in busy.values()):
            raise TimeoutError("Owned video experiment exceeded hard timeout")
        if any(p.poll() is not None for p in jobs):
            raise RuntimeError("Card exited; inspect retained logs")
        while free and queue:
            w, spec = free.pop(), queue.popleft()
            busy[w] = spec, monotonic()
            w.send(spec)
        for w in wait(busy, timeout=5):
            row = infra.receive(w, 1)
            spec, _ = busy.pop(w)
            if any(row.get(k) != v for k, v in spec.items()) or not row["reset"]:
                raise RuntimeError("Returned cell or full session reset mismatch")
            write(native.destination(row), row)
            results.append(row)
            free.append(w)
            log("complete", len(results), "/", len(rows), row["split"], row["task_id"], row["arm"],
                row["seed"], "success", row["final_success"], "chunks", row["total_chunks"],
                "peak GiB", round(row["peak_gib"], 2), "wall", round(row["wall_s"], 1))
    return results


def candidates(sha):
    result = {}
    for task in TASKS:
        rows = []
        for seed in range(1000, 1020):
            path = native.R / "lifelong-icl-v1/support" / task / f"B0-{seed}.json"
            source = read(path)
            if source["final_success"]:
                rows.append(dict(task_id=task, arm="D0", seed=seed, sha=sha, split="collection",
                                 source=str(path), source_sha256=digest(path),
                                 source_sustained_success_chunk=source["sustained_success_chunk"],
                                 chunk_cap=min(source["total_chunks"], source["sustained_success_chunk"]+18)))
        if len(rows) < 5:
            raise RuntimeError(f"Fewer than five known Support successes: {task}")
        result[task] = rows
    return result


def design(sha):
    rows = []
    for task in TASKS:
        for seed in SEEDS:
            order = ARMS[seed % 3:] + ARMS[:seed % 3]
            rows.extend(dict(task_id=task, seed=seed, arm=arm, sha=sha, split="episodes") for arm in order)
    return rows


def stage_a(sha, wires, jobs):
    options = candidates(sha)
    chosen, attempted = {t: [] for t in TASKS}, {t: 0 for t in TASKS}
    while any(len(chosen[t]) < 5 for t in TASKS):
        batch = []
        for task in TASKS:
            count = 5-len(chosen[task])
            batch.extend(options[task][attempted[task]:attempted[task]+count])
            attempted[task] += count
        if not batch:
            raise RuntimeError("Support successes exhausted before collecting a pure-success bank")
        for row in dispatch(wires, jobs, batch):
            if row["final_success"]:
                chosen[row["task_id"]].append(row)
            else:
                log("collection rejected", row["task_id"], row["seed"], "not final successful")
    bank = [r for task in TASKS for r in sorted(chosen[task], key=lambda r: r["seed"])]
    write(ROOT / "bank/index.json", bank)
    smoke = [dict(task_id=t, arm="D2", seed=9000, split="smoke", sha=sha, chunk_cap=24) for t in TASKS]
    rows = dispatch(wires, jobs, smoke)
    passed = all(r["reset"] and r["opening_clean"] and r["total_chunks"] == 24
                 and r["termination"] == "chunk_budget" and r["video"]["video_tokens"] <= 6144
                 and r["peak_gib"] < 34 for r in rows)
    gate = dict(passed=passed, sha=sha, bank_entries=len(bank), smoke_episodes=len(rows), lanes_per_gpu=LANES,
                peaks_gib=[r["peak_gib"] for r in rows], video_tokens=[r["video"]["video_tokens"] for r in rows],
                resident_after_chat=[r["video"]["resident_after_chat"] for r in rows],
                opening_chat_ms=[r["video"]["opening_chat_ms"] for r in rows],
                bank_index_sha256=digest(ROOT / "bank/index.json"), smoke_chunks=24)
    write(ROOT / "stage_a_gate.json", gate)
    log("Stage A gate", gate)
    if not passed:
        raise RuntimeError("Stage A gate failed; Stage B prohibited until reviewed and fixed")


def run(sha, stage):
    if sys.platform != "linux" or native.REPO != ROOT / "src":
        raise RuntimeError("Amax independent checkout only")
    if subprocess.check_output(["git", "-C", native.REPO, "rev-parse", "HEAD"], text=True).strip() != sha:
        raise RuntimeError("Amax HEAD differs from pushed SHA")
    if subprocess.check_output(["git", "-C", native.REPO, "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Execution checkout is dirty")
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    with (ROOT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before_path = ROOT / "frozen_before.json"
        before = snapshot()
        if before_path.exists():
            if before != read(before_path):
                raise RuntimeError("Frozen inputs changed since initial inventory")
        else:
            write(before_path, before)
        write(ROOT / f"{stage}-gpu-before.json", infra.gpu_status())
        try:
            with pool(stage) as (wires, jobs):
                if stage == "stage-a":
                    stage_a(sha, wires, jobs)
                elif stage == "stage-b":
                    gate = read(ROOT / "stage_a_gate.json")
                    if not gate["passed"] or gate["sha"] != sha or gate["bank_index_sha256"] != digest(ROOT / "bank/index.json"):
                        raise RuntimeError("Unverified Stage A or bank changed")
                    manifest = dict(sha=sha, rows=design(sha), tasks=TASKS, seeds=SEEDS, arms=ARMS,
                                    budget=768, policy_seed=0, lanes_per_gpu=LANES, video_token_budget=6144,
                                    max_fps=6., model=str(native.MODEL), stage_a_gate=gate)
                    if (ROOT / "manifest.json").exists() and read(ROOT / "manifest.json") != manifest:
                        raise RuntimeError("Pilot manifest differs")
                    write(ROOT / "manifest.json", manifest)
                    dispatch(wires, jobs, manifest["rows"])
                else:
                    raise ValueError(stage)
        finally:
            after = snapshot()
            write(ROOT / "frozen_after.json", after)
            differences = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
            write(ROOT / "freeze_check.json", dict(unchanged=not differences, differences=differences))
            for _ in range(120):
                status = infra.gpu_status()
                if all(status.get(g) == 79872 for g in native.GPUS):
                    break
                sleep(1)
            restored = all(status.get(g) == 79872 for g in native.GPUS)
            write(ROOT / "gpu_after.json", dict(memory_mib=status, restored=restored))
            log("frozen differences", differences, "GPU", status)
        if differences or not restored:
            raise RuntimeError("Freeze or GPU restoration verification failed")


if __name__ == "__main__":
    configure()
    mode, *args = sys.argv[1:]
    if mode in ("stage-a", "stage-b"):
        run(args[0], mode)
    elif mode == "card":
        infra.card(list(map(int, args)))
    elif mode == "lane":
        lane(int(args[0]))
    elif mode == "policy":
        asyncio.run(policy(int(args[0])))
    else:
        raise ValueError(mode)
