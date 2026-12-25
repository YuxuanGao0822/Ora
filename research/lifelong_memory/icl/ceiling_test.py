"""Step 2 fixed-literal closed-loop test. Execute only in the Amax checkout."""
from __future__ import annotations

import asyncio
from collections import deque
import hashlib
from multiprocessing.connection import Connection, wait
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from . import lifelong_runner as native
from . import opening_probe as infrastructure
from .opening_probe_spec import injection, opening_metrics, token_audit

ROOT = native.R / "lifelong-icl-ceiling"
MODULE = "research.lifelong_memory.icl.ceiling_test"
TASKS = ("hang_mug_on_mug_rack", "sweep_away_paper_scraps_from_table", "load_plates_into_dish_rack")
ARMS = ("C0", "C1", "C2")
SEEDS = range(2100, 2120)
PROBE_ARMS = dict(zip(ARMS, ("P0", "P4", "P5")))
HARD_TIMEOUT = 8 * 3600
EPISODE_TIMEOUT = 3600


def configure():
    # Reuse the audited process pool, station initialization flock and native
    # closed loop verbatim, redirecting every output to this independent root.
    native.ROOT = ROOT
    infrastructure.ROOT = ROOT
    infrastructure.MODULE = MODULE
    infrastructure.Station = CeilingStation


class CeilingStation(native.Station):
    def trial(self, wire, spec):
        capture = self.station.capture
        first = {}

        def recorded_capture(*args, **kwargs):
            cap = capture(*args, **kwargs)
            if not first:
                first["success"] = bool(cap.get("metrics", {}).get("success"))
            return cap

        self.station.capture = recorded_capture
        try:
            result = super().trial(wire, spec)
            result["initial_success"] = first["success"]
            return result
        finally:
            self.station.capture = capture


def design(sha):
    rows = []
    for task in TASKS:
        for seed in SEEDS:
            order = ARMS[seed % 3:] + ARMS[:seed % 3]
            rows.extend(dict(task_id=task, seed=seed, arm=arm, sha=sha,
                             split="episodes", injection="user_suffix") for arm in order)
    return rows


def destination(row):
    return ROOT / "episodes" / row["task_id"] / f"{row['arm']}-{row['seed']}.json"


async def interact(ora, wire, spec, prompt, frame):
    """Native action/observation relay; no retrieval, writing or privileged input."""
    tok = ora.backend.policy.tokenizer
    form = injection(spec["task_id"], PROBE_ARMS[spec["arm"]], prompt)
    initial = dict(initial_state=frame["state"],
                   initial_image_sha256=[hashlib.sha256(x).hexdigest() for x in frame["images"]])
    opened = await ora.open_motor(form["effective_prompt"], form["prefix"], "think")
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
            reply = infrastructure.receive(wire, EPISODE_TIMEOUT)
            if "outcome" in reply:
                break
            frame, update = reply["frame"], reply["update"]
    finally:
        ended = await ora.close_episode()
    if reply["outcome"] is not None:
        raise RuntimeError("Ceiling trial must never request experience writing")
    thoughts, lengths = [], []
    for turn in hf.trace:
        if turn["prefill"] or turn["kind"] == "action":
            continue
        ids = [i for i in turn["ids"][1:] if i not in (hf.protocol.stop_token_id, hf.protocol.done_token_id)]
        if ids:
            thoughts.append(tok.decode(ids, skip_special_tokens=True).strip())
            lengths.append(len(ids))
    stats = native.motion(states + [reply["last"]["state"]])
    result = dict(**form, **initial, prompt=prompt,
                  **opening_metrics(hf.trace, tok, hf.protocol.stop_token_id),
                  trace=hf.trace, prefill_ms=hf.prefill_ms, prompt_updates=changes,
                  reasoning_turns=len(thoughts), reasoning_tokens=sum(lengths),
                  final_think=thoughts[-1] if thoughts else "", done=ora.done,
                  reset_open=opened, reset_close=ended, reset=opened["fresh"] and ended["released"],
                  kv_layers=opened["kv_layers"], gdn_layers=opened["gdn_layers"],
                  peak_gib=ended["peak_allocated_gib"], motion=stats, regrasp_count=sum(stats["closes"]),
                  **{f + "_tokens": len(tok.encode(form[f], add_special_tokens=False))
                     for f in ("prefix", "suffix", "note")})
    wire.send(result)
    ora.native.torch.cuda.empty_cache()


async def policy(fd):
    from .cot_injector import FrozenOra
    ora = FrozenOra(native.MODEL)
    try:
        with Connection(fd) as wire:
            wire.send(dict(ready=True, tokens=token_audit(ora.backend.policy.tokenizer)))
            while job := infrastructure.receive(wire, HARD_TIMEOUT):
                await interact(ora, wire, **job)
    finally:
        ora.shutdown()


def lane(fd):
    with Connection(fd) as ctl, infrastructure.policy_worker() as (wire, ready):
        world = infrastructure.make_station()
        if any(world.suite.budget(task) != 768 for task in TASKS):
            raise RuntimeError("Unexpected official task budget")
        try:
            ctl.send(ready)
            while spec := infrastructure.receive(ctl, HARD_TIMEOUT):
                native.log("start", spec)
                ctl.send(world.trial(wire, spec))
        finally:
            world.station.close()


def frozen_snapshot():
    rows = infrastructure.frozen_snapshot()
    # Step 1 is also immutable, including its existing checkout and evidence.
    root = native.R / "lifelong-icl-probe"
    for p in sorted(root.rglob("*")):
        if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts:
            continue
        h = hashlib.sha256()
        with p.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                h.update(block)
        rows[str(p)] = dict(bytes=p.stat().st_size, sha256=h.hexdigest())
    return rows


def pending(rows):
    remaining = []
    for spec in rows:
        path = destination(spec)
        if not path.exists():
            remaining.append(spec)
            continue
        row = native.read(path)
        chunks = ROOT / "chunk_log" / path.relative_to(ROOT)
        if any(row.get(k) != v for k, v in spec.items()) or not row.get("reset") or not chunks.exists():
            raise RuntimeError(f"Cannot resume unverified completed cell: {path}")
        trace = native.read(chunks)
        if len(trace) != row["total_chunks"] or row["budget"] != 768:
            raise RuntimeError(f"Invalid completed cell: {path}")
    return remaining


def run(sha):
    if sys.platform != "linux" or native.R != Path("/data1/workspace/gaoyuxuan2/ora-runtime"):
        raise RuntimeError("Amax-only execution")
    expected = ROOT / "src"
    if native.REPO != expected or subprocess.check_output(
            ["git", "-C", expected, "rev-parse", "HEAD"], text=True).strip() != sha:
        raise RuntimeError("Wrong checkout or server HEAD differs from pushed SHA")
    if subprocess.check_output(["git", "-C", expected, "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Execution checkout must be clean")
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    # A controller lease prevents accidental concurrent resume controllers.
    import fcntl
    with (ROOT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(sha)


def execute(sha):
    rows = design(sha)
    manifest = dict(sha=sha, rows=rows, model=str(native.MODEL), abc=str(native.SIM / "abc-rigor"),
                    gpus=native.GPUS, lanes=15, policy_seed=0, budget=768,
                    arms=PROBE_ARMS, support_seeds=[1000,1019], query_seeds=[2100,2119])
    if (ROOT / "manifest.json").exists():
        prior = native.read(ROOT / "manifest.json")
        if prior["rows"] != rows or prior["sha"] != sha:
            raise RuntimeError("Resume requires identical design and single run SHA")
        before = native.read(ROOT / "frozen_before.json")
        if frozen_snapshot() != before:
            raise RuntimeError("Frozen inputs changed before resume")
    else:
        native.write(ROOT / "manifest.json", manifest)
        before = frozen_snapshot()
        native.write(ROOT / "frozen_before.json", before)
        native.write(ROOT / "gpu_before.json", infrastructure.gpu_status())
    remaining = pending(rows)
    native.log("remaining", len(remaining), "of", len(rows), "SHA", sha)
    start = monotonic()
    try:
        if remaining:
            with infrastructure.pool(start + 1800) as (wires, jobs):
                queue, busy, free = deque(remaining), {}, list(wires)
                while queue or busy:
                    now = monotonic()
                    if now - start > HARD_TIMEOUT or any(now-t > EPISODE_TIMEOUT for _, t in busy.values()):
                        raise TimeoutError("Ceiling hard timeout; terminating owned worker groups")
                    if any(p.poll() is not None for p in jobs):
                        raise RuntimeError("GPU worker exited; inspect logs before resuming")
                    while free and queue:
                        w = free.pop()
                        spec = queue.popleft()
                        busy[w] = spec, monotonic()
                        w.send(spec)
                    for w in wait(busy, timeout=5):
                        row = infrastructure.receive(w, 1)
                        spec, _ = busy.pop(w)
                        if any(row[k] != v for k, v in spec.items()) or not row["reset"]:
                            raise RuntimeError("Wrong cell or unsuccessful reset")
                        native.write(destination(row), row)
                        free.append(w)
                        native.log("complete", len(rows)-len(queue)-len(busy), "/", len(rows),
                                   row["task_id"], row["arm"], row["seed"],
                                   "success", row["final_success"], "chunks", row["total_chunks"],
                                   "wall", round(row["wall_s"], 1))
    finally:
        after = frozen_snapshot()
        native.write(ROOT / "frozen_after.json", after)
        differences = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
        native.write(ROOT / "freeze_check.json", dict(unchanged=not differences, differences=differences))
        for _ in range(120):
            status = infrastructure.gpu_status()
            if all(status.get(g) == 79872 for g in native.GPUS):
                break
            sleep(1)
        restored = all(status.get(g) == 79872 for g in native.GPUS)
        native.write(ROOT / "gpu_after.json", dict(memory_mib=status, restored=restored))
        native.log("frozen changes", differences, "GPU memory", status)
    if differences or not restored or pending(rows):
        raise RuntimeError("Completion/freeze/reservation check failed")
    native.log("Step 2 rollouts complete; no subsequent stage scheduled")


if __name__ == "__main__":
    configure()
    mode, *args = sys.argv[1:]
    if mode == "run":
        run(args[0])
    elif mode == "card":
        infrastructure.card(list(map(int, args)))
    elif mode == "lane":
        lane(int(args[0]))
    elif mode == "policy":
        asyncio.run(policy(int(args[0])))
    elif mode == "test":
        import unittest
        unittest.main(module=None, argv=[sys.argv[0],
                      "research.lifelong_memory.icl.test_ceiling_test",
                      "research.lifelong_memory.icl.test_ceiling_audit",
                      "research.lifelong_memory.icl.test_opening_probe", "-v"])
    else:
        raise ValueError(mode)
