"""Stage 4.0: Self-Generated Full-Trajectory & Visual-Motor Memory Bank Collector (ABC-Native).

Supports phased collection matching the revised Wave 4 roadmap:
  - `--scope pilot`: sweep_away_paper_scraps_from_table ONLY (60 env seeds 1000..1059 x 2 policy seeds {0,1} = 120 rollouts)
  - `--scope full` : All 3 training tasks (3 x 60 env seeds x 2 policy seeds = 360 rollouts)
                     + Held-out unseen task bank (turn_mug_right_side_up, 30 env seeds x 1 policy seed = 30 rollouts, NEVER trained!)

Note on seed provenance: env seeds 1000..1019 overlap earlier V1 Support exploration (policy_seed=0)
and are logged explicitly in manifest/metadata; Dev eval uses 2200..2212,2214..2220 and untouched
Final Test seeds are reserved at 2400..2419.

Uses physics-safe early termination ONLY after 30 consecutive chunks (5.0 s) where BOTH
official simulator success=True AND robot combined arm motion < 2 cm over last 20 chunks.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict, deque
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

import numpy as np

from ..icl import lifelong_runner as native
from ..icl import opening_probe as infra
from ..icl.opening_probe_spec import opening_metrics
from ..icl_v2.retriever import make_key

ROOT = native.R / "lifelong-wave4-mem"
MODULE = "research.lifelong_memory.wave4_mem.collect"

TRAIN_ENV_SEEDS = tuple(range(1000, 1060))       # 60 env seeds (1000..1019 overlapped earlier Support)
TRAIN_POLICY_SEEDS = (0, 1)                      # 2 policy seeds -> 120 rollouts per task
PILOT_TASKS = ("sweep_away_paper_scraps_from_table",)
FULL_TRAIN_TASKS = (
    "sweep_away_paper_scraps_from_table",
    "hang_mug_on_mug_rack",
    "load_plates_into_dish_rack",
)
HELDOUT_BANK_TASKS = ("turn_mug_right_side_up",)
HELDOUT_ENV_SEEDS = tuple(range(1000, 1030))

STABLE_WIN_CHUNKS = 30
STABLE_IDLE_WINDOW = 20
STABLE_IDLE_PATH_M = 0.02
POST_WIN_MARGIN = 15
FAIL_MAX_CHUNKS = 160
DEMO_NUM_FRAMES = 16
HARD_TIMEOUT = 8 * 3600
EPISODE_TIMEOUT = 3600


def configure():
    native.ROOT = ROOT
    infra.ROOT = ROOT
    infra.MODULE = MODULE
    infra.Station = CollectStation


def traj_dir(task_id: str, seed: int, policy_seed: int) -> Path:
    return ROOT / "trajs" / task_id / f"seed-{seed}-p{policy_seed}"


def meta_path(task_id: str, seed: int, policy_seed: int) -> Path:
    return traj_dir(task_id, seed, policy_seed) / "meta.json"


def _is_idle(states: list[list[float]]) -> bool:
    if len(states) < STABLE_IDLE_WINDOW + 1:
        return False
    w = np.asarray(states[-(STABLE_IDLE_WINDOW + 1):], dtype=np.float32).reshape(-1, 2, 10)
    path = float(np.linalg.norm(np.diff(w[:, :, :3], axis=0), axis=2).sum())
    closed = w[:, :, 9] >= 0.5
    flips = int((closed[:-1] != closed[1:]).sum())
    return path < STABLE_IDLE_PATH_M and flips == 0


class CollectStation(native.Station):
    def trial(self, wire, spec):
        task = spec["task_id"]
        seed = int(spec["seed"])
        pseed = int(spec["policy_seed"])
        a, suite = self.station, self.suite
        try:
            info = a.reset(seed, task)
        except Exception as exc:
            native.log("skip_bad_seed", task, seed, pseed, type(exc).__name__, str(exc)[:160])
            return dict(**spec, skipped=True, error=f"{type(exc).__name__}: {exc}", reset=True)

        cap = a.capture(jpeg=self.jpeg)
        initial = native.policy_input(cap)
        live = cap.get("prompt") or info["prompt"]
        prompt = suite.resolve_prompt(task, info["prompt"], suite.cfg.get("prompt_overrides", {}).get(task))
        budget = suite.budget(task)
        trace = []
        states = [initial["state"]]
        start, clock0 = perf_counter(), a.clock

        def completed(index, future):
            metric = future.result()
            trace.append(dict(
                chunk=index, success=bool(metric.get("success")),
                wall_s=perf_counter() - start, physical_s=a.clock - clock0,
                progress={k: int(metric[k]) for k in native.PROGRESS if k in metric},
            ))

        wire.send(dict(spec=spec, prompt=prompt, frame=initial))
        job = None
        reason = "chunk_budget"
        consec_win = 0
        for chunk in range(1, budget + 1):
            actions, limit = wire.recv()
            if actions is None:
                reason = "token_limit" if limit else "task_done"
                a.drain()
                break
            job = a.submit(actions, speed=1.0, lookahead=chunk < budget)
            job.done.add_done_callback(lambda f, idx=chunk: completed(idx, f))
            if chunk < budget:
                cap = a.capture_started(job, self.jpeg).result()
                frame = native.policy_input(cap)
                states.append(frame["state"])
                if trace and trace[-1]["success"]:
                    consec_win += 1
                else:
                    consec_win = 0
                if consec_win >= STABLE_WIN_CHUNKS and _is_idle(states):
                    reason = "early_stable_win"
                    a.drain()
                    break
                new = cap.get("prompt") or live
                wire.send(dict(frame=frame, update=new if new != live else None))
                live = new
            if chunk % 250 == 0:
                native.log("collect", task, seed, f"p{pseed}", chunk, round(perf_counter() - start, 1))

        if job:
            job.done.result()
        wall = perf_counter() - start
        final = native.policy_input(a.capture(jpeg=self.jpeg)) if job else initial
        times = native.completion(trace, limit)
        if not trace and reason == "task_done":
            times["final_success"] = bool(cap["metrics"].get("success"))
        outcome = dict(
            success=times["final_success"],
            ever_success=times["ever_success"],
            first_success_chunk=times["first_success_chunk"],
            sustained_success_chunk=times["sustained_success_chunk"],
            total_chunks=len(trace),
            termination=reason,
            wall_s=wall,
            budget=budget,
            abc=suite.cfg["abc_rigor"],
            progress=trace[-1]["progress"] if trace else {},
        )
        wire.send(dict(outcome=outcome, last=final))
        result = wire.recv()
        result.update(**spec, **times, abc=suite.cfg["abc_rigor"], budget=budget,
                      termination=reason, total_chunks=len(trace), wall_s=wall,
                      progress=outcome["progress"], skipped=False,
                      overlaps_v1_support=(1000 <= seed <= 1019))
        out_dir = traj_dir(task, seed, pseed)
        out_dir.mkdir(parents=True, exist_ok=True)
        for label, obs in (("initial", initial), ("final", final)):
            for idx, jpg in enumerate(obs["images"]):
                (out_dir / f"{label}-{idx}.jpg").write_bytes(jpg)
        native.write(out_dir / "chunk_log.json", trace)
        native.write(meta_path(task, seed, pseed), result)
        return result


def reconstruct_generated(kind: str, ids: list[int], fired: bool, protocol, newline_id: int, terminal_id: int, terminal_b_id: int) -> list[int]:
    """Reconstruct exact full HFSession._generate token list (consumed = len - 1)."""
    if kind == "action":
        return [*ids, protocol.stop_token_id, newline_id, terminal_b_id if fired else terminal_id]
    if kind == "text":
        return [*ids, newline_id, terminal_id]
    return list(ids)


async def interact_collect(ora, wire, spec: dict, prompt: str, frame: dict):
    import torch
    from ora.robot.protocol import decode_jpeg_rgb

    p = ora.backend.policy
    tok = p.tokenizer
    task = spec["task_id"]
    seed = int(spec["seed"])
    pseed = int(spec["policy_seed"])
    initial_state = frame["state"]
    initial_sha = [hashlib.sha256(x).hexdigest() for x in frame["images"]]

    # V2.1 spatial-grid visual retrieval key at t=0
    key = make_key(ora, prompt, frame["images"])
    p.encoder._observation_layouts.clear()
    p.encoder._positions.clear()

    # Pass explicit policy_seed so pseed=0 and pseed=1 produce distinct sampled rollouts!
    opened = await ora.start(prompt, pseed)
    hf = ora.stream.session
    chunk_frames = {}
    turn_records = []
    update, changes, states, limit = None, 0, [], False
    chunk_idx = 0
    seen_trace = 0
    try:
        while True:
            chunk_idx += 1
            states.append(frame["state"])
            chunk_frames[chunk_idx] = dict(images=tuple(frame["images"]), state=list(frame["state"]))
            try:
                if update:
                    await ora.relay(update, frame)
                    changes += 1
                    seen_trace = len(hf.trace)
                answer = await ora.step(**frame)
                actions = answer["actions"]
            except RuntimeError as exc:
                if "context budget exhausted" not in str(exc):
                    raise
                actions, limit = None, True

            while seen_trace < len(hf.trace):
                tr = hf.trace[seen_trace]
                seen_trace += 1
                if tr.get("prefill") or tr.get("chat"):
                    continue
                full_gen = reconstruct_generated(
                    tr["kind"], tr["ids"], bool(tr["fired"]),
                    hf.protocol, hf.cfg.newline_token_id, hf.terminal_id, hf.terminal_b_id,
                )
                turn_records.append(dict(
                    turn_idx=len(turn_records),
                    chunk_idx=chunk_idx,
                    kind=tr["kind"],
                    generated=full_gen,
                    forced_opening=(len(turn_records) == 0),
                    fired=bool(tr["fired"]),
                    evicted=(tr["kind"] == "action"),
                ))

            wire.send((actions, limit))
            reply = infra.receive(wire, EPISODE_TIMEOUT)
            if "outcome" in reply:
                break
            frame, update = reply["frame"], reply["update"]
    finally:
        om = opening_metrics(hf.trace, tok, hf.protocol.stop_token_id)
        ended = await ora.close_episode()

    outcome = reply["outcome"]
    out_dir = traj_dir(task, seed, pseed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Strictly official terminal success (NEVER ever_success alone) decides BC target cutoff
    fsc = outcome["first_success_chunk"]
    if outcome["success"] and fsc is not None:
        max_save_chunk = min(chunk_idx, int(fsc) + POST_WIN_MARGIN)
    else:
        max_save_chunk = min(chunk_idx, FAIL_MAX_CHUNKS)

    kept_turns = [t for t in turn_records if t["chunk_idx"] <= max_save_chunk]
    kept_chunks = sorted({t["chunk_idx"] for t in kept_turns})
    obs_pack = {c: chunk_frames[c] for c in kept_chunks if c in chunk_frames}

    tmp_pt = out_dir / ".turns.pt.tmp"
    torch.save(dict(
        task_id=task, seed=seed, policy_seed=pseed, prompt=prompt,
        final_success=bool(outcome["success"]),
        first_success_chunk=fsc,
        max_save_chunk=max_save_chunk,
        obs_by_chunk=obs_pack,
        turns=kept_turns,
    ), tmp_pt)
    tmp_pt.replace(out_dir / "turns.pt")

    # Save compact 16-frame overhead RGB demo video (uint8 TCHW) for verified wins
    has_demo_video = False
    if outcome["success"] and kept_chunks:
        demo_end = min(chunk_idx, int(fsc) + 10) if fsc is not None else chunk_idx
        avail = sorted(c for c in chunk_frames if c <= demo_end)
        if avail:
            idxs = np.linspace(0, len(avail) - 1, min(DEMO_NUM_FRAMES, len(avail))).round().astype(int).tolist()
            chosen = [avail[i] for i in dict.fromkeys(idxs)]
            base_shape = ora.native.SHAPES[0]
            imgs = [decode_jpeg_rgb(chunk_frames[c]["images"][0], base_shape) for c in chosen]
            arr = np.stack(imgs, axis=0).transpose(0, 3, 1, 2).astype(np.uint8)
            tmp_npz = out_dir / ".demo_frames.tmp.npz"
            np.savez_compressed(tmp_npz, frames=arr, chunk_indices=np.asarray(chosen, dtype=np.int32))
            tmp_npz.replace(out_dir / "demo_frames.npz")
            has_demo_video = True

    stats = native.motion(states + [reply["last"]["state"]])
    result = dict(
        initial_state=initial_state,
        initial_image_sha256=initial_sha,
        prompt=prompt,
        key=key,
        **om,
        prompt_updates=changes,
        saved_chunks=len(kept_chunks),
        saved_turns=len(kept_turns),
        has_demo_video=has_demo_video,
        done=ora.done,
        reset=opened["fresh"] and ended["released"],
        kv_layers=opened["kv_layers"],
        gdn_layers=opened["gdn_layers"],
        peak_gib=ended["peak_allocated_gib"],
        motion=stats,
    )
    wire.send(result)
    ora.native.torch.cuda.empty_cache()


async def collect_policy(fd: int):
    from ..icl.cot_injector import FrozenOra

    ora = FrozenOra(native.MODEL)
    try:
        with Connection(fd) as wire:
            wire.send(dict(ready=True))
            while job := infra.receive(wire, HARD_TIMEOUT):
                await interact_collect(ora, wire, **job)
    finally:
        ora.shutdown()


def collect_lane(fd: int):
    with Connection(fd) as ctl, infra.policy_worker() as (wire, ready):
        world = CollectStation()
        try:
            ctl.send(ready)
            while spec := infra.receive(ctl, HARD_TIMEOUT):
                native.log("start", spec["task_id"], spec["seed"], f"p{spec['policy_seed']}")
                ctl.send(world.trial(wire, spec))
        finally:
            world.station.close()


@contextmanager
def collect_pool(deadline: float):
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
            with (ROOT / "logs" / f"collect-gpu{gpu}.log").open("ab") as out:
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


def build_design(sha: str, scope: str) -> list[dict]:
    rows = []
    if scope == "pilot":
        for seed in TRAIN_ENV_SEEDS:
            for pseed in TRAIN_POLICY_SEEDS:
                rows.append(dict(task_id=PILOT_TASKS[0], seed=seed, policy_seed=pseed, arm="B0", split="train", sha=sha))
        return rows
    if scope == "full":
        for seed in TRAIN_ENV_SEEDS:
            for pseed in TRAIN_POLICY_SEEDS:
                for task in FULL_TRAIN_TASKS:
                    rows.append(dict(task_id=task, seed=seed, policy_seed=pseed, arm="B0", split="train", sha=sha))
        for seed in HELDOUT_ENV_SEEDS:
            for task in HELDOUT_BANK_TASKS:
                rows.append(dict(task_id=task, seed=seed, policy_seed=0, arm="B0", split="heldout_bank", sha=sha))
        return rows
    raise ValueError(f"Unknown scope: {scope}")


def build_bank_index() -> dict:
    """Index all collected trajectories across tasks, sorted strictly chronologically by (seed, policy_seed)."""
    by_task = defaultdict(list)
    traj_root = ROOT / "trajs"
    if traj_root.exists():
        for mp in sorted(traj_root.glob("*/*/meta.json")):
            d = native.read(mp)
            if d.get("skipped") or not d.get("reset"):
                continue
            td = mp.parent
            by_task[d["task_id"]].append(dict(
                task_id=d["task_id"],
                seed=int(d["seed"]),
                policy_seed=int(d.get("policy_seed", 0)),
                role=d.get("split", "train"),
                prompt=d["prompt"],
                final_success=bool(d["final_success"]),
                ever_success=bool(d["ever_success"]),
                first_success_chunk=d.get("first_success_chunk"),
                saved_turns=int(d.get("saved_turns", 0)),
                has_demo_video=bool(d.get("has_demo_video")) and (td / "demo_frames.npz").exists(),
                overlaps_v1_support=bool(d.get("overlaps_v1_support", False)),
                key=d["key"],
                traj_dir=str(td.relative_to(ROOT)),
            ))
    for t in by_task:
        by_task[t].sort(key=lambda x: (x["seed"], x["policy_seed"]))
    summary = {
        t: dict(
            total=len(xs),
            wins=sum(x["final_success"] for x in xs),
            demos=sum(x["has_demo_video"] for x in xs),
            fails=sum(not x["final_success"] for x in xs),
            unique_win_scenes=len({x["seed"] for x in xs if x["final_success"]}),
        )
        for t, xs in by_task.items()
    }
    index = dict(summary=summary, tasks=dict(by_task))
    native.write(ROOT / "bank_index.json", index)
    native.log("BANK_INDEX_SUMMARY:", json.dumps(summary, ensure_ascii=False))
    return index


def run_collect(sha: str, scope: str = "pilot"):
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    with (ROOT / "collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = build_design(sha, scope)
        native.write(ROOT / f"collect_manifest_{scope}.json", dict(sha=sha, scope=scope, total=len(rows)))
        remaining = [
            r for r in rows
            if not (meta_path(r["task_id"], r["seed"], r["policy_seed"]).exists()
                    and native.read(meta_path(r["task_id"], r["seed"], r["policy_seed"])).get("reset"))
        ]
        native.log(f"Stage 4.0 collect ({scope}): remaining {len(remaining)} of {len(rows)}")
        start = monotonic()
        try:
            if remaining:
                with collect_pool(start + 1800) as (wires, jobs):
                    queue, busy, free = deque(remaining), {}, list(wires)
                    while queue or busy:
                        now = monotonic()
                        if now - start > HARD_TIMEOUT or any(now - t > EPISODE_TIMEOUT for _, t in busy.values()):
                            raise TimeoutError("Stage 4.0 collect timeout")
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
                            if row.get("skipped"):
                                native.write(meta_path(spec["task_id"], spec["seed"], spec["policy_seed"]), row)
                            elif not row.get("reset"):
                                raise RuntimeError(f"Reset failed for {spec}")
                            free.append(w)
                            done_cnt = len(rows) - len(queue) - len(busy)
                            native.log(
                                f"done {done_cnt}/{len(rows)} {row['task_id']} s={row['seed']} p={row['policy_seed']} "
                                f"skip={row.get('skipped', False)} win={row.get('final_success')} "
                                f"fsc={row.get('first_success_chunk')} turns={row.get('saved_turns')} "
                                f"term={row.get('termination')} wall={row.get('wall_s', 0):.1f}s"
                            )
        finally:
            for _ in range(120):
                st = infra.gpu_status()
                if all(st.get(g) == 79872 for g in native.GPUS):
                    break
                sleep(1)
            native.log("GPU status after collect:", infra.gpu_status())
    build_bank_index()


if __name__ == "__main__":
    configure()
    mode, *args = sys.argv[1:]
    if mode == "collect":
        run_collect(args[0], args[1] if len(args) > 1 else "pilot")
    elif mode == "index":
        build_bank_index()
    elif mode == "card":
        infra.card(list(map(int, args)))
    elif mode == "lane":
        collect_lane(int(args[0]))
    elif mode == "policy":
        asyncio.run(collect_policy(int(args[0])))
    else:
        raise ValueError(mode)
