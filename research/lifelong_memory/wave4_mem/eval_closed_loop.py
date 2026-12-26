"""Stage 4.1 / 4.2 / 4.3: Closed-Loop 5-Arm + Inference-Ablation Evaluation for ROMA-Mem.

Evaluates the complete causal matrix with strictly identical seeds, budget, and FSQ codec:
  5 Main Arms:
    - Base       : Native Frozen Ora-BF16
    - Frozen_KV  : Frozen Ora-BF16 + Top-1 Decoupled KV-Only Demo Memory (GDN=0)
    - Memless    : Matched Memoryless Full-Attn LoRA (3.93M params, zero memory)
    - RandMem_KV : Matched Random-Mem Full-Attn LoRA + Random KV-Only Memory (rules out sequence-length confounder)
    - ROMA_Rel   : Full ROMA-Mem Full-Attn LoRA + Top-1 Relevant KV-Only Demo Memory (GDN=0)
  Plus Inference-Time Memory Ablation on the EXACT SAME ROMA-Mem checkpoint:
    - ROMA_Rand  : ROMA-Mem checkpoint + Random/Mismatched KV-Only Memory
    - ROMA_Empty : ROMA-Mem checkpoint + Empty Memory (KV=0)

Scopes:
  - `pilot`  : sweep_away_paper_scraps_from_table on Dev seeds (2200..2212, 2214..2220), 7 arms = 140 eps
  - `full`   : All 3 seen tasks + held-out unseen task (turn_mug_right_side_up) on Dev or Final Test seeds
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
import random
import signal
import subprocess
import sys
from time import monotonic, perf_counter, sleep
from types import SimpleNamespace

import numpy as np

from ..icl import lifelong_runner as native
from ..icl import opening_probe as infra
from ..icl.opening_probe_spec import opening_metrics
from ..icl_v2.audit_v2 import block_bootstrap_ci, exact_sign_flip_p
from ..icl_v2.retriever import make_key
from ..icl_v2.wave2_probes import zero_gdn_states
from .collect import FULL_TRAIN_TASKS, HELDOUT_BANK_TASKS, PILOT_TASKS, ROOT
from .train import TOKEN_BUDGET, prepare_demo_memory, retrieve_demo

EVAL_ROOT = ROOT / "eval_closed_loop"
MODULE = "research.lifelong_memory.wave4_mem.eval_closed_loop"

DEV_SEEDS = tuple(s for s in range(2200, 2221) if s != 2213)
TEST_SEEDS = tuple(range(2400, 2420))  # Untouched Final Test split (CPU-verified before launch)

ARMS = ("Base", "Frozen_KV", "Memless", "RandMem_KV", "ROMA_Empty", "ROMA_Rand", "ROMA_Rel")
HARD_TIMEOUT = 8 * 3600
EPISODE_TIMEOUT = 3600


def configure():
    native.ROOT = EVAL_ROOT
    infra.ROOT = EVAL_ROOT
    infra.MODULE = MODULE
    infra.Station = native.Station


def destination(row: dict) -> Path:
    return EVAL_ROOT / row["scope"] / row["task_id"] / f"{row['arm']}-{row['seed']}.json"


def arm_spec(scope: str, arm: str) -> tuple[str | None, str]:
    """Return (checkpoint_name_or_None, mem_mode: 'none'|'relevant'|'random')."""
    pfx = "pilot" if scope == "pilot" else "full"
    mapping = {
        "Base": (None, "none"),
        "Frozen_KV": (None, "relevant"),
        "Memless": (f"{pfx}_memless", "none"),
        "RandMem_KV": (f"{pfx}_rand_mem", "random"),
        "ROMA_Empty": (f"{pfx}_roma_mem", "none"),
        "ROMA_Rand": (f"{pfx}_roma_mem", "random"),
        "ROMA_Rel": (f"{pfx}_roma_mem", "relevant"),
    }
    return mapping[arm]


def build_design(sha: str, scope: str, split: str = "dev") -> list[dict]:
    tasks = PILOT_TASKS if scope == "pilot" else (FULL_TRAIN_TASKS + HELDOUT_BANK_TASKS)
    seeds = DEV_SEEDS if split == "dev" else TEST_SEEDS
    rows = []
    for task in tasks:
        for seed in seeds:
            order = ARMS[seed % len(ARMS):] + ARMS[:seed % len(ARMS)]
            for arm in order:
                rows.append(dict(task_id=task, seed=seed, arm=arm, scope=f"{scope}_{split}", ckpt_scope=scope, sha=sha, split="eval"))
    return rows


async def inject_prepared_mem(ora, prepared_mem: dict, *, zero_gdn: bool = True) -> dict:
    p, hf = ora.backend.policy, ora.stream.session
    ids = prepared_mem["input_ids"]
    vid_toks = int((ids == p.video_token_id).sum())
    prep_obj = SimpleNamespace(
        input_ids=ids,
        position_ids=prepared_mem["position_ids"],
        pixel_values=prepared_mem.get("pixel_values"),
        image_grid_thw=prepared_mem.get("image_grid_thw"),
        video={k: v for k, v in prepared_mem.items()
               if k in ("pixel_values_videos", "video_grid_thw", "second_per_grid_ts")},
    )
    t0 = perf_counter()
    await hf.generate(prep_obj, (0.0, 1, 0.0, 1), force=p.protocol.stop_token_id, prefill=True, evict=False)
    hf.turn = 0  # Preserve turn=0 for bit-for-bit RNG parity with Empty/Base arms!
    zeroed = zero_gdn_states(hf.cache) if zero_gdn else 0
    return dict(
        video_tokens=vid_toks,
        prefill_total_tokens=int(ids.numel()),
        zeroed_gdn_layers=zeroed,
        kv_lengths_after=[int(x.get_seq_length()) for x in hf._kv],
        elapsed_ms=round(1000.0 * (perf_counter() - t0), 1),
    )


class AdapterManager:
    def __init__(self, ora):
        self.ora = ora
        self.peft_loaded = False
        self.loaded_names: set[str] = set()
        self.base_engine = ora.backend.engine

    def activate(self, ckpt_name: str | None):
        from peft import PeftModel

        if ckpt_name is None:
            if self.peft_loaded:
                self.ora.backend.engine.disable_adapter_layers()
            return

        ckpt_dir = ROOT / "checkpoints" / ckpt_name / "final"
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_dir}")
        if not self.peft_loaded:
            self.ora.backend.engine = PeftModel.from_pretrained(
                self.base_engine, str(ckpt_dir), adapter_name=ckpt_name, is_trainable=False,
            ).eval()
            self.peft_loaded = True
            self.loaded_names.add(ckpt_name)
        elif ckpt_name not in self.loaded_names:
            self.ora.backend.engine.load_adapter(str(ckpt_dir), adapter_name=ckpt_name, is_trainable=False)
            self.loaded_names.add(ckpt_name)
        self.ora.backend.engine.enable_adapter_layers()
        self.ora.backend.engine.set_adapter(ckpt_name)


async def interact_eval(ora, mgr: AdapterManager, bank_index: dict, demo_cache: dict, wire, spec: dict, prompt: str, frame: dict):
    tok = ora.backend.policy.tokenizer
    task, arm = spec["task_id"], spec["arm"]
    ckpt_name, mem_mode = arm_spec(spec["ckpt_scope"], arm)
    initial = dict(
        initial_state=frame["state"],
        initial_image_sha256=[hashlib.sha256(x).hexdigest() for x in frame["images"]],
    )

    mgr.activate(None)
    demo_entry, demo_score, prep_mem = None, None, None
    t_ret = perf_counter()
    if mem_mode != "none":
        key = make_key(ora, prompt, frame["images"])
        ora.backend.policy.encoder._observation_layouts.clear()
        ora.backend.policy.encoder._positions.clear()
        demos = [x for x in bank_index["tasks"].get(task, []) if x["final_success"] and x["has_demo_video"]]
        demo_entry, demo_score = retrieve_demo(
            demos, key, exclude_seed=None, mode=mem_mode, rng=random.Random(int(spec["seed"]) * 31 + 7),
        )
        if demo_entry is not None:
            ck = (demo_entry["task_id"], int(demo_entry["seed"]), int(demo_entry["policy_seed"]))
            if ck not in demo_cache:
                demo_cache[ck] = prepare_demo_memory(ora.backend.policy, demo_entry, token_budget=TOKEN_BUDGET)
            prep_mem = demo_cache[ck]
    retrieval_ms = round(1000.0 * (perf_counter() - t_ret), 2)

    mgr.activate(ckpt_name)
    opened = await ora.open_motor(prompt, "", "think")
    hf = ora.stream.session
    vid_audit = None
    update, changes, states, limit = None, 0, [], False
    try:
        if prep_mem is not None:
            vid_audit = await inject_prepared_mem(ora, prep_mem, zero_gdn=True)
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
        ckpt_name=ckpt_name,
        mem_mode=mem_mode,
        retrieval_ms=retrieval_ms,
        demo_seed=demo_entry["seed"] if demo_entry else None,
        demo_policy_seed=demo_entry["policy_seed"] if demo_entry else None,
        demo_score=demo_score,
        video_tokens=vid_audit["video_tokens"] if vid_audit else 0,
        zeroed_gdn_layers=vid_audit["zeroed_gdn_layers"] if vid_audit else 0,
        kv_after_prefill=vid_audit["kv_lengths_after"][0] if vid_audit else 0,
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


async def eval_policy(fd: int):
    from ..icl.cot_injector import FrozenOra

    bank_index = native.read(ROOT / "bank_index.json")
    ora = FrozenOra(native.MODEL)
    mgr = AdapterManager(ora)
    demo_cache: dict = {}
    try:
        with Connection(fd) as wire:
            wire.send(dict(ready=True))
            while job := infra.receive(wire, HARD_TIMEOUT):
                await interact_eval(ora, mgr, bank_index, demo_cache, wire, **job)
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
        ABC_SIM_CACHE_DIR=str(EVAL_ROOT / "cache"),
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
            with (EVAL_ROOT / "logs" / f"eval-gpu{gpu}.log").open("ab") as out:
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


def run_eval(sha: str, scope: str = "pilot", split: str = "dev"):
    tag = f"{scope}_{split}"
    (EVAL_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    with (EVAL_ROOT / f"eval_{tag}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = build_design(sha, scope, split)
        native.write(EVAL_ROOT / f"manifest_{tag}.json", dict(sha=sha, scope=scope, split=split, arms=list(ARMS), total=len(rows)))
        remaining = [r for r in rows if not (destination(r).exists() and native.read(destination(r)).get("reset"))]
        native.log(f"Stage 4 eval ({tag}): remaining {len(remaining)} of {len(rows)}")
        start = monotonic()
        try:
            if remaining:
                with eval_pool(start + 1800) as (wires, jobs):
                    queue, busy, free = deque(remaining), {}, list(wires)
                    while queue or busy:
                        now = monotonic()
                        if now - start > HARD_TIMEOUT or any(now - t > EPISODE_TIMEOUT for _, t in busy.values()):
                            raise TimeoutError(f"Stage 4 eval ({tag}) timeout")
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
                                f"kv={row['kv_after_prefill']} gdn0={row['zeroed_gdn_layers']} wall={row['wall_s']:.1f}s"
                            )
        finally:
            for _ in range(120):
                st = infra.gpu_status()
                if all(st.get(g) == 79872 for g in native.GPUS):
                    break
                sleep(1)
            native.log(f"GPU status after Stage 4 eval ({tag}):", infra.gpu_status())
    run_audit(EVAL_ROOT / tag, EVAL_ROOT / f"evidence_{tag}")


def run_audit(scope_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    by = defaultdict(lambda: defaultdict(dict))
    files = sorted(scope_dir.glob("*/*.json"))
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        by[d["task_id"]][d["arm"]][int(d["seed"])] = d

    contrasts = [
        ("Frozen_KV", "Base"),
        ("Memless", "Base"),
        ("RandMem_KV", "Base"),
        ("ROMA_Rel", "Base"),
        ("ROMA_Rel", "Frozen_KV"),
        ("ROMA_Rel", "Memless"),
        ("ROMA_Rel", "RandMem_KV"),
        ("ROMA_Rel", "ROMA_Rand"),
        ("ROMA_Rel", "ROMA_Empty"),
    ]
    summary_rows, contrast_rows = [], []
    for t in sorted(by):
        avail = [a for a in ARMS if a in by[t]]
        common = sorted(set.intersection(*(set(by[t][a].keys()) for a in avail))) if avail else []
        for a in avail:
            ds = [by[t][a][s] for s in common]
            n = len(ds)
            wins = sum(bool(d["final_success"]) for d in ds)
            evers = sum(bool(d["ever_success"]) for d in ds)
            fscs = [d["first_success_chunk"] for d in ds if d.get("first_success_chunk") is not None]
            summary_rows.append(dict(
                task_id=t, arm=a, n=n, wins=wins, win_rate=round(100 * wins / n, 2) if n else 0.0,
                evers=evers, ever_rate=round(100 * evers / n, 2) if n else 0.0,
                mean_fsc=round(float(np.mean(fscs)), 1) if fscs else None,
            ))
        for trt, ctl in contrasts:
            if trt not in avail or ctl not in avail or not common:
                continue
            diffs = [100.0 * (int(by[t][trt][s]["final_success"]) - int(by[t][ctl][s]["final_success"])) for s in common]
            ci = block_bootstrap_ci(diffs)
            contrast_rows.append(dict(
                scope=t, contrast=f"{trt}-{ctl}", n=len(common),
                rescues=sum(1 for x in diffs if x > 0), regressions=sum(1 for x in diffs if x < 0),
                delta_pp=round(float(np.mean(diffs)), 2), ci_lo=ci[0], ci_hi=ci[1], p_sign_flip=exact_sign_flip_p(diffs),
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
        run_eval(args[0], args[1] if len(args) > 1 else "pilot", args[2] if len(args) > 2 else "dev")
    elif mode == "audit":
        tag = args[0]
        print(json.dumps(run_audit(EVAL_ROOT / tag, EVAL_ROOT / f"evidence_{tag}"), indent=2, ensure_ascii=False))
    elif mode == "card":
        infra.card(list(map(int, args)))
    elif mode == "lane":
        eval_lane(int(args[0]))
    elif mode == "policy":
        asyncio.run(eval_policy(int(args[0])))
    else:
        raise ValueError(mode)
