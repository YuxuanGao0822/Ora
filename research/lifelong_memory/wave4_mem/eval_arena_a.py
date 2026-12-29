"""Arena A Closed-Loop Causal Evaluation: True Same-Scene Cross-Trial Failure Recovery.

Evaluates a single trained model family cleanly on 20 unseen Dev env seeds (2200..2212, 2214..2220)
or untouched Final Test env seeds (2400..2419) with deterministic decoding (temp=0.0, top_k=1) so
reasoning token count differences NEVER shift RNG between Attempt 2-Empty and Attempt 2-FailureMem:

  For each unseen env seed S:
    1. Attempt 1 (Empty Memory): Run checkpoint with ZERO memory. Record exact initial_image_sha256,
       initial_state, full trajectory (turns + obs_by_chunk), and official outcome.
    2. If Attempt 1 FAILED, reset MuJoCo to the EXACT SAME env seed S (asserting bit-for-bit identical
       initial_image_sha256 and initial_state!) and run:
         - Attempt 2-Empty   : Same checkpoint, Empty memory (exact baseline retry)
         - Attempt 2-FailMem : Same checkpoint, Attempt 1's actual failure trajectory encoded live via
                               the arm's memory representation (Latent K=32 or Raw-Full or Raw-Matched)
         - Attempt 2-RandFail: Same checkpoint, a mismatched failure trajectory from Train Bank

Reports BOTH:
  - Conditional Failure Recovery: Delta SR_recovery = SR(FailMem) - SR(Empty) on Attempt-1 failures
  - Unconditional End-to-End Overall Success Rate across ALL 20 pre-registered unseen seeds!
  - Action-change telemetry: first_action_changed, ee_path_delta_m, regrasp_delta.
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

import numpy as np

from ..icl import lifelong_runner as native
from ..icl import opening_probe as infra
from ..icl.opening_probe_spec import opening_metrics
from ..icl_v2.audit_v2 import block_bootstrap_ci, exact_sign_flip_p
from .collect import ROOT, reconstruct_generated

ARENA_ROOT = ROOT / "arena_a_retry"
MODULE = "research.lifelong_memory.wave4_mem.eval_arena_a"
TASK = "sweep_away_paper_scraps_from_table"
DEV_SEEDS = tuple(s for s in range(2200, 2221) if s != 2213)
TEST_SEEDS = tuple(range(2400, 2420))
HARD_TIMEOUT = 16 * 3600
EPISODE_TIMEOUT = 7200  # Up to 4 full 768-chunk attempts per failed seed (A1 + A2_empty + A2_failmem + A2_rand)

# Supported model checkpoints for Arena A causal evaluation
ARENA_MODELS = {
    "base": dict(ckpt=None, rep="none"),
    "pilot_memless": dict(ckpt="pilot_memless", rep="none"),
    "pilot_memless_all_lm": dict(ckpt="pilot_memless_all_lm", rep="none"),
    "w411_memless_fail": dict(ckpt="w411_memless_fail", rep="none"),
    "w411_raw_fail": dict(ckpt="w411_raw_fail", rep="raw_full", video_budget=512),
    "w411_raw_matched_fail": dict(ckpt="w411_raw_matched_fail", rep="raw_full", video_budget=72),
    "w411_latent_fail": dict(ckpt="w411_latent_fail", rep="latent", k_lat=32),
    "w411_rand_latent_fail": dict(ckpt="w411_rand_latent_fail", rep="latent", k_lat=32),
    "cf_dpo_v1_ep1": dict(ckpt="cf_dpo_w411_latent_fail_v1_motor_mean", subdir="epoch_1", rep="latent", k_lat=32),
    "cf_dpo_v1_ep2": dict(ckpt="cf_dpo_w411_latent_fail_v1_motor_mean", subdir="epoch_2", rep="latent", k_lat=32),
    "cf_dpo_v1_final": dict(ckpt="cf_dpo_w411_latent_fail_v1_motor_mean", subdir="final", rep="latent", k_lat=32),
    "cf_dpo_a0_ep1": dict(ckpt="cf_dpo_w411_memless_fail_a0_fsq_mean", subdir="epoch_1", rep="latent", k_lat=32),
    "cf_dpo_a0_ep2": dict(ckpt="cf_dpo_w411_memless_fail_a0_fsq_mean", subdir="epoch_2", rep="latent", k_lat=32),
    "cf_dpo_a0_final": dict(ckpt="cf_dpo_w411_memless_fail_a0_fsq_mean", subdir="final", rep="latent", k_lat=32),
    "cf_dpo_a1_ep1": dict(ckpt="cf_dpo_a1_w411_memless_fail_a1_fsq_mean", subdir="epoch_1", rep="latent", k_lat=32),
    "cf_dpo_a1_ep2": dict(ckpt="cf_dpo_a1_w411_memless_fail_a1_fsq_mean", subdir="epoch_2", rep="latent", k_lat=32),
    "cf_dpo_a1_final": dict(ckpt="cf_dpo_a1_w411_memless_fail_a1_fsq_mean", subdir="final", rep="latent", k_lat=32),
    **{f"memless_dpo_ep{i}": dict(ckpt="memless_dpo_fsq_mean", subdir=f"epoch_{i}", rep="none")
       for i in range(1, 5)},
    "memless_dpo_final": dict(ckpt="memless_dpo_fsq_mean", rep="none"),
}


def checkpoint_dir(model_cfg: dict) -> Path | None:
    """Resolve the shared LoRA and encoder directory for this Arena A arm."""
    if model_cfg["ckpt"] is None:
        return None
    return ROOT / "checkpoints" / model_cfg["ckpt"] / model_cfg.get("subdir", "final")


def selected_gpus() -> tuple[int, ...]:
    raw = os.environ.get("ARENA_GPUS", "").strip()
    if not raw:
        return tuple(native.GPUS)
    gpus = tuple(int(x) for x in raw.split(",") if x.strip())
    if not gpus or any(g not in native.GPUS for g in gpus):
        raise ValueError(f"ARENA_GPUS={raw!r} must be a nonempty subset of {native.GPUS}")
    return gpus


def configure():
    native.ROOT = ARENA_ROOT
    infra.ROOT = ARENA_ROOT
    infra.MODULE = MODULE
    infra.Station = ArenaStation


def result_path(model_name: str, split: str, seed: int) -> Path:
    return ARENA_ROOT / f"{model_name}_{split}" / f"seed-{seed}.json"


class ArenaStation(native.Station):
    def _run_one_attempt(self, wire, spec: dict, attempt_tag: str, prev_attempt: dict | None):
        task, seed = spec["task_id"], int(spec["seed"])
        a, suite = self.station, self.suite
        info = a.reset(seed, task)
        cap = a.capture(jpeg=self.jpeg)
        initial = native.policy_input(cap)
        init_sha = [hashlib.sha256(x).hexdigest() for x in initial["images"]]
        if prev_attempt is not None:
            # Strict causal guarantee: Attempt 2 starts from bit-for-bit identical initial scene!
            assert init_sha == prev_attempt["initial_image_sha256"], "Attempt 2 initial image mismatch!"
            assert max(abs(x - y) for x, y in zip(initial["state"], prev_attempt["initial_state"])) == 0.0, "Attempt 2 state mismatch!"

        live = cap.get("prompt") or info["prompt"]
        prompt = suite.resolve_prompt(task, info["prompt"], suite.cfg.get("prompt_overrides", {}).get(task))
        budget = suite.budget(task)
        trace = []
        start, clock0 = perf_counter(), a.clock

        def completed(index, future):
            metric = future.result()
            trace.append(dict(
                chunk=index, success=bool(metric.get("success")),
                wall_s=perf_counter() - start, physical_s=a.clock - clock0,
                progress={k: int(metric[k]) for k in native.PROGRESS if k in metric},
            ))

        wire.send(dict(
            spec=spec, attempt_tag=attempt_tag, prompt=prompt, frame=initial,
            fail_pack_path=prev_attempt["fail_pack_path"] if prev_attempt else None,
        ))
        job = None
        reason = "chunk_budget"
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
                new = cap.get("prompt") or live
                wire.send(dict(frame=native.policy_input(cap), update=new if new != live else None))
                live = new
        if job:
            job.done.result()
        wall = perf_counter() - start
        final = native.policy_input(a.capture(jpeg=self.jpeg)) if job else initial
        times = native.completion(trace, limit)
        if not trace and reason == "task_done":
            times["final_success"] = bool(cap["metrics"].get("success"))
        wire.send(dict(outcome=dict(success=times["final_success"], first_success_chunk=times["first_success_chunk"]), last=final))
        res = wire.recv()
        res.update(
            attempt_tag=attempt_tag,
            initial_image_sha256=init_sha,
            initial_state=initial["state"],
            **times,
            total_chunks=len(trace),
            termination=reason,
            wall_s=round(wall, 2),
        )
        return res

    def trial(self, wire, spec: dict):
        # Attempt 1: Always Empty Memory
        a1 = self._run_one_attempt(wire, spec, "attempt1_empty", None)
        out = dict(
            task_id=spec["task_id"], seed=int(spec["seed"]),
            model_name=spec["model_name"], split=spec["split"], sha=spec["sha"],
            decoding=spec["decoding"],
            attempt1=a1,
            attempt2_empty=None,
            attempt2_failmem=None,
            attempt2_randfail=None,
            reset=bool(a1["reset"]),
        )
        # If Attempt 1 failed, run exact paired Same-Scene Attempt 2 comparisons!
        if not a1["final_success"]:
            a2_e = self._run_one_attempt(wire, spec, "attempt2_empty", a1)
            out["attempt2_empty"] = a2_e
            out["reset"] &= bool(a2_e["reset"])
            if ARENA_MODELS[spec["model_name"]]["rep"] != "none":
                a2_f = self._run_one_attempt(wire, spec, "attempt2_failmem", a1)
                a2_r = self._run_one_attempt(wire, spec, "attempt2_randfail", a1)
                out["attempt2_failmem"] = a2_f
                out["attempt2_randfail"] = a2_r
                out["reset"] &= bool(a2_f["reset"] and a2_r["reset"])
        return out


async def interact_arena(ora, encoder, model_cfg: dict, rand_fail_pool: list[dict], wire, msg: dict):
    import torch
    from .wave4_1_1 import (
        extract_rich_experience,
        load_or_build_rich_experience,
        prefill_latent_memory,
        prefill_raw_experience,
        prepare_raw_experience_prefix,
    )

    spec = msg["spec"]
    tag = msg["attempt_tag"]
    prompt = msg["prompt"]
    frame = msg["frame"]
    p = ora.backend.policy
    tok = p.tokenizer
    base = ora.backend.engine.get_base_model() if hasattr(ora.backend.engine, "get_base_model") else ora.backend.engine
    emb_layer = base.get_input_embeddings()

    # Deterministic decoding by default so variable text length NEVER shifts RNG!
    # Also disable adaptive_action_temperature so repeat-guard hits keep temp=0.0 strictly!
    deterministic = (spec["decoding"] == "deterministic")
    if deterministic:
        ora.native.SIM = (0.0, 1, 0.0, 1)

    opened = await ora.start(prompt, 0)
    ora.backend.adaptive_action_temperature = not deterministic
    hf = ora.stream.session
    mem_info = None
    if tag in ("attempt2_failmem", "attempt2_randfail") and model_cfg["rep"] != "none":
        rich = None
        if tag == "attempt2_failmem":
            fail_pack = torch.load(msg["fail_pack_path"], map_location="cpu", weights_only=False)
            try:
                rich = extract_rich_experience(ora.backend.engine, p, fail_pack)
            except ValueError as exc:
                mem_info = dict(skipped=str(exc))
        else:
            pick = random.Random(int(spec["seed"]) * 97 + 13).choice(rand_fail_pool)
            rich = load_or_build_rich_experience(ora.backend.engine, p, pick)
        if rich is not None:
            with torch.no_grad():
                if model_cfg["rep"] == "latent":
                    z = encoder(rich, emb_layer)
                    mem_info = prefill_latent_memory(ora.backend.engine, p, hf, z, with_grad=False)
                elif model_cfg["rep"] == "raw_full":
                    prep_r = prepare_raw_experience_prefix(p, rich, video_budget=int(model_cfg.get("video_budget", 512)))
                    mem_info = prefill_raw_experience(ora.backend.engine, hf, prep_r, with_grad=False)
            assert hf.turn == 0, f"Expected turn==0 after prefill, got {hf.turn}"

    chunk_frames, turn_records = {}, []
    update, states, limit = None, [], False
    chunk_idx, seen_trace = 0, 0
    first_action_tokens = None
    try:
        while True:
            chunk_idx += 1
            states.append(frame["state"])
            # Match collect.py's exact 160-chunk failure window so Train, RandFail, and online FailMem
            # share identical temporal span & phase distribution (zero train/test span mismatch!).
            if tag == "attempt1_empty" and chunk_idx <= 160:
                chunk_frames[chunk_idx] = dict(images=tuple(frame["images"]), state=list(frame["state"]))
            try:
                if update:
                    await ora.relay(update, frame)
                    seen_trace = len(hf.trace)
                answer = await ora.step(**frame)
                actions = answer["actions"]
                if first_action_tokens is None and answer.get("token_ids"):
                    first_action_tokens = list(answer["token_ids"])
            except RuntimeError as exc:
                if "context budget exhausted" not in str(exc):
                    raise
                actions, limit = None, True

            if tag == "attempt1_empty" and chunk_idx <= 160:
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
                        turn_idx=len(turn_records), chunk_idx=chunk_idx, kind=tr["kind"],
                        generated=full_gen, forced_opening=(len(turn_records) == 0),
                        fired=bool(tr["fired"]), evicted=(tr["kind"] == "action"),
                    ))

            wire.send((actions, limit))
            reply = infra.receive(wire, EPISODE_TIMEOUT)
            if "outcome" in reply:
                break
            frame, update = reply["frame"], reply["update"]
    finally:
        om = opening_metrics([t for t in hf.trace if not t.get("prefill")], tok, hf.protocol.stop_token_id)
        ended = await ora.close_episode()

    # Save Attempt-1 failure trajectory temporarily so Attempt 2 can encode exact 1-chunk transitions
    fail_pack_path = None
    if tag == "attempt1_empty" and not reply["outcome"]["success"]:
        fdir = ARENA_ROOT / f"{spec['model_name']}_{spec['split']}" / "attempt1_fails"
        fdir.mkdir(parents=True, exist_ok=True)
        fp = fdir / f"seed-{spec['seed']}.pt"
        torch.save(dict(
            task_id=spec["task_id"], seed=int(spec["seed"]), prompt=prompt,
            final_success=False, obs_by_chunk=chunk_frames, turns=turn_records,
        ), fp)
        fail_pack_path = str(fp)

    stats = native.motion(states + [reply["last"]["state"]])
    wire.send(dict(
        **om,
        mem_info=mem_info,
        first_action_tokens=first_action_tokens,
        fail_pack_path=fail_pack_path,
        reset=opened["fresh"] and ended["released"],
        motion=stats,
        regrasp_count=sum(stats["closes"]),
        peak_gib=ended["peak_allocated_gib"],
    ))
    ora.native.torch.cuda.empty_cache()


async def arena_policy(fd: int, model_name: str):
    import torch
    from peft import PeftModel
    from ..icl.cot_injector import FrozenOra
    from .wave4_1_1 import DEFAULT_D_MEM, FIXED_TRAIN_ENV_SEEDS, RichLatentMemoryFormer

    model_cfg = ARENA_MODELS[model_name]
    ora = FrozenOra(native.MODEL)
    encoder = None
    ckpt_dir = checkpoint_dir(model_cfg)
    if ckpt_dir is not None:
        ora.backend.engine = PeftModel.from_pretrained(ora.backend.engine, str(ckpt_dir), is_trainable=False).eval()
        if model_cfg["rep"] == "latent":
            enc_p = ckpt_dir / "rich_encoder.pt"
            encoder = RichLatentMemoryFormer(hidden_size=ora.backend.policy.hidden_size, d_mem=DEFAULT_D_MEM, k_lat=model_cfg["k_lat"]).to("cuda:0")
            encoder.load_state_dict(torch.load(enc_p, map_location="cuda:0", weights_only=True))
            encoder.eval()

    index = native.read(ROOT / "bank_index.json")
    rand_fail_pool = [
        x for x in index["tasks"].get(TASK, [])
        if (not x["final_success"]) and int(x["seed"]) in FIXED_TRAIN_ENV_SEEDS and x["saved_turns"] >= 2
    ]
    try:
        with Connection(fd) as wire:
            wire.send(dict(ready=True))
            while job := infra.receive(wire, HARD_TIMEOUT):
                await interact_arena(ora, encoder, model_cfg, rand_fail_pool, wire, job)
    finally:
        ora.shutdown()


def arena_lane(fd: int, model_name: str):
    env_extra = dict(os.environ, ARENA_MODEL_NAME=model_name)
    # Spawn policy worker passing model_name cleanly
    parent, child = Pipe()
    proc = subprocess.Popen(
        [str(native.NATIVE), "-Bu", "-m", MODULE, "policy", str(child.fileno()), model_name],
        pass_fds=(child.fileno(),), env=env_extra,
    )
    child.close()
    try:
        ready = infra.receive(parent, 1800)
        world = ArenaStation()
        try:
            with Connection(fd) as ctl:
                ctl.send(ready)
                while spec := infra.receive(ctl, HARD_TIMEOUT):
                    native.log("start", spec["model_name"], spec["seed"])
                    ctl.send(world.trial(parent, spec))
        finally:
            world.station.close()
        parent.send(None)
    finally:
        parent.close()
        proc.wait()


def arena_card(model_name: str, fds: list[int]):
    children = [
        subprocess.Popen([str(native.STATION), "-Bu", "-m", MODULE, "lane", str(fd), model_name], pass_fds=(fd,))
        for fd in fds
    ]
    for p in children:
        if p.wait():
            raise RuntimeError(f"Arena lane exited with {p.returncode}")


@contextmanager
def arena_pool(model_name: str, deadline: float):
    env = dict(
        os.environ,
        PYTHONPATH=f"{native.SIM}/layout:{native.SIM}/abc-rigor:{native.REPO}",
        ORA_RUNTIME=str(native.R), ORA_REPO=str(native.REPO),
        PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", ABC_PREFETCH="0", ABC_MJB_CACHE="0",
        ABC_SIM_CACHE_DIR=str(ARENA_ROOT / "cache"),
        OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    wires, jobs = [], []
    eval_gpus = selected_gpus()
    try:
        for gpu in eval_gpus:
            parents, children = zip(*(Pipe() for _ in range(3)))
            wires.extend(parents)
            fds = tuple(c.fileno() for c in children)
            with (ARENA_ROOT / "logs" / f"arena-{model_name}-gpu{gpu}.log").open("ab") as out:
                jobs.append(subprocess.Popen(
                    ["python3", "followup-01/run_card.py", str(gpu), str(native.STATION),
                     "-Bu", "-m", MODULE, "card", model_name, *map(str, fds)],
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
                p.wait(timeout=30)


def run_arena(sha: str, model_name: str, split: str = "dev", decoding: str = "deterministic"):
    (ARENA_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    seeds = DEV_SEEDS if split == "dev" else TEST_SEEDS
    rows = [dict(task_id=TASK, seed=s, model_name=model_name, split=split, sha=sha, decoding=decoding) for s in seeds]
    remaining = [r for r in rows if not (result_path(model_name, split, r["seed"]).exists() and native.read(result_path(model_name, split, r["seed"])).get("reset"))]
    native.log(f"Arena A ({model_name}/{split}/{decoding}): remaining {len(remaining)} of {len(rows)}")
    start = monotonic()
    try:
        if remaining:
            with arena_pool(model_name, start + 1800) as (wires, jobs):
                queue, busy, free = deque(remaining), {}, list(wires)
                while queue or busy:
                    now = monotonic()
                    if now - start > HARD_TIMEOUT or any(now - t > EPISODE_TIMEOUT for _, t in busy.values()):
                        raise TimeoutError("Arena A eval timeout")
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
                        native.write(result_path(model_name, split, row["seed"]), row)
                        free.append(w)
                        a1 = row["attempt1"]["final_success"]
                        a2e = row["attempt2_empty"]["final_success"] if row["attempt2_empty"] else None
                        a2f = row["attempt2_failmem"]["final_success"] if row["attempt2_failmem"] else None
                        a2r = row["attempt2_randfail"]["final_success"] if row["attempt2_randfail"] else None
                        native.log(f"done {model_name} s={row['seed']} a1={a1} | a2_empty={a2e} a2_failmem={a2f} a2_rand={a2r}")
    finally:
        eval_gpus = selected_gpus()
        for _ in range(120):
            st = infra.gpu_status()
            if all(st.get(g) == 79872 for g in eval_gpus):
                break
            sleep(1)
        native.log("GPU status after Arena A:", {g: infra.gpu_status().get(g) for g in eval_gpus})
    print(json.dumps(audit_arena(model_name, split), indent=2, ensure_ascii=False))


def audit_arena(model_name: str, split: str = "dev") -> dict:
    d_dir = ARENA_ROOT / f"{model_name}_{split}"
    files = sorted(d_dir.glob("seed-*.json"))
    recs = [json.loads(f.read_text()) for f in files]
    n = len(recs)
    a1_wins = sum(bool(r["attempt1"]["final_success"]) for r in recs)
    fails = [r for r in recs if not r["attempt1"]["final_success"]]
    nf = len(fails)

    def _stats(key: str):
        if not nf or not any(r.get(key) for r in fails):
            return None
        resc = sum(bool(r[key]["final_success"]) for r in fails if r.get(key))
        overall = a1_wins + resc
        act_chg = sum(
            r[key].get("first_action_tokens") != r["attempt1"].get("first_action_tokens")
            for r in fails if r.get(key)
        )
        return dict(
            cond_recovery=f"{resc}/{nf}", cond_recovery_pct=round(100.0 * resc / nf, 2),
            overall_success=f"{overall}/{n}", overall_pct=round(100.0 * overall / n, 2),
            first_action_changed=f"{act_chg}/{nf}",
        )

    out = dict(
        model_name=model_name, split=split, n_total=n,
        attempt1_wins=f"{a1_wins}/{n}", attempt1_pct=round(100.0 * a1_wins / max(1, n), 2),
        n_attempt1_fails=nf,
        attempt2_empty=_stats("attempt2_empty"),
        attempt2_failmem=_stats("attempt2_failmem"),
        attempt2_randfail=_stats("attempt2_randfail"),
    )
    if nf and all(r.get("attempt2_empty") and r.get("attempt2_failmem") for r in fails):
        diffs_fe = [100.0 * (int(r["attempt2_failmem"]["final_success"]) - int(r["attempt2_empty"]["final_success"])) for r in fails]
        diffs_fr = [100.0 * (int(r["attempt2_failmem"]["final_success"]) - int(r["attempt2_randfail"]["final_success"])) for r in fails]
        out["delta_failmem_vs_empty_cond_pp"] = round(float(np.mean(diffs_fe)), 2)
        out["p_failmem_vs_empty"] = exact_sign_flip_p(diffs_fe)
        out["delta_failmem_vs_rand_cond_pp"] = round(float(np.mean(diffs_fr)), 2)
        out["p_failmem_vs_rand"] = exact_sign_flip_p(diffs_fr)
    native.write(d_dir / "arena_a_summary.json", out)
    return out


if __name__ == "__main__":
    configure()
    mode, *args = sys.argv[1:]
    if mode == "eval":
        run_arena(args[0], args[1], args[2] if len(args) > 2 else "dev", args[3] if len(args) > 3 else "deterministic")
    elif mode == "audit":
        print(json.dumps(audit_arena(args[0], args[1] if len(args) > 1 else "dev"), indent=2, ensure_ascii=False))
    elif mode == "card":
        arena_card(args[0], list(map(int, args[1:])))
    elif mode == "lane":
        arena_lane(int(args[0]), args[1])
    elif mode == "policy":
        asyncio.run(arena_policy(int(args[0]), args[1]))
    else:
        raise ValueError(mode)
