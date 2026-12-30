"""Dev-only clock_v2 Arena. Launch the card under run_card.py, not arena_pool.

The subprocesses inherit the isolated layout. The unmodified Arena station and
policy implement the 768-chunk protocol. Each logical episode gets a fresh
clock, a fresh session and its own immutable telemetry file.
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
from multiprocessing.connection import Pipe
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import tempfile

from ..wave4_mem import causal_divergence_probe as frozen

a, n, st, require = frozen.arena, frozen.native, frozen.st, frozen.require
MODULE = "research.lifelong_memory.clock_v2.arena"
REV = "b31c1160c992c2e33b24faa95c5a207847bd6122"
BUILD = n.R / "sim-v2-clock" / REV
MANIFEST = "488989f3a805dd4add4e9164ef4614926457563940b3d67c9430f523d4a1a83d"
ROOT = a.ROOT / "arena_clock_v2"
MEMLESS, V1 = "w411_memless_fail", "cf_dpo_v1_ep1"
RAW = "w411_raw_matched_fail"
DEV = [*range(2200, 2213), *range(2214, 2221)]
KEYS = ("attempt1", "attempt2_empty", "attempt2_failmem", "attempt2_randfail", "attempt2_mean")
WEIGHTS = {
    RAW: "b3c678063dd8b07c4e555ba939990b573b1bbf6becb020f2ac547dc60453c6d2",
    MEMLESS: "68be5ca348f0245d35049558933b6d71f2769879f3f6e5d3e25d0ca4adb33ab2",
    V1: "4f709b3465d86aa9b1e89c8639ca720a9b73ed37765cc6b3dd078457316e6d20",
}
ENCODER = "bfcd0b6cccc1b5da48b20e345516ebd43402e977da23cbfb645f04c3f515716e"
BANK = "0eb37737d9ac77bd1870f832cf20fbe4493e8878d15e202c6698d7e3c3be3392"


def publish(path, value):
    """Atomic create, including when two controllers race for the same row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent) as f:
        json.dump(value, f, allow_nan=False)
        f.write("\n")
        f.flush()
        os.link(f.name, path)


def source(pool, seed):
    pick = random.Random(seed * 97 + 13).choice(pool)
    d = {k: pick[k] for k in ("seed", "policy_seed", "traj_dir")}
    require(pick["role"] == "train" and 1000 <= int(d["seed"]) < 1050 and not pick["final_success"],
            "Invalid RandFail")
    d["rich_exp_sha256"] = st.digest(a.ROOT / d["traj_dir"] / "rich_exp_v3.pt")
    return d


def make_plan(model):
    require(model in WEIGHTS and list(a.DEV_SEEDS) == DEV, "Unknown Dev cohort")
    require(st.digest(BUILD / "manifest.json") == MANIFEST, "Wrong build manifest")
    build = n.read(BUILD / "manifest.json")
    for name, expected in build["installed_sha256"].items():
        require(st.digest(BUILD / "layout" / name) == expected, f"Overlay drift: {name}")
    require(st.digest(BUILD / build["library"]) == build["library_sha256"], "Shared library drift")
    require(st.digest(BUILD / "layout/ora/playground/stations/_native_abc_da.py")
            == build["source_sha256"]["ora/playground/stations/abc_da.py"], "Native station drift")
    folder = a.checkpoint_dir(a.ARENA_MODELS[model])
    weights = {"adapter_model.safetensors": WEIGHTS[model],
               "adapter_config.json": st.digest(folder / "adapter_config.json")}
    bank = a.ROOT / "bank_index.json"
    require(st.digest(bank) == BANK, "Bank drift")
    sources = {}
    if model == V1:
        weights["rich_encoder.pt"] = ENCODER
        require(st.digest(frozen.SOURCE / "mean.bf16") == frozen.MEAN, "Wrong frozen mean")
    if model == RAW:
        require(a.ARENA_MODELS[model] == dict(ckpt=RAW, rep="raw_full", video_budget=72)
                and weights["adapter_config.json"] == "2f29d5a0370625fdb5ce665c258dcf90fb661bfd33860abf0988d506d1d7d774",
                "Raw-Matched configuration drift")
    if model in (V1, RAW):
        pool = [x for x in n.read(bank)["tasks"][a.TASK]
                if not x["final_success"] and 1000 <= int(x["seed"]) < 1050 and x["saved_turns"] >= 2]
        sources = {str(s): source(pool, s) for s in DEV}
    for name, expected in weights.items():
        require(st.digest(folder / name) == expected, f"Wrong {model} {name}")
    sha = subprocess.check_output(["git", "-C", n.REPO, "rev-parse", "HEAD"], text=True).strip()
    return dict(model=model, seeds=DEV, split="dev", decoding="deterministic", task=a.TASK,
                sha=sha, clock_version="clock_v2", simulator_revision=REV, manifest_sha256=MANIFEST,
                checkpoint_sha256=weights, bank_sha256=BANK, random_sources=sources,
                mean_sha256=frozen.MEAN if model == V1 else None, budget=768,
                conditions=list(KEYS if model == V1 else KEYS[:4] if model == RAW else KEYS[:2]))


def spec(plan, seed):
    require(seed in DEV, "Only the historical Dev cohort may run")
    return dict(task_id=a.TASK, model_name=plan["model"], seed=seed, split="dev",
                decoding="deterministic", sha=plan["sha"], clock_version="clock_v2",
                simulator_revision=REV)


def tag(key):
    return "attempt1_empty" if key == "attempt1" else key


def pack(out, seed):
    return out / "attempt1_fails" / f"seed-{seed}.pt"


def check_clock(r):
    ticks, count = r["capture_ticks"], r["total_chunks"]
    require(r["clock_version"] == "clock_v2" and r["simulator_revision"] == REV and r["start_tick"] == 0,
            "Wrong simulator or start tick")
    require(count == 768 and r["termination"] == "chunk_budget" and r["underflows"] == 1,
            "Expected an intact episode with only terminal drain")
    # Initial view, capture_started after submissions 1..767, terminal capture.
    require(len(ticks) == count + 1 and ticks[:2] == [0, 0] and ticks[-1] == r["end_tick"]
            and all(type(t) is int for t in ticks) and all(x < y for x, y in zip(ticks[1:], ticks[2:])),
            "Capture mismatch")
    require(re.fullmatch("[0-9a-f]{64}", r["control_schedule_hash"]), "Invalid control schedule hash")
    when = r["physical_first_s"]
    require((when is None) == (not r["ever_success"]) and
            (when is None or (round(when * 500) / 500 == when and 0 < when * 500 <= r["end_tick"])),
            "Physical timestamp off grid")


def check_attempt(out, plan, seed, key, result, first):
    require(key in plan["conditions"] and result["attempt_tag"] == tag(key), "Wrong attempt")
    check_clock(result)
    memory = key in KEYS[2:]
    raw = plan["model"] == RAW
    st.check_attempt(result, first, memory, prefix_info={"l_mem": 144} if raw else st.mp.PREFIX_INFO)
    latent = result["latent_sha256"]
    require(re.fullmatch("[0-9a-f]{64}", latent or "") if memory and not raw else latent is None, "Invalid latent")
    raw_hash = result.get("raw_prefix_sha256")
    require(re.fullmatch("[0-9a-f]{64}", raw_hash or "") if memory and raw else raw_hash is None,
            "Invalid raw prefix")
    if key == "attempt1" and not first["final_success"]:
        require(result["fail_pack_path"] == str(pack(out, seed)) and
                st.digest(pack(out, seed)) == result["fail_pack_sha256"], "Missing fresh fail pack")
    if key == "attempt2_failmem":
        require(result["source_pack_sha256"] == first["fail_pack_sha256"], "Incorrect failure source")
    if key == "attempt2_randfail":
        require(result["source"] == plan["random_sources"][str(seed)], "Incorrect random source")
    if key == "attempt2_mean":
        require(latent == frozen.MEAN, "Incorrect Mean injection")


def verify(out, plan, fp, seed):
    row = n.read(out / f"seed-{seed}.json")
    require(row["plan_sha256"] == fp and row["reset"] and
            all(row[k] == v for k, v in spec(plan, seed).items()), "Inconsistent Dev result")
    first = row["attempt1"]
    for key in KEYS:
        if key == "attempt1" or (not first["final_success"] and key in plan["conditions"]):
            check_attempt(out, plan, seed, key, row[key], first)
        else:
            require(row[key] is None, "Unexpected retry")
    return row


async def policy(out, plan, fd):
    import torch
    from ..wave4_mem import wave4_1_1 as wave
    from unittest.mock import patch

    original, prefill = a.interact_arena, wave.prefill_latent_memory
    raw, prefill_raw = plan["model"] == RAW, wave.prefill_raw_experience
    observed = []

    def capture_raw(engine, hf, prep, *, with_grad=True):
        require(not with_grad and raw, "Unexpected raw prefill")
        info = prefill_raw(engine, hf, prep, with_grad=False)
        require(info == {"l_mem": 144}, "Wrong Raw-Matched length")
        h = hashlib.sha256()
        for key in ("input_ids", "position_ids", "pixel_values_videos", "video_grid_thw", "second_per_grid_ts"):
            if key == "second_per_grid_ts" and key not in prep:
                continue
            t = prep[key].detach().cpu().contiguous()
            h.update(json.dumps([key, str(t.dtype), list(t.shape)]).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        observed.append(h.hexdigest())
        return info

    def capture(engine, backend, hf, z_mem, *, with_grad=True):
        require(not with_grad and not raw, "Unexpected latent prefill")
        info = prefill(engine, backend, hf, z_mem, with_grad=False)
        z = z_mem.detach().bfloat16().contiguous().cpu().view(torch.uint8).numpy()
        observed.append(hashlib.sha256(z.tobytes()).hexdigest())
        return info

    async def measured(ora, encoder, cfg, pool, wire, msg):
        q, k = msg["spec"], msg["attempt_tag"]
        seed = q["seed"]
        require(q == spec(plan, seed) and k in [tag(c) for c in plan["conditions"]], "Wrong policy spec")
        observed.clear()
        if raw:
            require(encoder is None and cfg == a.ARENA_MODELS[RAW], "Wrong Raw-Matched policy")
        path = pack(out, seed)
        extra = {}
        if k == "attempt1_empty":
            require(msg["fail_pack_path"] is None and not path.exists(), "Existing failure pack")
        else:
            require(msg["fail_pack_path"] == str(path), "Wrong failure pack path")
        if k == "attempt2_failmem":
            extra["source_pack_sha256"] = st.digest(path)
        if k == "attempt2_randfail":
            extra["source"] = source(pool, seed)
            require(extra["source"] == plan["random_sources"][str(seed)], "Random source drift")
        if k == "attempt2_mean":
            buf = bytearray((frozen.SOURCE / "mean.bf16").read_bytes())
            require(hashlib.sha256(buf).hexdigest() == frozen.MEAN, "Mean drift")
            z = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(1, 32, 4096).to("cuda:0")
            ora = st.mp.MeanPrefixPolicy(ora, z)
        await original(ora, encoder, cfg, pool, wire, msg)
        if k == "attempt2_mean":
            extra["mem_info"] = ora.info
        require(len(observed) == int(k in KEYS[2:]), "Wrong number of prefix calls")
        if raw and observed:
            extra["raw_prefix_sha256"] = observed[0]
        wire.send((seed, k, dict(latent_sha256=observed[0] if observed and not raw else None, **extra)))

    with patch.object(a, "interact_arena", measured), patch.object(wave, "prefill_latent_memory", capture), \
            patch.object(wave, "prefill_raw_experience", capture_raw):
        await a.arena_policy(fd, plan["model"])


def run_one(world, wire, out, plan, seed, key, first):
    from unittest.mock import patch

    sta = world.station
    reset, submit = sta.reset, sta.submit
    starts = []
    count = 0

    def observe_reset(*args, **kwargs):
        info = reset(*args, **kwargs)
        with sta.lock:
            require(not sta.rt and not sta.pending and sta.engine is None and sta.physics_tick == 0
                    and not sta.capture_ticks and not sta.control_events, "Clock reset failed")
            starts.append(sta.physics_tick)
        n.log("clock_v2", seed, key, "start_tick=0", REV)
        return info

    def observe_submit(*args, **kwargs):
        nonlocal count
        job = submit(*args, **kwargs)
        count += 1
        if count == 1 or count % 64 == 0:
            n.log("chunk", seed, key, count, "capture_tick", sta.capture_ticks[-1])
        return job

    signal.alarm(a.EPISODE_TIMEOUT)
    try:
        with patch.object(sta, "reset", observe_reset), patch.object(sta, "submit", observe_submit):
            result = world._run_one_attempt(wire, spec(plan, seed), tag(key), first)
        meta = sta.clock_metadata()
        who, label, extra = a.infra.receive(wire, 180)
    finally:
        signal.alarm(0)
    require((who, label, starts, count) == (seed, tag(key), [0], result["total_chunks"]), "Worker drift")
    require(not set(extra).intersection(result) or
            (key == "attempt2_mean" and result["mem_info"] is None), "Unexpected duplicate telemetry")
    result.update(**meta, **extra, capture_ticks=sta.capture_ticks.copy(), underflows=sta.underflows,
                  arm_path=result["motion"]["arm_path_m"], regrasp=result["regrasp_count"])
    if key == "attempt1" and not result["final_success"]:
        result["fail_pack_sha256"] = st.digest(pack(out, seed))
    return result


def trial(world, wire, out, plan, fp, seed):
    row = dict(**spec(plan, seed), plan_sha256=fp, reset=True, **dict.fromkeys(KEYS))
    for key in plan["conditions"]:
        first = row["attempt1"]
        if first and first["final_success"]:
            break
        partial = out / "attempts" / str(seed) / f"{key}.json"
        if partial.exists():
            saved = n.read(partial)
            require(saved["plan_sha256"] == fp and saved["seed"] == seed, "Partial metadata drift")
            result = saved["result"]
        else:
            n.log("start", plan["model"], seed, key)
            result = run_one(world, wire, out, plan, seed, key, first)
            check_attempt(out, plan, seed, key, result, first or result)
            publish(partial, dict(seed=seed, plan_sha256=fp, result=result))
            n.log("done", seed, key, result["final_success"], result["end_tick"], result["latent_sha256"])
        check_attempt(out, plan, seed, key, result, first or result)
        row[key] = result
    publish(out / f"seed-{seed}.json", row)
    verify(out, plan, fp, seed)
    n.log("complete seed", seed)


def cmd(python, plan, fp, role, index):
    return [str(python), "-Bu", "-m", MODULE, "--model", plan["model"], "--worker", role, fp, str(index)]


def lane(out, plan, fp, index):
    from ora.playground.stations import abc_da
    from ora.robot import yamctl

    require(Path(abc_da.__file__).resolve() == BUILD / "layout/ora/playground/stations/abc_da.py"
            and abc_da.SIMULATOR_REVISION == REV and abc_da.CLOCK_VERSION == "clock_v2"
            and Path(yamctl._tick_api()._name).resolve() == BUILD / n.read(BUILD / "manifest.json")["library"],
            "Station or C library fallback")
    n.log("station", abc_da.__file__, yamctl._tick_api()._name)
    signal.signal(signal.SIGALRM, st.timeout_attempt)
    parent, child = Pipe()
    proc = subprocess.Popen(cmd(n.NATIVE, plan, fp, "policy", child.fileno()), pass_fds=(child.fileno(),))
    child.close()
    world = None
    try:
        require(a.infra.receive(parent, 1800)["ready"], "Policy worker failed")
        world = a.ArenaStation()
        require(type(world.station) is abc_da.DaAbcStation and world.suite.budget(a.TASK) == 768, "Wrong station")
        for seed in DEV[index:] + DEV[:index]:
            with (out / "locks" / str(seed)).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                path = out / f"seed-{seed}.json"
                if path.exists():
                    verify(out, plan, fp, seed)
                else:
                    trial(world, parent, out, plan, fp, seed)
        parent.send(None)
    finally:
        if world is not None:
            world.station.close()
        parent.close()
        proc.wait(timeout=120)
    require(proc.returncode == 0, "Policy worker failed")


def card(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    require(not out.is_symlink() and out.resolve() == out, "Expected an isolated output directory")
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / "plan.json"
        if path.exists():
            require(n.read(path) == plan, "Plan changed")
        else:
            publish(path, plan)
        fp = st.digest(path)
        (out / "locks").mkdir(exist_ok=True)
        pending = [s for s in DEV if not (out / f"seed-{s}.json").exists()]
        workers = []
        for i in range(min(3, len(pending))):
            with (out / f"lane-{i}.log").open("a") as log:
                env = dict(os.environ, ABC_SIM_CACHE_DIR=str(out / f"cache-{i}"), ABC_PREFETCH="0",
                           ABC_MJB_CACHE="0", ARENA_MODEL_NAME=plan["model"])
                pr = subprocess.Popen(cmd(n.STATION, plan, fp, "lane", i),
                                      env=env, stdout=log, stderr=subprocess.STDOUT)
                workers.append(pr)
                n.log("lane", i, pr.pid, "plan", fp)
        codes = [pr.wait() for pr in workers]
        require(not any(codes), f"Lane failure: {codes}")
        rows = [verify(out, plan, fp, s) for s in DEV]
        failures = [r for r in rows if not r["attempt1"]["final_success"]]
        # Supplemental draws can have unequal denominators when distinct
        # Train scenes run out. Missing *scheduled* results still raise.
        scheduled = {k: [r for r in failures if "new_sources" not in plan or
                         k in plan["new_sources"][str(r["seed"])]]
                     for k in plan["conditions"][1:]}
        summary = dict(model=plan["model"], plan_sha256=fp, seeds=DEV, clock_version="clock_v2",
                       simulator_revision=REV, attempt1_wins=len(DEV) - len(failures),
                       first_failures=[r["seed"] for r in failures],
                       retry_wins={k: sum(r[k]["final_success"] for r in group)
                                   for k, group in scheduled.items()})
        if any(len(group) != len(failures) for group in scheduled.values()):
            summary.update(retry_counts={k: len(group) for k, group in scheduled.items()},
                           missing_draws={k: [r["seed"] for r in failures if r not in group]
                                          for k, group in scheduled.items()})
        if (out / "summary.json").exists():
            require(n.read(out / "summary.json") == summary, "Existing summary differs")
        else:
            publish(out / "summary.json", summary)
        n.log("complete", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=WEIGHTS)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    plan = make_plan(args.model)
    if args.check_only:
        print(json.dumps(plan))
        return
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    require(__debug__ and gpu == os.environ["MUJOCO_EGL_DEVICE_ID"] and os.environ["MUJOCO_GL"] == "egl",
            "Use a single run_card lease with EGL")
    require(gpu == ("1" if args.model in (MEMLESS, RAW) else "5"), "Wrong card for requested cohort")
    a.ARENA_ROOT = ROOT
    a.configure()
    out = ROOT / f"{args.model}_dev"
    if not args.worker:
        card(out, plan)
        return
    role, fp, index = args.worker
    require(st.digest(out / "plan.json") == fp and n.read(out / "plan.json") == plan, "Worker plan drift")
    if role == "lane":
        lane(out, plan, fp, int(index))
    elif role == "policy":
        asyncio.run(policy(out, plan, int(index)))
    else:
        raise ValueError(role)


if __name__ == "__main__":
    main()
