"""Fixed v1 epoch-1 Dev specificity test. Run with the native Python interpreter.

--check-only freezes all sources and checks the existing controls on CPU.
--gpu N checks the same manifest before requesting one three-lane card lease.
Only missing Rand-2, Rand-3 and Mean retries run. No training or new first trials.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import itertools
import json
import math
from multiprocessing.connection import Connection, Pipe
import os
from pathlib import Path
import random
import signal
from statistics import fmean
import subprocess
import sys

from . import audit_phase_a as audit, eval_arena_a as arena, mean_prefix_probe as mp
from ..icl_v2.audit_v2 import block_bootstrap_ci

MODULE = "research.lifelong_memory.wave4_mem.specificity_stress_test"
MODEL = "cf_dpo_v1_ep1"
ROOT = arena.ROOT / "specificity_stress"
SEEDS = (2200, 2201, 2202, 2203, 2204, 2205, 2209, 2210, 2212)
# Reconstructed in the 20/20 audit. Arena did not save donor hashes at evaluation.
RAND1 = ((1033, 1), (1037, 0), (1017, 0), (1009, 0), (1014, 0),
         (1043, 0), (1027, 1), (1048, 0), (1033, 1))
BASELINES = {"Empty": audit.EMPTY, "Relevant": audit.FAIL, "Rand-1": audit.RAND}
NEW = ("Rand-2", "Rand-3", "Mean")
COLUMNS = (*BASELINES, *NEW)
BUDGET = 768
native = arena.native


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint():
    path = arena.checkpoint_dir(arena.ARENA_MODELS[MODEL])
    expected = arena.ROOT / "checkpoints/cf_dpo_w411_latent_fail_v1_motor_mean/epoch_1"
    require(path == expected, "Checkpoint must be v1 epoch 1")
    return path


def check_attempt(attempt, first, memory, *, prefix_info=mp.PREFIX_INFO):
    mp._check_reset(attempt, first)
    require(attempt["mem_info"] == (prefix_info if memory else None), "Unexpected prefix")
    require(len(attempt["initial_image_sha256"]) == 3 and len(attempt["initial_state"]) == 20,
            "Incomplete initial state")
    require(isinstance(attempt["final_success"], bool) and 0 < attempt["total_chunks"] <= BUDGET
            and (attempt["termination"] != "chunk_budget" or attempt["total_chunks"] == BUDGET),
            "Missing terminal result or wrong chunk budget")
    require(len(attempt["first_action_tokens"]) == 5 and isinstance(attempt["opening_think"], str)
            and len(attempt["motion"]["arm_path_m"]) == 2, "Incomplete Arena telemetry")


def controls():
    """Verify the denominator as well as each of the nine complete failure blocks."""
    rows, hashes = {}, {}
    for seed in arena.DEV_SEEDS:
        path = arena.result_path(MODEL, "dev", seed)
        row = native.read(path)
        first = row[audit.FIRST]
        require((row["model_name"], row["seed"], row["task_id"], row["split"], row["decoding"],
                 row["sha"]) == (MODEL, seed, arena.TASK, "dev", "deterministic", "710d09e")
                and row["reset"] and first["attempt_tag"] == "attempt1_empty", f"Invalid Dev row {seed}")
        check_attempt(first, first, False)
        require(first["final_success"] == (seed not in SEEDS), f"Failure cohort changed at {seed}")
        hashes[str(seed)] = digest(path)
        if seed in SEEDS:
            rows[seed] = mp.source_row(MODEL, seed)
            for label, key in BASELINES.items():
                check_attempt(rows[seed][key], first, label != "Empty")
    require(tuple(rows) == SEEDS and len(hashes) == 20, "Expected the fixed nine of 20")
    return rows, hashes


def draw_sources(pool):
    """Keep Arena order for R1. Independent keyed streams, sampling without replacement.

    The historical 2200 and 2212 R1 assignments coincide. Reserve ALL historical
    source scenes first, then exclude every newly drawn scene across targets.
    """
    draws = {}
    for seed, expected in zip(SEEDS, RAND1, strict=True):
        pick = random.Random(seed * 97 + 13).choice(pool)
        require((pick["seed"], pick["policy_seed"]) == expected, f"Rand-1 drift at {seed}")
        draws[seed] = {"Rand-1": pick}
    used = {r["Rand-1"]["seed"] for r in draws.values()}
    for j in (2, 3):
        for seed in SEEDS:
            remaining = [r for r in pool if r["seed"] not in used]
            require(remaining, "Insufficient distinct Train scenes")
            pick = random.Random(f"specificity-v1:{seed}:{j}").choice(remaining)
            draws[seed][f"Rand-{j}"] = pick
            used.add(pick["seed"])
    return draws


def load_rich(source):
    """Never build missing caches. Verify frozen bytes again at consumption."""
    import torch

    seed, policy = source["seed"], source["policy_seed"]
    expected = f"trajs/{arena.TASK}/seed-{seed}-p{policy}"
    require(source["traj_dir"] == expected and 1000 <= seed < 1050, "Invalid Train path")
    path = arena.ROOT / expected / "rich_exp_v3.pt"
    require(digest(path) == source["rich_exp_sha256"], f"Failure cache changed: {path}")
    rich = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    chunks = rich["transition_chunks"]
    require(rich["schema"] == "rich_exp_v3_exact_1chunk" and not rich["is_win"]
            and rich["act_slots"].shape == (16, 5) and len(set(chunks)) == len(chunks) == 16
            and list(chunks) == sorted(chunks) and 1 <= chunks[0] <= chunks[-1] < 160,
            f"Invalid failure transitions: {path}")
    return rich


def source_info(entry):
    require(entry["role"] == "train" and entry["task_id"] == arena.TASK and not entry["final_success"],
            "Expected a same-task Train failure")
    src = {k: entry[k] for k in ("seed", "policy_seed", "traj_dir")}
    src["rich_exp_sha256"] = digest(arena.ROOT / src["traj_dir"] / "rich_exp_v3.pt")
    rich = load_rich(src)
    require(rich["prompt"] == entry["prompt"], "Wrong cached task")
    chunks = rich["transition_chunks"]
    return dict(src, chunk_span=[chunks[0], chunks[-1] + 1], transition_chunks=chunks)


def source_manifest(sha, hashes):
    from .cfg_probe import _rand_fail_pool

    folder = checkpoint()
    artifacts = {f: digest(folder / f) for f in
                 ("adapter_config.json", "adapter_model.safetensors", "rich_encoder.pt")}
    pool = _rand_fail_pool()
    draws = draw_sources(pool)
    sources, usage = {}, defaultdict(list)
    for seed, group in draws.items():
        row = {key: source_info(entry) for key, entry in group.items()}
        for field in ("seed", "traj_dir", "rich_exp_sha256"):
            require(len({r[field] for r in row.values()}) == 3, f"Donor overlap at {seed}: {field}")
        for label, src in row.items():
            usage[src["rich_exp_sha256"]].append([seed, label])
        sources[str(seed)] = row
    collisions = [v for v in usage.values() if len(v) > 1]
    require(collisions == [[[2200, "Rand-1"], [2212, "Rand-1"]]], "Unexpected donor reuse")
    prefix, diag = mp.build_prefix(MODEL)
    require(Path(diag["checkpoint"]) == folder / "rich_encoder.pt" and diag["n_train"] == 25
            and diag["shape"] == [1, 32, 4096], "Wrong mean source")
    return dict(sha=sha, model=MODEL, split="dev", decoding="deterministic", budget=BUDGET,
                checkpoint=str(folder), checkpoint_sha256=artifacts, arena_sha256=hashes,
                bank_sha256=digest(arena.ROOT / "bank_index.json"), pool_size=len(pool),
                seeds=list(SEEDS), new_conditions=list(NEW), random_sources=sources,
                rand1_provenance="Reconstructed from ordered Arena pool. Hashes measured at preflight.",
                sampling="R1 Random(97*seed+13). R2 then R3 Random('specificity-v1:seed:j') "
                         "in ascending target order, excluding all previously used Train scenes.",
                chunk_span="Inclusive, from first transition to last transition + 1",
                unique_random_sources=len(usage), historical_collisions=collisions,
                mean=diag), prefix


def paired(units, denominator):
    """One signed integer per target. Avoid rounding thirds before exact enumeration."""
    n = len(units)
    nz = [v for v in units if v]
    pos = sum(v > 0 for v in nz)
    m = len(nz)
    extreme = sum(abs(sum(x * s for x, s in zip(nz, signs))) >= abs(sum(nz))
                  for signs in itertools.product((-1, 1), repeat=m))
    sign = sum(math.comb(m, k) for k in range(m + 1) if abs(2*k - m) >= abs(2*pos - m))
    scale = 100 / denominator
    delta = fmean(units) * scale
    # Primary interval resamples the nine rows jointly, holding the first 11
    # wins fixed. Also report the standard 20-seed Dev bootstrap separately.
    ci = list(block_bootstrap_ci([x * scale for x in units]))
    all_units = dict(zip(SEEDS, units, strict=True))
    full = [all_units.get(s, 0) * scale for s in arena.DEV_SEEDS]
    return dict(n_clusters=n, positive=pos, negative=m-pos, ties=n-m, delta_pp=delta, ci95_pp=ci,
                p_sign_flip=extreme / 2**m, p_sign=sign / 2**m, overall_delta_pp=delta*n/20,
                overall_ci95_pp=[x*n/20 for x in ci],
                dev20_bootstrap_ci95_pp=list(block_bootstrap_ci(full)))


def cluster_stats(matrix):
    require(set(matrix) == set(SEEDS), "Need all nine first failures")
    specific, mean = [], []
    for s in SEEDS:
        row = matrix[s]
        require(set(row) == set(COLUMNS) and all(v in (0, 1) for v in row.values()),
                f"Incomplete or nonbinary row {s}")
        specific.append(3 * row["Relevant"] - sum(row[f"Rand-{i}"] for i in range(1, 4)))
        mean.append(row["Relevant"] - row["Mean"])
    return dict(delta_specific=paired(specific, 3), delta_mean=paired(mean, 1))


def behavior(attempts):
    result = {}
    for name, a in attempts.items():
        comparisons = {}
        for ref in ("Empty", "Relevant"):
            metrics = mp.compare(a, attempts[ref])
            comparisons[ref] = {k: metrics[k] for k in
                                ("fsq_overlap", "matching_slots", "opening_similarity", "path_delta_m")}
        result[name] = dict(success=a["final_success"], chunks=a["total_chunks"],
                            first_action_tokens=a["first_action_tokens"],
                            arm_path_m=a["motion"]["arm_path_m"],
                            total_path_m=round(sum(a["motion"]["arm_path_m"]), 4),
                            vs=comparisons)
    return result


def path_summary(telemetry):
    return {k: dict(mean_total_path_m=fmean(t[k]["total_path_m"] for t in telemetry.values()),
                    shorter_than_relevant=sum(t[k]["total_path_m"] < t["Relevant"]["total_path_m"]
                                              for t in telemetry.values()))
            for k in telemetry[SEEDS[0]]}


def baseline_attempts(row):
    return {label: row[key] for label, key in BASELINES.items()}


def baseline_check(rows):
    arms = {s: baseline_attempts(row) for s, row in rows.items()}
    stats = paired([int(arms[s]["Relevant"]["final_success"]) -
                    int(arms[s]["Rand-1"]["final_success"]) for s in SEEDS], 1)
    require((stats["positive"], stats["negative"], stats["p_sign"]) == (4, 1, .375),
            "Historical contrast mismatch")
    return dict(relevant_vs_rand1=stats, paths=path_summary({s: behavior(r) for s, r in arms.items()}))


def freeze(out, manifest, prefix):
    """Called under the run lock before requesting a GPU. Never silently redraw."""
    import torch

    path = out / "source_manifest.json"
    binary = out / "mean.bf16"
    expected = manifest["mean"]["bf16_sha256"]
    data = prefix.bfloat16().contiguous().view(torch.uint8).numpy().tobytes()
    require(hashlib.sha256(data).hexdigest() == expected, "Mean precision mismatch")
    if path.exists():
        require(native.read(path) == manifest, "Source manifest changed")
    else:
        require(not any(out.glob("*/seed-*.json")), "Unbound retries without manifest")
        if not binary.exists():
            with binary.open("xb") as f:
                f.write(data)
        require(digest(binary) == expected, "Conflicting mean prefix")
        native.write(path, manifest)
    require(digest(binary) == expected, "Corrupt mean prefix")
    return digest(path)


def read_manifest(out, fingerprint):
    path = out / "source_manifest.json"
    require(digest(path) == fingerprint, "Source manifest changed during execution")
    manifest = native.read(path)
    require(out == ROOT / manifest["sha"] / MODEL and manifest["model"] == MODEL, "Wrong run")
    return manifest


def spec_for(seed, condition, manifest):
    require(seed in SEEDS and condition in NEW, "Only the 27 predeclared Dev retries are allowed")
    return dict(task_id=arena.TASK, model_name=MODEL, split="dev", decoding="deterministic",
                sha=manifest["sha"], seed=seed, condition=condition)


def tag_for(condition):
    return mp.TAG if condition == "Mean" else "attempt2_" + condition.lower().replace("-", "_")


def result_file(out, seed, condition):
    return out / condition / f"seed-{seed}.json"


def read_result(out, seed, condition, first, manifest, fingerprint):
    r = native.read(result_file(out, seed, condition))
    require(r["spec"] == spec_for(seed, condition, manifest) and r["manifest_sha256"] == fingerprint
            and r["retry"]["attempt_tag"] == tag_for(condition), "Wrong source or condition on resume")
    check_attempt(r["retry"], first, True)
    return r["retry"]


def remaining(out, rows, manifest, fingerprint):
    """Three balanced lanes. On resume each valid (seed, condition) is skipped separately."""
    lanes = [[], [], []]
    for i, seed in enumerate(SEEDS):
        for j, condition in enumerate(NEW):
            if result_file(out, seed, condition).exists():
                read_result(out, seed, condition, rows[seed][audit.FIRST], manifest, fingerprint)
            else:
                lanes[(i + j) % 3].append((seed, condition))
    return lanes


def export(out, rows, manifest, fingerprint):
    matrix, telemetry = {}, {}
    for s in SEEDS:
        attempts = baseline_attempts(rows[s])
        for key in NEW:
            attempts[key] = read_result(out, s, key, rows[s][audit.FIRST], manifest, fingerprint)
        matrix[s] = {k: int(a["final_success"]) for k, a in attempts.items()}
        telemetry[s] = behavior(attempts)
    stats = cluster_stats(matrix)
    rates = {}
    for k in COLUMNS:
        count = sum(row[k] for row in matrix.values())
        rates[k] = dict(recovered=count, conditional_sr=count/9, overall_sr=(11+count)/20)
    rates["Random_avg"] = {stat: fmean(rates[f"Rand-{j}"][stat] for j in (1, 2, 3))
                           for stat in ("conditional_sr", "overall_sr")}
    summary = dict(model=MODEL, manifest_sha256=fingerprint, matrix=matrix, rates=rates,
                   paths=path_summary(telemetry), **stats,
                   interpretation="Success at termination. Specific = Relevant minus mean of three draws "
                   "within target. Mean = Relevant minus Mean. Bootstrap 20000 rows with RNG 20261225. "
                   "overall_ci95_pp fixes 11 first wins. dev20_bootstrap_ci95_pp resamples 20 seeds. "
                   "p_sign is exact binomial excluding ties. p_sign_flip preserves magnitudes. "
                   "Both are two-sided, unadjusted and unchanged by adding 11 tied first wins. "
                   "Inference conditions on assigned donors, including shared historical Rand-1.")
    native.write(out / "behavior.json", telemetry)
    with (out / "outcomes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Seed", *COLUMNS])
        writer.writeheader()
        writer.writerows(dict(Seed=s, **row) for s, row in matrix.items())
    native.write(out / "summary.json", summary)
    return summary


def prefix_for(spec, manifest, mean, encoder, embed):
    import torch

    seed, condition = spec["seed"], spec["condition"]
    require(spec == spec_for(seed, condition, manifest), "Unexpected policy request")
    if condition == "Mean":
        return mean
    source = manifest["random_sources"][str(seed)][condition]
    rich = load_rich(source)
    with torch.no_grad():
        # Same frozen GPU encoder and embedding lookup as interact_arena's RandFail.
        return encoder(rich, embed)


async def policy(fd, out, fingerprint):
    import torch
    from peft import PeftModel
    from ..icl.cot_injector import FrozenOra
    from .wave4_1_1 import RichLatentMemoryFormer

    manifest = read_manifest(out, fingerprint)
    folder = checkpoint()
    for filename, sha in manifest["checkpoint_sha256"].items():
        require(digest(folder / filename) == sha, f"Checkpoint drift: {filename}")
    data = bytearray((out / "mean.bf16").read_bytes())
    require(hashlib.sha256(data).hexdigest() == manifest["mean"]["bf16_sha256"], "Mean drift")
    with Connection(fd) as wire:
        ora = FrozenOra(native.MODEL)
        try:
            engine = PeftModel.from_pretrained(ora.backend.engine, str(folder), is_trainable=False).eval()
            ora.backend.engine = engine
            embed = engine.get_base_model().get_input_embeddings()
            device = embed.weight.device
            mean = torch.frombuffer(data, dtype=torch.bfloat16).reshape(1, 32, 4096).to(device)
            encoder = RichLatentMemoryFormer(k_lat=32).to(device).eval().requires_grad_(False)
            encoder.load_state_dict(torch.load(folder / "rich_encoder.pt", map_location=device, weights_only=True))
            wire.send(fingerprint)
            while msg := arena.infra.receive(wire, arena.HARD_TIMEOUT):
                spec = msg["spec"]
                require(msg["attempt_tag"] == tag_for(spec["condition"]) and msg["fail_pack_path"] is None,
                        "Unexpected memory path")
                z = prefix_for(spec, manifest, mean, encoder, embed)
                # The neutral retry tags bypass Arena's built-in random draw and failure writer.
                wrapped = mp.MeanPrefixPolicy(ora, z)
                await arena.interact_arena(wrapped, None, arena.ARENA_MODELS[MODEL], [], wire, msg)
                wire.send((spec, wrapped.info))
        finally:
            ora.shutdown()


def retry_one(world, wire, spec, first):
    require(world.suite.budget(arena.TASK) == BUDGET, "Wrong ABC chunk budget")
    reset = dict(initial_image_sha256=first["initial_image_sha256"],
                 initial_state=first["initial_state"], fail_pack_path=None)
    tag = tag_for(spec["condition"])
    retry = world._run_one_attempt(wire, spec, tag, reset)
    echo, info = arena.infra.receive(wire, arena.EPISODE_TIMEOUT)
    require(echo == spec and retry["attempt_tag"] == tag and retry["mem_info"] is None
            and info == mp.PREFIX_INFO, "Missing, duplicate or misdirected prefill")
    retry["mem_info"] = info
    check_attempt(retry, first, True)
    return retry


def timeout_attempt(*_):
    raise TimeoutError("Specificity retry exceeded the Arena timeout")


def lane(out, fingerprint, jobs):
    manifest = read_manifest(out, fingerprint)
    signal.signal(signal.SIGALRM, timeout_attempt)
    parent, child = Pipe()
    proc = subprocess.Popen([str(native.NATIVE), "-Bu", "-m", MODULE, "_policy",
                             str(out), fingerprint, str(child.fileno())], pass_fds=(child.fileno(),))
    child.close()
    try:
        require(arena.infra.receive(parent, 1800) == fingerprint, "Policy startup failed")
        world = arena.ArenaStation()
        try:
            for seed, condition in jobs:
                spec = spec_for(seed, condition, manifest)
                path = arena.result_path(MODEL, "dev", seed)
                require(digest(path) == manifest["arena_sha256"][str(seed)], "Changed Arena baseline")
                result = result_file(out, seed, condition)
                require(not result.exists(), f"Retry already exists: {result}")
                native.log("start", MODEL, seed, condition)
                signal.alarm(arena.EPISODE_TIMEOUT)
                try:
                    retry = retry_one(world, parent, spec, native.read(path)[audit.FIRST])
                finally:
                    signal.alarm(0)
                native.write(result, dict(spec=spec, manifest_sha256=fingerprint, retry=retry))
                native.log("done", seed, condition, retry["final_success"])
        finally:
            world.station.close()
        parent.send(None)
    finally:
        parent.close()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait()
    require(proc.returncode == 0, "Policy worker failed")


def card(out, fingerprint, jobs):
    def worker(i):
        if jobs[i]:
            cache = out / "cache" / f"lane-{i}"
            cache.mkdir(parents=True, exist_ok=True)
            subprocess.run([str(native.STATION), "-Bu", "-m", MODULE, "_lane", str(out),
                            fingerprint, json.dumps(jobs[i])], check=True,
                           env=dict(os.environ, ABC_SIM_CACHE_DIR=str(cache)))

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker, range(3)))


def launch(gpu, out, fingerprint, lanes):
    env = dict(os.environ, ORA_RUNTIME=str(native.R), ORA_REPO=str(native.REPO),
               PYTHONPATH=f"{native.SIM}/layout:{native.SIM}/abc-rigor:{native.REPO}",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               ABC_PREFETCH="0", ABC_MJB_CACHE="0", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    subprocess.run(["python3", "followup-01/run_card.py", str(gpu), str(native.STATION), "-Bu",
                    "-m", MODULE, "_card", str(out), fingerprint, json.dumps(lanes)],
                   cwd=native.R, env=env, check=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=(MODEL,), default=MODEL)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--gpu", type=int, choices=native.GPUS)
    args = p.parse_args(argv)
    if args.check_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(2)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=native.REPO, text=True).strip()
    out = ROOT / sha / MODEL
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, hashes = controls()
        check = baseline_check(rows)
        manifest, prefix = source_manifest(sha, hashes)
        fingerprint = freeze(out, manifest, prefix)
        lanes = remaining(out, rows, manifest, fingerprint)
        pending = sum(map(len, lanes))
        diag = manifest["mean"]
        check.update(sha=sha, model=MODEL, manifest_sha256=fingerprint, pending=pending,
                     unique_random_sources=manifest["unique_random_sources"],
                     historical_collisions=manifest["historical_collisions"],
                     mean_bf16_sha256=diag["bf16_sha256"], mean_cosine=fmean(diag["cosine_to_mean"]),
                     mean_slot_norm=fmean(diag["target_norms"]), max_match_error=diag["max_abs_norm_error"])
        native.write(out / "preflight.json", check)
        native.log(out, json.dumps(check, allow_nan=False))
        if args.check_only:
            require(not torch.cuda.is_initialized(), "Unexpected CUDA initialization")
            return
        if pending:
            launch(args.gpu, out, fingerprint, lanes)
        native.log(json.dumps(export(out, rows, manifest, fingerprint), allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1:2] == ["_policy"]:
        asyncio.run(policy(int(sys.argv[4]), Path(sys.argv[2]), sys.argv[3]))
    elif sys.argv[1:2] == ["_lane"]:
        lane(Path(sys.argv[2]), sys.argv[3], json.loads(sys.argv[4]))
    elif sys.argv[1:2] == ["_card"]:
        card(Path(sys.argv[2]), sys.argv[3], json.loads(sys.argv[4]))
    else:
        main()
