"""Two pre-registered RandFail retries for the 12 clock_v2 v1 E1 failures.

Run --check-only with native Python and no CUDA devices, then pass the printed
manifest digest to --manifest-sha256 under a single run_card.py 1 lease. Only
the two added conditions are scheduled. The original Dev directory is read-only.
"""
from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import random
import struct
from unittest.mock import patch

from . import arena as c

MODULE = "research.lifelong_memory.clock_v2.rand23"
BASE = c.ROOT / f"{c.V1}_dev"
OUT = c.ROOT / f"{c.V1}_rand23"
AUDIT = Path(__file__).resolve().parents[1] / "evidence/phase_a/cf-dpo-v1-ep1-clock-v2-20of20.json"
AUDIT_SHA = "8192b0062d69168d05f589476d21f348aebc3aed1f5587128b25e9aaf233b048"
SEEDS = (2200, 2201, 2204, 2205, 2207, 2210, 2211, 2212, 2214, 2215, 2218, 2219)
NEW = ("attempt2_rand_2", "attempt2_rand_3")
MANIFEST = OUT / "source_manifest.json"
require, read, digest = c.require, c.n.read, c.st.digest


def controls():
    """Verify all original results, first-failure packages and immutable inputs."""
    require(digest(AUDIT) == AUDIT_SHA, "Baseline audit changed")
    audit = read(AUDIT)
    plan = c.make_plan(c.V1)
    historical = read(BASE / "plan.json")
    fp = digest(BASE / "plan.json")
    require(fp == audit["plan_sha256"] and historical == audit["plan"]
            and dict(historical, sha=plan["sha"]) == plan, "Different protocol or checkpoint")
    require(digest(BASE / "summary.json") == audit["summary_sha256"]
            and audit["seeds"] == c.DEV, "Incomplete reference cohort")
    targets = {}
    for seed, row in zip(c.DEV, audit["rows"], strict=True):
        require(row["seed"] == seed and digest(BASE / f"seed-{seed}.json") == row["row_sha256"],
                f"Reference changed at {seed}")
        first = c.verify(BASE, historical, fp, seed)["attempt1"]
        if not first["final_success"]:
            targets[str(seed)] = dict(row_sha256=row["row_sha256"],
                                      pack_sha256=first["fail_pack_sha256"])
    require(list(map(int, targets)) == list(SEEDS), "Wrong first failures")
    return dict(plan, parent_plan_sha256=fp, parent_audit_sha256=AUDIT_SHA,
                parent_seeds=plan["seeds"], seeds=list(SEEDS), targets=targets,
                conditions=["attempt1", *NEW], reused=["attempt1"],
                sampling="Arena bank order, immutable rich_exp_v3 caches only. Exclude all Rand-1 scenes in the 12 failures. "
                         "Draw j=2 then 3 in ascending target order with Python "
                         "Random('clock-v2-v1-ep1:{seed}:{j}').choice, removing whole donor scenes.")


def draw(pool, rand1):
    used = {s["seed"] for s in rand1.values()}
    result = {s: {} for s in rand1}
    for j, key in enumerate(NEW, 2):
        for seed in sorted(rand1):
            remaining = [x for x in pool if x["seed"] not in used]
            require(remaining, "Insufficient distinct Train donors")
            x = random.Random(f"clock-v2-v1-ep1:{seed}:{j}").choice(remaining)
            result[seed][key] = x
            used.add(x["seed"])
    return result


def manifest(plan, freeze):
    """Draw exactly once before the lease. Station workers only verify frozen sources."""
    pool = [x for x in read(c.a.ROOT / "bank_index.json")["tasks"][c.a.TASK]
            if not x["final_success"] and 1000 <= int(x["seed"]) < 1050 and x["saved_turns"] >= 2]
    r1 = {s: plan["random_sources"][str(s)] for s in SEEDS}
    if freeze and not MANIFEST.exists():
        require(not any(OUT.iterdir()), "Refusing unbound output files")
        cached = [x for x in pool if (c.a.ROOT / x["traj_dir"] / "rich_exp_v3.pt").is_file()]
        donors = draw(cached, r1)
        extra = {str(s): {k: c.st.source_info(group[k]) for k in NEW}
                 for s, group in donors.items()}
        c.publish(MANIFEST, dict(plan, new_sources=extra))
    saved = read(MANIFEST)
    extra = saved["new_sources"]
    require(saved == dict(plan, new_sources=extra) and set(extra) == set(plan["targets"]),
            "Preregistered inputs changed")
    for field in ("seed", "traj_dir", "rich_exp_sha256"):
        old = {x[field] for x in r1.values()}
        new = {group[k][field] for group in extra.values() for k in NEW}
        require(len(new) == 24 and not new.intersection(old), f"Repeated donor {field}")
    for group in extra.values():
        require(set(group) == set(NEW), "Wrong draws")
        for src in group.values():
            entries = [x for x in pool if all(x[k] == src[k] for k in ("seed", "policy_seed", "traj_dir"))]
            require(len(entries) == 1 and entries[0]["role"] == "train", "Donor outside Train pool")
            if freeze:
                require(src == c.st.source_info(entries[0]), "Invalid cached transition or hash")
    return saved


def validate(plan, fp, seed, key, first, saved):
    require(seed in SEEDS and key in NEW and not first["final_success"], "Unscheduled retry")
    require(saved["manifest_sha256"] == fp and saved["spec"] == c.spec(plan, seed)
            and saved["condition"] == key and saved["source"] == plan["new_sources"][str(seed)][key]
            and saved["first_pack_sha256"] == first["fail_pack_sha256"], "Retry metadata drift")
    result = saved["result"]
    c.check_attempt(OUT, plan, seed, key, result, first)
    require(struct.pack("<20d", *result["initial_state"]) == struct.pack("<20d", *first["initial_state"]),
            "Proprioception byte mismatch")
    return result


def first_attempt(plan, seed):
    target = plan["targets"][str(seed)]
    path = BASE / f"seed-{seed}.json"
    require(digest(path) == target["row_sha256"] and digest(c.pack(BASE, seed)) == target["pack_sha256"],
            "Historical episode changed")
    return read(path)["attempt1"]


def row_for(out, plan, fp, seed, execute=None):
    first = first_attempt(plan, seed)
    row = dict(**c.spec(plan, seed), manifest_sha256=fp, reset=True, attempt1=first,
               attempt1_reused=True)
    for key in NEW:
        path = out / "attempts" / str(seed) / f"{key}.json"
        source = plan["new_sources"][str(seed)][key]
        if not path.exists():
            require(execute is not None, "Missing partial for published seed")
            c.n.log("start", c.V1, seed, key, "donor", source["seed"])
            result = execute(key, first)
            saved = dict(spec=c.spec(plan, seed), manifest_sha256=fp, condition=key, source=source,
                         first_pack_sha256=first["fail_pack_sha256"], result=result)
            validate(plan, fp, seed, key, first, saved)
            c.publish(path, saved)
            c.n.log("done", seed, key, result["final_success"], result["end_tick"], result["latent_sha256"])
        row[key] = validate(plan, fp, seed, key, first, read(path))
    return row


def verify(out, plan, fp, seed):
    row = row_for(out, plan, fp, seed)
    require(read(out / f"seed-{seed}.json") == row, "Published row changed")
    return row


def trial(world, wire, out, plan, fp, seed):
    def execute(key, first):
        return c.run_one(world, wire, out, plan, seed, key, first)

    row = row_for(out, plan, fp, seed, execute)
    c.publish(out / f"seed-{seed}.json", row)
    c.n.log("complete seed", seed)


async def policy(plan, fd):
    """Delegate to the native RandFail path with a singleton immutable donor pool."""
    from ..wave4_mem import wave4_1_1 as wave

    original = c.a.interact_arena

    async def selected(ora, encoder, cfg, pool, wire, msg):
        seed, key = msg["spec"]["seed"], msg["attempt_tag"]
        require(seed in SEEDS and key in NEW, "Unregistered policy request")
        src = plan["new_sources"][str(seed)][key]
        donor = [x for x in pool if x["traj_dir"] == src["traj_dir"]]
        require(len(donor) == 1 and donor[0]["seed"] == src["seed"]
                and donor[0]["policy_seed"] == src["policy_seed"], "Wrong policy donor")

        def load(_model, _policy, pick):
            require(pick is donor[0], "Source substitution")
            return c.st.load_rich(src)

        with patch.object(wave, "load_or_build_rich_experience", load):
            await original(ora, encoder, cfg, donor, wire, dict(msg, attempt_tag="attempt2_randfail"))

    # c.policy validates the historical failure path and fingerprints the actual injected tensor.
    with patch.object(c.a, "interact_arena", selected):
        await c.policy(BASE, dict(plan, conditions=list(NEW)), fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[c.V1], default=c.V1)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-only", action="store_true")
    action.add_argument("--manifest-sha256")
    action.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    require(__debug__ and OUT.resolve() == OUT and OUT != BASE, "Wrong output path or disabled asserts")
    plan = controls()
    if args.check_only:
        OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    plan = manifest(plan, args.check_only)
    fp = digest(MANIFEST)
    if args.check_only:
        print("clock_v2", c.REV, "12/12 failures checked, 24 unique new donors, manifest", fp)
        return
    require(os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"
            and os.environ["MUJOCO_GL"] == "egl", "Use GPU 1 via run_card with EGL")
    require(fp == (args.worker[1] if args.worker else args.manifest_sha256), "Manifest digest mismatch")
    c.a.ARENA_ROOT = OUT
    c.a.configure()
    # Only in these processes: retain the deployed controller, locks, worker protocol,
    # station, timing checks and checkpoint loader. Replace the cohort and trial callbacks.
    with patch.object(c, "MODULE", MODULE), patch.object(c, "DEV", list(SEEDS)), \
            patch.object(c, "KEYS", (*c.KEYS, *NEW)), patch.object(c, "trial", trial), \
            patch.object(c, "verify", verify):
        if not args.worker:
            c.card(OUT, plan)
            return
        require(digest(OUT / "plan.json") == fp, "Worker plan drift")
        role, _, index = args.worker
        if role == "lane":
            c.lane(OUT, plan, fp, int(index))
        elif role == "policy":
            asyncio.run(policy(plan, int(index)))
        else:
            raise ValueError(role)


if __name__ == "__main__":
    main()
