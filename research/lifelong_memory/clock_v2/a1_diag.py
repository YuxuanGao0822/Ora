"""One-shot, non-scoring replay of the three missing A1 E1 retries on Dev 2200."""
import argparse
import asyncio
import os
import struct
import subprocess
from unittest.mock import patch

from . import arena as c

MODEL = "cf_dpo_a1_ep1"
BASE = c.ROOT / f"{MODEL}_dev"
OUT = c.ROOT / f"{MODEL}_seed2200_diag"
FP = "b8d4bf88a1691cf4f2df08160be331b5ecb3f460e96ac91f20307a7fb3b46b1d"
MODULE = "research.lifelong_memory.clock_v2.a1_diag"
RETRIES = ("attempt2_failmem", "attempt2_randfail", "attempt2_mean")
require, sha, read = c.require, c.st.digest, c.n.read


def inputs():
    """Verify the original plan, including the actual seed 2200 controls. Read-only."""
    require(sha(BASE / "plan.json") == FP, "Parent plan drift")
    plan = read(BASE / "plan.json")
    c.V1, c.WEIGHTS = MODEL, {MODEL: plan["checkpoint_sha256"]["adapter_model.safetensors"]}
    c.ENCODER = plan["checkpoint_sha256"]["rich_encoder.pt"]
    c.frozen.SOURCE, c.frozen.MEAN = BASE, plan["mean_sha256"]
    expected = c.make_plan(MODEL)
    require(dict(expected, sha=plan["sha"]) == plan, "Mismatched checkpoint, clock or donors")
    rows = []
    for key, expected_hash in (
        ("attempt1", "552cc385c29452484d7b5709fdbaaa0597a0b8e58dcfb071abe2064892fe5a42"),
        ("attempt2_empty", "aba1dfee9693d56b4d7e0727db37092aa1b2c2c42b88e990c8ffc326048d3135"),
    ):
        path = BASE / "attempts/2200" / (key + ".json")
        require(sha(path) == expected_hash, "Parent partial changed")
        obj = read(path)
        require(obj["seed"] == 2200 and obj["plan_sha256"] == FP, "Wrong parent partial")
        rows.append(obj["result"])
        c.check_attempt(BASE, plan, 2200, key, rows[-1], rows[0])
        require(not rows[-1]["final_success"], "Unexpected parent success")
    return plan, rows[0]


async def observe_policy(plan, key, fd):
    from ..icl.cot_injector import FrozenOra, OpeningSession

    original_step = FrozenOra.step
    original_generate = OpeningSession.generate
    original_close = FrozenOra.close_episode
    record = dict(action_blocks=0, calls=0, done_id=None, exception=None)
    texts, action_tail = [], []

    async def step(ora, *args, **kwargs):
        record["calls"] += 1
        result = await original_step(ora, *args, **kwargs)
        record["action_blocks"] += int(result["actions"] is not None)
        record.update(done_id=result["done_id"], last_return=result["kind"])
        return result

    async def generate(hf, prepared, *args, **kwargs):
        n = int(prepared.input_ids.numel())
        record.update(last_input_tokens=n, resident_before_last=hf.resident_tokens,
                      available_before_last=hf.cfg.max_context_tokens - hf.resident_tokens - n,
                      minimum_available=hf.n_slots + 3)
        try:
            kind, ids, fired = await original_generate(hf, prepared, *args, **kwargs)
        except RuntimeError as exc:
            record["exception"] = str(exc)
            raise
        turn = dict(call=record["calls"], kind=kind, ids=list(ids), turn=hf.turn)
        if kind == "action":
            action_tail.append(turn)
        else:
            texts.append(turn)
        return kind, ids, fired

    async def close(ora):
        if ora.stream is not None:
            hf = ora.stream.session
            for turn in texts[-3:]:
                turn["text"] = ora.backend.policy.tokenizer.decode(turn["ids"], skip_special_tokens=False)
            record.update(resident_tokens=hf.resident_tokens, max_context_tokens=hf.cfg.max_context_tokens,
                          next_position=hf.next_position, protocol_done_id=hf.protocol.done_token_id,
                          tokens=hf.tokens.copy(), text_turns=len(texts), last_text_turns=texts[-3:],
                          generated_action_blocks=len(action_tail), last_actions=action_tail[-8:])
            c.publish(OUT / f"{key}.policy.json", record)
        return await original_close(ora)

    with patch.object(FrozenOra, "step", step), patch.object(OpeningSession, "generate", generate), \
            patch.object(FrozenOra, "close_episode", close):
        await c.policy(BASE, plan, fd)


def save_before_check(dest, plan, key, first, q, trace):
    path = dest / f"{key}.json"
    c.publish(path, dict(seed=2200, condition=key, diagnostic_only=True, parent_plan_sha256=FP,
                         first_pack_sha256=first["fail_pack_sha256"], policy=trace, result=q))
    # Retain the original eligibility decision, including a rejection. Never score here.
    try:
        c.check_attempt(BASE, plan, 2200, key, q, first)
        error = None
    except ValueError as exc:
        error = str(exc)
    c.st.check_attempt(q, first, True)
    require(struct.pack("<20d", *q["initial_state"]) == struct.pack("<20d", *first["initial_state"]),
            "State bytes differ")
    require(q["total_chunks"] == trace["generated_action_blocks"] == trace["action_blocks"],
            "Action count mismatch")
    require(q["clock_version"] == "clock_v2" and q["simulator_revision"] == c.REV
            and q["start_tick"] == q["capture_ticks"][0] == 0, "Clock mismatch")
    if key == RETRIES[0]:
        require(q["source_pack_sha256"] == first["fail_pack_sha256"], "Source mismatch")
    elif key == RETRIES[1]:
        require(q["source"] == plan["random_sources"]["2200"], "Donor mismatch")
    else:
        require(q["latent_sha256"] == plan["mean_sha256"], "Mean mismatch")
    verdict = dict(diagnostic_only=True, sha256=sha(path), official_check_error=error)
    c.publish(dest / f"{key}.check.json", verdict)
    c.n.log("saved", key, verdict, q["termination"], q["total_chunks"], q["final_success"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--worker", nargs=3)
    args = parser.parse_args()
    plan, first = inputs()
    if args.check_only:
        print(FP, first["fail_pack_sha256"], plan["random_sources"]["2200"], plan["mean_sha256"])
        return
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "3"
            and os.environ["MUJOCO_GL"] == "egl" and OUT.resolve() == OUT, "GPU 3 EGL only")
    if not args.worker:
        c.publish(OUT / "diagnostic_plan.json", dict(parent=plan, parent_sha256=FP, seed=2200,
                  diagnostic_only=True, retries=list(RETRIES), runner=c.make_plan(MODEL)["sha"]))
        workers = []
        for i, key in enumerate(RETRIES):
            target = OUT / key
            (target / "locks").mkdir(parents=True)
            env = dict(os.environ, ABC_SIM_CACHE_DIR=str(target / "cache"), ARENA_MODEL_NAME=MODEL)
            with (OUT / f"lane-{i}.log").open("x") as log:
                p = subprocess.Popen([str(c.n.STATION), "-Bu", "-m", MODULE, "--worker", "lane", key, "0"],
                                     env=env, stdout=log, stderr=subprocess.STDOUT)
                c.n.log("diagnostic lane", i, key, p.pid)
                workers.append(p)
        codes = [p.wait() for p in workers]
        require(not any(codes), f"Diagnostic lanes failed {codes}")
        c.publish(OUT / "diagnostic_checks.json", {k: read(OUT / f"{k}.check.json") for k in RETRIES})
        return
    role, key, index = args.worker
    require(key in RETRIES and read(OUT / "diagnostic_plan.json")["parent"] == plan, "Worker drift")
    c.a.ARENA_ROOT = OUT
    c.a.configure()
    if role == "policy":
        asyncio.run(observe_policy(plan, key, int(index)))
        return
    require(role == "lane" and index == "0", "Unknown lane")

    def trial(world, wire, out, spec, fp, seed):
        require(seed == 2200 and fp == FP, "Wrong scene")
        q = c.run_one(world, wire, out, spec, seed, key, first)
        save_before_check(OUT, spec, key, first, q, read(OUT / f"{key}.policy.json"))

    def child(python, spec, fp, role, fd):
        return [str(python), "-Bu", "-m", MODULE, "--worker", role, key, str(fd)]

    with patch.object(c, "cmd", child), patch.object(c, "DEV", [2200]), patch.object(c, "trial", trial):
        c.lane(OUT / key, plan, FP, 0)


if __name__ == "__main__":
    main()
