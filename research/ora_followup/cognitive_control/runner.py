"""Run from ora-runtime with venv-native/bin/python -IBu /.../runner.py {smoke,run} SHA."""
from __future__ import annotations

import asyncio
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import perf_counter, time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
ROOT = RT / "followup-11-cognitive-control"
GPUS = "13456"
V1 = tuple("reasoning_pnp_" + name for name in (
    "d_knapsack", "c_balance_two_totals", "a_rotate_90", "a_mirror_image",
    "c_build_target_length", "e_fix_sequence_error", "f_two_towers",
))
GUARDS = ("load_plates_into_dish_rack", "put_plastic_bottles_in_bin")


def matrix():
    for task in V1 + GUARDS:
        v1 = task in V1
        for seed in range(20):
            for arm in ("Base", "FoldOnly", "Unified"):
                count = 8 if v1 and seed < 10 and arm == "Unified" else 1
                for sample in range(count):
                    yield dict(id=f"{task}-{seed:02d}-{arm}-{sample}", task=task, seed=seed,
                               suite="v1" if v1 else "abc_crank", arm=arm, sample=sample,
                               budget=1152 if v1 else 768, policy_seed=10000 + seed if v1 else 0,
                               text_T=0.6 if sample else 0.0, top_k=20 if sample else 10)


def claim_jobs(root):
    """One advisory lock per episode. Completed results survive restarts."""
    jobs = list(matrix())
    random.Random(1103).shuffle(jobs)
    # Interleave arms within seed blocks. Keep a complete @8 bundle in each block.
    jobs.sort(key=lambda j: (j["seed"] % 10, bool(j["sample"])))
    for job in jobs:
        if (root / "finish").exists():
            break
        folder = root / "episodes" / job["id"]
        folder.mkdir(exist_ok=True)
        with (folder / "lock").open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not (folder / "result.json").exists():
                yield job, folder


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


async def episode(job, folder, station, model, *, stall_chunks=120):
    import numpy as np
    from research.ora_followup.cognitive_control.session import cognition, literal, motor_step, observe

    reset = perf_counter()
    task, images, state = station.reset(job["seed"], job["task"])
    started = perf_counter()  # Suite.trial starts after reset and initial camera capture
    obs = observe(images, state)
    rounds, legs = [], []
    chunks = folds = 0
    anchor = plan = None
    prompt = task
    cognitive_s = fold_s = 0.

    async def think(trigger):
        row = await cognition(model, job, folder, task, obs, images, chunks, trigger, len(rounds))
        rounds.append(row)
        write(folder / f"round-{len(rounds)}.json", row)
        return row

    if job["arm"] == "Unified":
        t0 = perf_counter()
        plan = (await think("start"))["value"]
        if plan:
            prompt = f"{task}\n[Opening Plan]\n{literal(plan)}"
        cognitive_s += perf_counter() - t0

    while True:
        # Only positions of the two measured end effectors, in metres.
        reference, moved = obs.state.reshape(2, 10)[:, :3], chunks
        start_chunk, leg_start = chunks, perf_counter()
        first_response_s = None
        async with model.session(prompt, job["policy_seed"]) as stream:
            if folds:
                overhead = perf_counter() - restart
                cognitive_s += overhead
                fold_s += overhead
            while chunks < job["budget"]:
                try:
                    action = await motor_step(stream, obs)
                except RuntimeError as exc:
                    if not str(exc).startswith("context budget exhausted"):
                        raise
                    trigger = "token_limit"
                    break
                if first_response_s is None:
                    first_response_s = perf_counter() - leg_start
                if action is None:
                    trigger = "done"
                    break
                chunks += 1
                images, state = station.step(action, last=chunks == job["budget"])
                obs = observe(images, state)
                if chunks % 100 == 0:
                    print("CHUNK", job["id"], chunks, round(perf_counter() - started, 1), flush=True)
                if job["arm"] != "Base" and chunks < job["budget"]:
                    position = obs.state.reshape(2, 10)[:, :3]
                    if np.linalg.norm(position - reference, axis=1).max() >= .01:
                        reference, moved = position, chunks
                    if chunks - moved >= stall_chunks:
                        trigger = "stall"
                        break
            else:
                trigger = "budget"
            t0 = perf_counter()
            legs.append(dict(start=start_chunk, end=chunks, prompt=stream.prompt, trigger=trigger,
                             first_response_s=first_response_s,
                             tokens=stream.session.tokens.copy(), turns=stream.turns))
        if job["arm"] == "Base" or trigger in ("budget", "token_limit"):
            reason = trigger
            break
        # The previous motor session is closed, including any unfinished done turn.
        check = await think(trigger)
        check_s = perf_counter() - t0
        cognitive_s += check_s
        if check["kind"] == "done":
            reason = "done"
            anchor = dict(chunk=chunks, trigger=trigger, round=len(rounds)-1, turn=len(check["turns"])-1)
            break
        if folds == 3:
            reason = "fold_limit"
            break
        restart = perf_counter()
        fold_s += check_s
        folds += 1
        prompt = folded_prompt(task, check["value"])
        print("FOLD", job["id"], chunks, folds, f"fallback={check['fallback']}", flush=True)

    score = station.score()
    score["scene_success"] = score["success"]
    if reason == "token_limit":
        score["success"] = False
    calls = [t for r in rounds for t in r["turns"] if t["executed"]]
    result = dict(**job, **score, prompt=task, plan=plan, reason=reason, chunks=chunks, legs=legs,
                  rounds=rounds, folds=folds, done_anchor=anchor,
                  clean=bool(rounds) and all(r["clean"] for r in rounds),
                  reset_s=started-reset, elapsed_s=perf_counter()-started, cognitive_s=cognitive_s, fold_s=fold_s,
                  tool_s=sum(t["tool_s"] for t in calls),
                  zoom=sum(t["kind"] == "zoom" for t in calls),
                  python=sum(t["kind"] == "python" for t in calls))
    for key in ("in", "out"):
        result["chat_" + key] = sum(r["tokens"][key] for r in rounds)
        result["tokens_" + key] = sum(r["tokens"][key] for r in rounds + legs)
    return result


def folded_prompt(task, note):
    from research.ora_followup.cognitive_control.session import literal
    return f"{task}\n[Folded Progress State]\n{literal(note)}" if note else task


def prepare(work):
    for key in ("HOME", "XDG_CACHE_HOME", "TMPDIR", "ABC_SIM_CACHE_DIR", "YAMCTL_BUILD",
                "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH"):
        path = work / key.lower()
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    bg = Path("agent_ui_backgrounds/v2")
    dest = Path(os.environ["ABC_SIM_CACHE_DIR"]) / bg
    if not dest.exists():
        shutil.copytree(RT / "sim-v1/cache" / bg, dest)
    os.environ.update(ORA_RUNTIME=str(RT), ORA_REPO=str(REPO), HF_HUB_DISABLE_PROGRESS_BARS="1",
                      TORCHINDUCTOR_COMPILE_THREADS="1", TOKENIZERS_PARALLELISM="false",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")


async def smoke(work, station, model):
    """Probe the three execution paths with explicit requests on one real camera snapshot."""
    from research.ora_followup.cognitive_control.protocol import parse
    from research.ora_followup.cognitive_control.session import ask, call_tool, motor_step, observe

    task, images, state = station.reset(0, GUARDS[1])
    obs = observe(images, state)
    cases = {
        "zoom": '<tool:zoom>{"camera":"base_0_rgb","bbox_2d":[300,300,500,600],"label":"crop"}</tool:zoom>',
        "python": "<tool:python>print(sum(range(11)))</tool:python>",
        "fold": "<fold>Nothing moved yet. Inspect the table and start the task.</fold>",
    }
    attachment, feedback, records = None, "", []
    async with model.session("Repeat the requested XML verbatim.", 0, chat=True) as stream:
        for kind, example in cases.items():
            request = feedback + "Respond with only this exact XML command:\n" + example
            turn = await ask(stream, request, None if records else obs, attachment, {})
            records.append(turn)
            command = turn
            if not turn["valid"] or turn["kind"] != kind or (kind == "zoom" and '"label"' not in turn["response"]):
                # Distinguish a replayed parser test from an actual model response.
                command = parse("Inspection complete. " + example)
                turn["replay"] = command
            print("SMOKE", kind, "prompted" if command is turn else "replay",
                  f"valid={command['valid']}", f"tag_stop={turn['tag_stop']}", turn["resident"])
            if kind != "fold":
                attachment = call_tool(command, obs, work / "crop.png")
                feedback = command["result"] + "\n"
                print("EXEC", kind, command.get("pixel_bounds"), command["result"])
                if command["error"]:
                    raise RuntimeError(command["result"])
    async with model.session(folded_prompt(task, command["value"]), 0) as stream:
        action = await motor_step(stream, obs)
        station.step(action, last=True)
        print("EXEC fold", stream.turns, action.shape, stream.session.tokens["in"])
    write(work / "smoke.json", dict(turns=records, outcome=station.score()))


async def worker(sha, slot, test=False):
    work = ROOT / ("smoke" if test else "workers") / slot
    prepare(work)
    from research.ora_followup.cognitive_control.session import FrozenOra, ask, observe
    from research.ora_followup.cognitive_control.station import Station

    station = Station("v1", work)
    try:
        model = FrozenOra()
        print("READY", slot, sha, time())
        if test:
            await smoke(work, station, model)
        else:
            # Exclude one-off kernel compilation from the first randomized arm.
            _, images, state = station.reset(0, GUARDS[1])
            async with model.session("", 0, chat=True) as stream:
                await ask(stream, "Name a color in one word.", observe(images, state), None, {})
            station.score()
            print("WARM", slot, time())
            for job, folder in claim_jobs(ROOT):
                print("START", job["id"], time())
                row = await episode(job, folder, station, model)
                row.update(sha=sha, slot=slot, finished=time())
                write(folder / "result.json", row)
                print("END", job["id"], row["reason"], row["success"], row["chunks"], row["elapsed_s"])
        model.policy.encoder.close()
    finally:
        station.close()


def launch(mode, sha):
    actual = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    if sha != actual:
        raise ValueError(f"Expected {sha}, found {actual}")
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    (ROOT / "episodes").mkdir(exist_ok=True)
    jobs = []
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    args = [sys.executable, "-IBu", str(HERE / "runner.py")]
    if mode == "card":
        lock = RT / f"followup-01/job-{gpu}.lock"
        fd = next(int(p.name) for p in Path("/proc/self/fd").iterdir() if p.resolve() == lock)
        for i in range(3):
            slot = f"{gpu}-{i}"
            with (logs / f"{slot}.log").open("a") as f:
                jobs.append(subprocess.Popen(args + ["worker", sha, slot], pass_fds=(fd,),
                                             stdout=f, stderr=subprocess.STDOUT))
    else:
        for g in ("3" if mode == "smoke" else GPUS):
            sub = "test" if mode == "smoke" else "card"
            cmd = ["python3", "followup-01/run_card.py", g, *args, sub, sha, g]
            with (logs / f"{sub}-{g}.log").open("a") as f:
                jobs.append(subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in jobs]
    print(mode, sha, codes, time())
    if mode == "run":
        subprocess.run([sys.executable, "-IBu", HERE / "summarize.py", ROOT], check=True)
    if any(codes):
        raise SystemExit(1)


if __name__ == "__main__":
    mode, sha, *extra = sys.argv[1:]
    if mode in ("test", "worker"):
        asyncio.run(worker(sha, extra[0], test=mode == "test"))
    elif mode in ("smoke", "run", "card"):
        launch(mode, sha)
    else:
        raise SystemExit("Usage: runner.py {run,smoke} SHA")
