"""Live frozen ABC episodes. Only the native station evaluates progress and time."""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import contextmanager
from functools import partial
import json
from multiprocessing.connection import Connection, Pipe, wait
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, strftime
from types import SimpleNamespace

import numpy as np

from ..policy import policy_input
from .experience_bank import Bank, TIERS, accepts

R = Path(os.environ.get("ORA_RUNTIME", "/data1/workspace/gaoyuxuan2/ora-runtime"))
ROOT = R / "lifelong-icl-v1"
SIM = R / "sim-v1"
MODEL = R / "models/bf16-88b95839"
NATIVE = R / "followup-05-rl-native/venv-native/bin/python"
STATION = SIM / "station/bin/python"
REPO = Path(__file__).resolve().parents[3]
MODULE = "research.lifelong_memory.icl.lifelong_runner"
GPUS = (1, 3, 4, 5, 6)
CHECK = ("hang_mug_on_mug_rack", "load_plates_into_dish_rack", "put_plastic_bottles_in_bin")
SPLITS = {"support": (["B0"], range(1000, 1020)), "sanity": (["user", "think"], range(9000, 9003)),
          "opening": (["B0"], range(9000, 9003)), "recheck": (["user", "think"], range(9000, 9003)),
          "query": (["B0", "B1", "B2", "B3"], range(2000, 2020)),
          "online": (["B0", "B3"], range(3000, 3020))}
PROGRESS = ("num_targets_placed", "num_pieces_placed", "num_mugs_hanging", "completed_target_count")


def log(*args):
    print(strftime("%F %T"), *args, flush=True)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def bank_path(split, task_id):
    folder = {"online": "online", "sanity": "support"}.get(split, "support-v2")
    return ROOT / "banks" / folder / f"{task_id}.jsonl"


def destination(row):
    return ROOT / row["split"] / row["task_id"] / f"{row['arm']}-{row['seed']}.json"


def motion(states):
    """Canonical gripper 0=open, 1=closed. Count observable transitions, not contacts."""
    x = np.asarray(states).reshape(-1, 2, 10)
    distance = np.linalg.norm(np.diff(x[:, :, :3], axis=0), axis=2).sum(0)
    closed = x[:, :, 9] >= .5
    closes = ((~closed[:-1]) & closed[1:]).sum(0)
    return dict(arm_path_m=distance.round(4).tolist(), closes=closes.tolist())


def completion(trace, limit=False):
    successful = [i for i, v in enumerate(trace, 1) if v["success"]]
    first = successful[0] if successful else None
    final = bool(trace and trace[-1]["success"] and not limit)
    last_miss = max((i for i, v in enumerate(trace, 1) if not v["success"]), default=0)
    return dict(first_success_chunk=first, sustained_success_chunk=last_miss + 1 if final else None,
                ever_success=bool(successful), final_success=final,
                physical_first_s=trace[first-1]["physical_s"] if first else None,
                time_to_first_success_s=trace[first-1]["wall_s"] if first else None)


async def interact(ora, wire, spec, prompt, frame):
    from .experience_retriever import Hit, make_key, retrieve
    from .experience_writer import write_card

    task, split, arm = spec["task_id"], spec["split"], spec["arm"]
    slot = spec["injection"]
    tok = ora.backend.policy.tokenizer
    initial = frame["images"]
    hit, key, retrieval_ms, size = Hit(), None, 0., 0
    if arm != "B0":
        start = perf_counter()
        bank = Bank(task, bank_path(split, task))
        if split == "online":
            # A restart between bank.save() and the episode log must not retrieve itself.
            bank.cards = [c for c in bank.cards if int(c["source_episode"].rsplit("-", 1)[1]) < spec["seed"]]
        size = len(bank.cards)
        key = make_key(ora, prompt, initial)
        method = "B3" if split in ("sanity", "recheck") else arm
        hit = retrieve(bank, key, tok, method, seed=spec["seed"], slot=slot)
        retrieval_ms = 1000 * (perf_counter() - start)

    opened = await ora.open_motor(prompt, hit.prefix, slot)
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
            reply = wire.recv()
            if "outcome" in reply:
                break
            frame, update = reply["frame"], reply["update"]
    finally:
        ended = await ora.close_episode()

    thoughts, lengths = [], []
    for turn in hf.trace:
        if turn["prefill"] or turn["kind"] == "action":
            continue
        ids = [i for i in turn["ids"][1:] if i not in (hf.protocol.stop_token_id, hf.protocol.done_token_id)]
        if ids:
            thoughts.append(tok.decode(ids, skip_special_tokens=True).strip())
            lengths.append(len(ids))
    opening_ids = hf.trace[0]["ids"][1:] if hf.trace and hf.trace[0]["kind"] == "text" else []
    opening_ids = [i for i in opening_ids if i != hf.protocol.stop_token_id]
    opening = tok.decode(opening_ids, skip_special_tokens=False).strip()
    first_action = next((x["ids"] for x in hf.trace if x["kind"] == "action"), [])
    before, tag, _ = opening.partition("</think>")
    clean = bool(before.strip() and tag and hf.trace[0]["kind"] == "text" and len(first_action) == 5)
    stats = motion(states + [reply["last"]["state"]])
    result = dict(prompt=prompt, prefix=hit.prefix, prefix_tokens=hit.tokens, retrieval_ms=retrieval_ms,
                  bank_size=size, hit_ids=hit.ids, hit_scores=hit.scores, hit_outcomes=hit.outcomes,
                  target_ids=hit.target_ids, target_tokens=hit.target_tokens, prefill_ms=hf.prefill_ms,
                  prompt_updates=changes, opening_think=opening, first_action=first_action,
                  continued_ids=len(opening_ids), opening_clean=clean,
                  before_close_chars=len(before.strip()), immediate_close=bool(tag and not before.strip()),
                  opening_kind=hf.trace[0]["kind"] if hf.trace else None,
                  reasoning_turns=len(thoughts), reasoning_tokens=sum(lengths),
                  key_think=thoughts[len(thoughts)//2] if thoughts else "",
                  final_think=thoughts[-1] if thoughts else "", done=ora.done,
                  reset=opened["fresh"] and ended["released"], kv_layers=opened["kv_layers"],
                  gdn_layers=opened["gdn_layers"], peak_gib=ended["peak_allocated_gib"],
                  motion=stats, regrasp_count=sum(stats["closes"]), card=None, writer_ok=None,
                  writer=None, card_ms=0.)
    outcome = reply["outcome"]
    if outcome is not None and accepts(task, outcome["success"]):
        t0 = perf_counter()
        card, writer = await write_card(ora, prompt, thoughts, {**outcome, **stats}, initial, reply["last"]["images"])
        if card is not None:
            if key is None:
                key = make_key(ora, prompt, initial)
                ora.backend.policy.encoder._observation_layouts.clear()
                ora.backend.policy.encoder._positions.clear()
            source = f"{split}/{task}/{arm}-{spec['seed']}"
            result["card"] = dict(experience_id=source+"/1", task_id=task, source_episode=source, key=key, **card)
        result.update(writer=writer, writer_ok=writer["ok"], card_ms=(perf_counter()-t0)*1000,
                      reset=result["reset"] and writer["reset"])
    wire.send(result)
    # Release idle allocator blocks between long episodes on shared cards.
    ora.native.torch.cuda.empty_cache()


def rewrite(wire, spec):
    """Use the same stored observations and result without repeating a rollout."""
    path = destination(dict(spec, split="support"))
    row = read(path)
    folder = (ROOT / "frames" / path.relative_to(ROOT)).with_suffix("")
    images = lambda name: [(folder / f"{name}-{i}.jpg").read_bytes() for i in range(3)]
    evidence = dict(success=row["final_success"], first_success_chunk=row["first_success_chunk"],
                    total_chunks=row["total_chunks"], **row["motion"])
    thoughts = [row[field] for field in ("opening_think", "key_think", "final_think") if row[field]]
    key = row["card"]["key"] if row["card"] else None
    wire.send(dict(rewrite=dict(instruction=row["prompt"], thoughts=thoughts, evidence=evidence,
                                initial=images("initial"), final=images("final")), key=key))
    card, writer, key = wire.recv()
    if card is not None:
        source = str(path.relative_to(ROOT).with_suffix(""))
        card = dict(experience_id=source+"/1", task_id=row["task_id"],
                    source_episode=source, key=key, **card)
    row.update(split=spec["split"], rewrite_sha=spec["sha"], card=card, writer=writer,
               card_ms=writer["elapsed_s"] * 1000, writer_ok=writer["ok"], reset=row["reset"] and writer["reset"])
    return row


async def policy(fd):
    from .cot_injector import FrozenOra
    from .experience_retriever import make_key
    from .experience_writer import write_card

    ora = FrozenOra(MODEL)
    with Connection(fd) as wire:
        wire.send("ready")
        while job := wire.recv():
            if "rewrite" in job:
                data, key = job["rewrite"], job["key"]
                card, writer = await write_card(ora, **data)
                if card and key is None:
                    key = make_key(ora, data["instruction"], data["initial"])
                    ora.backend.policy.encoder._observation_layouts.clear()
                    ora.backend.policy.encoder._positions.clear()
                wire.send((card, writer, key))
            else:
                await interact(ora, wire, **job)
    ora.shutdown()


@contextmanager
def policy_worker():
    parent, child = Pipe()
    env = dict(os.environ, PYTHONPATH=str(REPO))
    proc = subprocess.Popen([NATIVE, "-Bu", "-m", MODULE, "policy", str(child.fileno())],
                            env=env, pass_fds=(child.fileno(),))
    child.close()
    try:
        parent.recv()
        yield parent
        parent.send(None)
    finally:
        parent.close()
        proc.wait()
    if proc.returncode:
        raise RuntimeError(f"Policy process exited with {proc.returncode}")


class Station:
    def __init__(self):
        import abc_sim
        from ora.playground.presets import JPEG_QUALITY
        from ora.playground.stations.abc_da import DaAbcStation
        from ora.playground.suite import Suite
        from ora.robot.protocol import encode_jpeg_rgb

        if Path(abc_sim.__file__).resolve().parents[1] != SIM / "abc-rigor":
            raise RuntimeError(f"Unexpected ABC import: {abc_sim.__file__}")
        self.suite = Suite(SimpleNamespace(suite="abc_crank"))
        self.jpeg = lambda rgb: encode_jpeg_rgb(rgb, JPEG_QUALITY)
        self.station = DaAbcStation(CHECK[-1], 0, "abc_crank", view=False, preset="abc-sim", sim_clock="lockstep")
        self.station.background("studio", "white")

    def trial(self, wire, spec):
        """Read the official *completed job* result, never a stale chunk-start score."""
        task, split, arm = spec["task_id"], spec["split"], spec["arm"]
        a, suite = self.station, self.suite
        info = a.reset(spec["seed"], task)
        cap = a.capture(jpeg=self.jpeg)
        initial = policy_input(cap)
        live = cap.get("prompt") or info["prompt"]
        prompt = suite.resolve_prompt(task, info["prompt"], suite.cfg.get("prompt_overrides", {}).get(task))
        budget = suite.budget(task)
        trace = []
        start, clock0 = perf_counter(), a.clock

        def completed(index, future):
            # Callback runs when DaAbcStation._stream commits the chunk-end metrics.
            metric = future.result()
            trace.append(dict(chunk=index, success=bool(metric.get("success")),
                              wall_s=perf_counter() - start, physical_s=a.clock - clock0,
                              progress={k: int(metric[k]) for k in PROGRESS if k in metric}))

        wire.send(dict(spec=spec, prompt=prompt, frame=initial))
        job = None
        reason = "chunk_budget"
        for chunk in range(1, budget + 1):
            actions, limit = wire.recv()
            if split == "opening":
                reason = "opening_only"
                break
            if actions is None:
                reason = "token_limit" if limit else "task_done"
                a.drain()
                break
            job = a.submit(actions, speed=1., lookahead=chunk < budget)
            job.done.add_done_callback(partial(completed, chunk))
            if chunk < budget:
                cap = a.capture_started(job, self.jpeg).result()
                new = cap.get("prompt") or live
                wire.send(dict(frame=policy_input(cap), update=new if new != live else None))
                live = new
            if chunk % 250 == 0:
                log(split, arm, task, spec["seed"], chunk, round(perf_counter()-start, 1))
        if job:
            job.done.result()
            with a.lock:
                # The callback and the evaluator run within the same native lock.
                if len(trace) != chunk - int(actions is None):
                    raise RuntimeError("Missing chunk completion")
        wall = perf_counter() - start
        final = policy_input(a.capture(jpeg=self.jpeg)) if job else initial
        times = completion(trace, limit)
        if not trace and reason == "task_done":
            times["final_success"] = bool(cap["metrics"].get("success"))
        outcome = None
        if split == "support" or (split == "online" and arm == "B3"):
            outcome = dict(success=times["final_success"], first_success_chunk=times["first_success_chunk"],
                           total_chunks=len(trace))
        wire.send(dict(outcome=outcome, last=final))
        result = wire.recv()
        result.update(**spec, **times, abc=suite.cfg["abc_rigor"], budget=budget, policy_seed=0,
                      termination=reason, total_chunks=len(trace), wall_s=wall,
                      progress=trace[-1]["progress"] if trace else {})
        name = destination(result).relative_to(ROOT)
        write(ROOT / "chunk_log" / name, trace)
        if outcome is not None or split in ("sanity", "recheck", "opening"):
            folder = (ROOT / "frames" / name).with_suffix("")
            folder.mkdir(parents=True, exist_ok=True)
            for label, obs in (("initial", initial), ("final", final)):
                for idx, frame in enumerate(obs["images"]):
                    (folder / f"{label}-{idx}.jpg").write_bytes(frame)
        return result


def lane(fd):
    with Connection(fd) as ctl, policy_worker() as wire:
        world = Station()
        try:
            ctl.send("ready")
            while spec := ctl.recv():
                log("start", spec)
                ctl.send(rewrite(wire, spec) if spec["split"] in ("rewrite", "rewrite-missing")
                         else world.trial(wire, spec))
        finally:
            world.station.close()


def card(fds):
    children = []
    for fd in fds:
        children.append(subprocess.Popen([STATION, "-Bu", "-m", MODULE, "lane", str(fd)], pass_fds=(fd,)))
        os.close(fd)
    codes = [p.wait() for p in children]
    if any(codes):
        raise RuntimeError(f"Station failures {codes}")


@contextmanager
def pool():
    """One run_card lease for each triple of station/policy pairs."""
    env = dict(os.environ, PYTHONPATH=f"{SIM}/layout:{SIM}/abc-rigor:{REPO}", ORA_RUNTIME=str(R),
               ORA_REPO=str(REPO), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", ABC_PREFETCH="0", ABC_MJB_CACHE="0",
               ABC_SIM_CACHE_DIR=str(SIM / "cache"), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    wires, jobs = [], []
    try:
        for gpu in GPUS:
            parents, children = zip(*(Pipe() for _ in range(3)))
            wires.extend(parents)
            fds = tuple(c.fileno() for c in children)
            with (ROOT / "logs" / f"gpu{gpu}.log").open("ab") as out:
                jobs.append(subprocess.Popen(["python3", "followup-01/run_card.py", str(gpu), STATION,
                                              "-Bu", "-m", MODULE, "card", *map(str, fds)],
                                             cwd=R, env=env, pass_fds=fds, stdout=out, stderr=subprocess.STDOUT))
            for child in children:
                child.close()
        for w in wires:
            w.recv()
        yield wires
    finally:
        for w in wires:
            try:
                w.send(None)
            except (BrokenPipeError, OSError):
                pass
        for w in wires:
            w.close()
        codes = [p.wait() for p in jobs]
        log("card exits", codes)
    if any(codes):
        raise RuntimeError(f"See {ROOT}/logs/gpu*.log")


def manifest(sha):
    from ora.playground.suite import Suite

    suite = Suite(SimpleNamespace(suite="abc_crank"))
    tasks = sorted(TIERS, key=lambda task: -suite.budget(task))
    rows = []
    for split, (arms, seeds) in SPLITS.items():
        for task in CHECK if split in ("sanity", "opening", "recheck") else tasks:
            for seed in seeds:
                # Rotate launch order so the same arm does not always take the first lane.
                i = seed % len(arms)
                for arm in arms[i:] + arms[:i]:
                    rows.append(dict(split=split, task_id=task, arm=arm, seed=seed, tier=TIERS[task],
                                     injection="none" if arm == "B0" else arm if split in ("sanity", "recheck") else "think"))
    write(ROOT / "SEED_SPLIT_MANIFEST.json", rows)
    write(ROOT / f"config-{sha}.json", dict(sha=sha, checkpoint=str(MODEL), abc=str(SIM / "abc-rigor"),
          revision=suite.cfg["abc_rigor"], budgets={t: suite.budget(t) for t in tasks}, policy_seed=0,
          prefix_cap=260, top_k=3, gpus=GPUS, lanes=15, ni_margin_pp=-5, enable_thinking_writer=False))
    return {split: [r for r in rows if r["split"] == split] for split in SPLITS}


def commit(row):
    if row["card"] is not None:
        bank = Bank(row["task_id"], bank_path(row["split"], row["task_id"]))
        bank.add(row["card"])
        bank.save()
    write(destination(row), row)


def block(wires, rows, name, sha, slot="think"):
    """For online memory only the next item of each task/arm stream can run."""
    streams = {}
    queue = deque()
    for spec in rows:
        if destination(spec).exists():
            continue
        row = dict(spec, sha=sha)
        if row["split"] not in ("sanity", "recheck") and row["arm"] != "B0":
            row["injection"] = slot
        if row["split"] == "online":
            key = row["task_id"], row["arm"]
            streams.setdefault(key, deque()).append(row)
        else:
            queue.append(row)
    n = len(rows) - len(queue) - sum(map(len, streams.values()))
    for stream in streams.values():
        queue.append(stream.popleft())
    log(name, "resume", n, "/", len(rows))
    free = list(wires)
    busy = set()
    while queue or busy:
        while free and queue:
            wire = free.pop()
            wire.send(queue.popleft())
            busy.add(wire)
        for wire in wait(busy):
            row = wire.recv()
            commit(row)
            busy.remove(wire)
            free.append(wire)
            n += 1
            log(name, n, row["task_id"], row["arm"], row["seed"], int(row["final_success"]),
                "first", row["first_success_chunk"], "chunks", row["total_chunks"],
                "prefix", row["prefix_tokens"], "writer", row["writer_ok"], "sec", round(row["wall_s"]))
            stream = streams.get((row["task_id"], row["arm"]))
            if stream:
                queue.appendleft(stream.popleft())
    log(name, "complete", n)


def check_channel(first, sanity):
    support = [read(destination(r)) for r in first]
    paired = [read(destination(r)) for r in sanity]
    if any(not r["reset"] for r in support + paired):
        raise RuntimeError("Inspect episode boundary logs before launching the study")
    counts = {}
    for slot in ("think", "user"):
        group = [r for r in paired if r["arm"] == slot]
        counts[slot] = dict(clean=sum(r["opening_clean"] and bool(r["hit_ids"]) for r in group),
                            successes=sum(r["final_success"] for r in group))
    # Require a genuine continuation. Prefer the assistant channel on ties.
    clean = [s for s in ("think", "user") if counts[s]["clean"] == len(paired)//2]
    if not clean:
        raise RuntimeError(f"Inspect opening transcripts for {counts}")
    selected = "think" if "think" in clean else "user"
    if len(clean) == 2 and counts["user"]["successes"] - counts["think"]["successes"] >= 3:
        selected = "user"
    result = dict(selected=selected, counts=counts, writer_ok=sum(bool(r["card"]) for r in support))
    write(ROOT / "channel.json", result)
    log("channel", result)
    return selected


def finish_support(wires, rows, sha):
    """Normalize variable search goals before freezing. Only writer v1 needs migration."""
    changed = []
    for spec in rows:
        row = read(destination(spec))
        writer = row.get("writer")
        if row["card"] and writer and row["prompt"].lower().startswith("find the ") and "role_version" not in writer:
            changed.append(dict(spec, split="rewrite"))
    tasks = sorted({spec["task_id"] for spec in changed})
    for task in tasks:
        draft = ROOT / "banks" / "before-search-rewrite" / f"{task}.jsonl"
        if not draft.exists():
            draft.parent.mkdir(parents=True, exist_ok=True)
            draft.write_bytes(bank_path("support", task).read_bytes())
    block(wires, changed, "search-rewrite", sha)
    # Keep the other eight banks in their original order, including exact similarity ties.
    for task in tasks:
        bank = Bank(task, bank_path("support", task))
        bank.cards.clear()
        for spec in rows:
            if spec["task_id"] == task:
                updated = destination(dict(spec, split="rewrite"))
                row = read(updated if updated.exists() else destination(spec))
                if row["card"]:
                    bank.add(row["card"])
        bank.save()
    for task in TIERS:
        log("frozen", task, len(Bank(task, bank_path("support", task)).cards))


def rewrite_missing(wires, rows, sha):
    """Repair eligible completed support only, retaining immutable rollout records."""
    queue = deque()
    eligible = []
    for spec in rows:
        path = destination(spec)
        if not path.exists():
            continue
        original = read(path)
        if not accepts(spec["task_id"], original["final_success"]):
            continue
        source = str(path.relative_to(ROOT).with_suffix(""))
        eligible.append((spec["task_id"], source))
        bank = Bank(spec["task_id"], bank_path("support", spec["task_id"]))
        if any(c["source_episode"] == source for c in bank.cards):
            continue
        row = original
        for split in ("rewrite", "rewrite-missing"):
            updated = destination(dict(spec, split=split))
            if updated.exists():
                row = read(updated)
        if row.get("card") is not None and row.get("writer_ok") is not False:
            # Recover an interrupted bank update without calling the model again.
            bank.add(row["card"])
            bank.save()
        else:
            queue.append(dict(spec, split="rewrite-missing", sha=sha))
    attempted, repaired = len(queue), 0
    log("rewrite-missing", "pending", attempted)
    free, busy = list(wires), set()
    while queue or busy:
        while queue and free:
            wire = free.pop()
            wire.send(queue.popleft())
            busy.add(wire)
        for wire in wait(busy):
            row = wire.recv()
            commit(row)
            repaired += int(row["card"] is not None)
            log("rewrite-missing", row["task_id"], row["seed"], "writer", row["writer_ok"])
            busy.remove(wire)
            free.append(wire)
    banks = {task: Bank(task, bank_path("support", task)).cards for task in TIERS}
    missing = [source for task, source in eligible
               if not any(c["source_episode"] == source for c in banks[task])]
    summary = dict(sha=sha, eligible=len(eligible), attempted=attempted, repaired=repaired,
                   remaining=missing, bank_counts={task: len(cards) for task, cards in banks.items()})
    write(ROOT / "rewrite-missing-summary.json", summary)
    log("rewrite-missing", summary)
    if missing:
        raise RuntimeError("Eligible support cards still missing; inspect rewrite-missing before query")


def run(sha, full=False):
    if subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip() != sha:
        raise RuntimeError("Unexpected Git revision")
    log("start", sha, ROOT)
    rows = manifest(sha)
    first = [r for r in rows["support"] if r["task_id"] in CHECK and r["seed"] < 1005]
    for split in ("support", "online"):
        for task in TIERS:
            path = bank_path(split, task)
            if not path.exists():
                Bank(task, path).save()
    with pool() as wires:
        # The first 15 support rollouts and sanity remain immutable. Reuse the existing retrieval keys.
        block(wires, first, "initial-support", sha)
        revisions = [dict(r, split="rewrite") for r in first
                     if (card := read(destination(r))["card"]) and "stage" not in card]
        block(wires, revisions, "rewrite", sha)
        block(wires, rows["opening"], "opening", sha)
        block(wires, rows["recheck"], "recheck", sha)
        updated = {destination(dict(r, split="support")): r for r in revisions}
        slot = check_channel([updated.get(destination(r), r) for r in first], rows["recheck"])
        if not full:
            log("Review card content and paired openings before full dispatch")
            return
        for split in ("query", "online"):
            for row in rows[split]:
                if row["arm"] != "B0":
                    row["injection"] = slot
        write(ROOT / "SEED_SPLIT_MANIFEST.json", [r for part in rows.values() for r in part])
        block(wires, rows["support"], "support", sha)
        finish_support(wires, rows["support"], sha)
        rewrite_missing(wires, rows["support"], sha)
        block(wires, rows["query"], "query", sha, slot)
        from .report import report
        report(ROOT, ROOT / "primary")
        log("primary report ready")
        block(wires, rows["online"], "online", sha, slot)
    report(ROOT, ROOT / "complete", online=True)
    log("all done")


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "card":
        card(list(map(int, args)))
    elif mode == "lane":
        lane(int(args[0]))
    elif mode == "policy":
        asyncio.run(policy(int(args[0])))
    elif mode == "run":
        run(args[0], full="--full" in args[1:])
