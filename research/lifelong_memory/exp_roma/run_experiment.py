"""Stage 1 → paired analysis → conditional ablations. Run via the station Python from ora-runtime."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
import json
from multiprocessing.connection import Pipe, wait
import os
from pathlib import Path
import subprocess
import time

from .bank import Bank
from .protocol import (ABC, GPUS, LEARN, MEMORY, NATIVE, PACKAGE, REPO, ROOT, RUNTIME, STATION,
                       checkpoint, episode_id, manifest, result_file, stage_dir, write_json)
from .report import report


def log(*args):
    print(time.strftime("%F %T"), *args, flush=True)


def read(path):
    return json.loads(path.read_text())


def launch(gpu, label, *cmd, fds=(), attempt=""):
    env = dict(os.environ, ORA_RUNTIME=str(RUNTIME), ORA_REPO=str(REPO),
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               EXP_ROMA_ATTEMPT=attempt, ABC_PREFETCH="0", ABC_MJB_CACHE="0",
               ABC_SIM_CACHE_DIR=str(RUNTIME / "sim-v1/cache"),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH=str(REPO))
    if fds:
        env["PYTHONPATH"] = f"{RUNTIME}/sim-v1/layout:{ABC}:{REPO}"
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    with (logs / f"{label}-gpu{gpu}.log").open("ab") as out:
        return subprocess.Popen(["python3", "followup-01/run_card.py", str(gpu), *cmd], cwd=RUNTIME,
                                stdout=out, stderr=subprocess.STDOUT, pass_fds=fds, env=env)


@contextmanager
def pool(label, check=False):
    wires, jobs = [], []
    try:
        for gpu in (GPUS[:1] if check else GPUS):
            parents, children = zip(*(Pipe() for _ in range(1 if check else 3)))
            wires.extend(parents)
            fds = tuple(c.fileno() for c in children)
            jobs.append(launch(gpu, label, STATION, "-Bu", "-m", PACKAGE + ".rollout",
                               "card", *map(str, fds), fds=fds))
            for child in children:
                child.close()
        yield wires
    finally:
        for w in wires:
            w.close()
        status = [p.wait() for p in jobs]
        log(label, "card exits", status)
    if any(status):
        raise RuntimeError(f"See logs/{label}-gpu*.log")


def train(root, arm, stage, check=False):
    directory = root / arm / f"T{stage}"
    done = directory / "trainer.done"
    if done.exists():
        return
    label = "check-train" if check else f"{arm}-T{stage}-train"
    attempt = str(time.time_ns())
    gpus = GPUS[:1] if check else GPUS[:4]
    log(label, "start", attempt)
    processes = [launch(gpu, label, NATIVE, "-Bu", "-m", PACKAGE + ".trainer",
                        "--root", root, "--arm", arm, "--stage", str(stage), "--rank", str(rank),
                        "--ranks", str(len(gpus)), *(["--check"] if check else []), attempt=attempt)
                 for rank, gpu in enumerate(gpus)]
    while any(p.poll() is None for p in processes):
        if not check and any(p.returncode for p in processes):
            failure = directory / f"updates-{attempt}/failed"
            failure.parent.mkdir(parents=True, exist_ok=True)
            failure.touch()
        time.sleep(1)
    status = [p.returncode for p in processes]
    if any(status):
        raise RuntimeError(f"Training exit codes {status}, see logs/{label}-gpu*.log")
    write_json(done, dict(sha=SHA, attempt=attempt, gpus=gpus))
    log(label, "complete")
    if not check:
        summary = read(directory / "train.json")
        log(label, "steps", summary["n_steps"], "mean KL",
            {c: summary["kl_" + c] for c in ("think", "done", "action")})
        if stage == 1:
            log(label, "epoch 3 minus 1 NLL",
                {c: summary["delta_nll_" + c] for c in ("think", "done", "action")},
                "peak action KL", summary["max_kl_action"], "below .08", summary["action_kl_healthy"])
        # Keep replayable positives through T6. Preserve every episode summary and checkpoint.
        for k in (range(1, 7) if stage == 6 else [stage]):
            for file in (root / arm / f"T{k}/train").glob("*/episode.pt"):
                if stage == 6 or not read(file.with_suffix(".json"))["success"]:
                    file.unlink()


def selfcheck():
    root = ROOT / "numerical"
    directory = root / "A4/T1"
    if (directory / "trainer.done").exists():
        return
    row = dict(next(manifest("A4")), seed=1999, policy_seed=103998, sha=SHA, checkpoint=None)
    empty = directory / "empty.json"
    Bank().save(empty)
    log("selfcheck", "two native action chunks, outside the experiment")
    with pool("check-rollout", check=True) as (wire,):
        wire.recv()
        wire.send(dict(row=row, snapshot=empty, check=True, save_to=directory / "train/selfcheck"))
        result = wire.recv()
        wire.send(None)
        if not result["reset"] or result["hits_pos"] + result["hits_neg"] or result["chunks"] != 2:
            raise ValueError("Opening/reset alignment failed")
        b = Bank()
        b.update(result.pop("entry"))
        b.save(directory / "check-bank.json")
        write_json(directory / "check-rollout.json", result)
    train(root, "A4", 1, check=True)


class History:
    """Immutable causal versions. Only the controller commits, in completion order."""

    def __init__(self, directory, initial, rows, positive_only):
        self.directory = directory
        self.prior = {}
        committed = []
        for row in rows:
            path = result_file(ROOT, row)
            if path.exists():
                item = read(path)
                committed.append(item)
                self.prior[row["seed"]] = item["before"]
        if committed:
            self.current = max(committed, key=lambda r: r["ordinal"])["after"]
        else:
            self.current = str(initial)
        self.bank = Bank.load(self.current, positive_only)

    def bind(self, row):
        # Both exploratory draws see the same prior, even when one finishes before the other starts.
        return self.prior.setdefault(row["seed"], self.current)

    def commit(self, result):
        bank = self.bank
        old = bank.revisions
        entry = result.pop("entry")
        if entry is None:  # A3 only advances its clock on failures
            bank.episodes += 1
        else:
            result["prototype"] = bank.update(entry, result["hit_ids"])
        result["conflicts"] = bank.revisions - old
        self.current = str(self.directory / f"bank-{bank.episodes:04}.json")
        bank.save(self.current)
        result.update(ordinal=bank.episodes, after=self.current,
                      n_pos=bank.positive, n_neg=bank.negative)


def final_bank(arm, stage):
    return ROOT / arm / f"T{stage}/bank.json"


def specs(arms, stage, split):
    rows = [row for arm in arms for row in manifest(arm) if row["stage"] == stage and row["split"] == split]
    return sorted(rows, key=lambda r: (r["task"], r["seed"], r["draw"], r["arm"]))


def schedule(arms, stage, split):
    """Create a FIFO per independent held stream, otherwise share one queue across all lanes."""
    rows = specs(arms, stage, split)
    histories = {}
    for arm in arms:
        if arm not in MEMORY:
            continue
        if split == "collect":
            previous = final_bank(arm, stage - 1)
            if stage == 1:
                Bank(arm == "A3").save(previous)
            subset = [r for r in rows if r["arm"] == arm]
            histories[arm] = History(ROOT / arm / f"T{stage}/versions", previous, subset, arm == "A3")
        elif split == "held":
            for task in ("U1", "U2", "U3", "U4"):
                for stream in (1, 2, 3):
                    key = arm, task, stream
                    part = [r for r in rows if (r["arm"], r["task"], r["stream"]) == key]
                    histories[key] = History(ROOT / arm / "streams" / f"{task}-{stream}",
                                             final_bank(arm, 6), part, arm == "A3")
    todo = deque()
    streams = {}
    for row in rows:
        if result_file(ROOT, row).exists():
            continue
        if split == "held":
            key = row["arm"], row["task"], row["stream"]
            streams.setdefault(key, deque()).append(row)
        else:
            todo.append((row, row["arm"]))
    for key, stream in streams.items():
        todo.append((stream.popleft(), key))
    return rows, histories, todo, streams


def run_block(arms, stage, split):
    rows, histories, todo, streams = schedule(arms, stage, split)
    label = f"{''.join(arms)}-T{stage}-{split}"
    active = {}
    n = sum(result_file(ROOT, r).exists() for r in rows)
    if todo:
        log(label, "resume", n, "/", len(rows))
        with pool(label) as wires:
            running = set(wires)
            while running:
                for wire in wait(running):
                    result = wire.recv()
                    if result != "ready":
                        key, before = active.pop(wire)
                        result.update(before=before, conflicts=0, n_pos=0, n_neg=0)
                        if key in histories:
                            histories[key].commit(result)
                        else:
                            result.pop("entry")
                            if before:
                                bank = Bank.load(before)
                                result.update(n_pos=bank.positive, n_neg=bank.negative)
                        write_json(result_file(ROOT, result), result)
                        n += 1
                        log(label, n, result["arm"], episode_id(result), int(result["success"]),
                            "chunks", result["chunks"], "prefix", result["prefix_tokens"],
                            "seconds", round(result["wall_s"], 1))
                        if streams.get(key):
                            todo.append((streams[key].popleft(), key))
                    if not todo:
                        wire.send(None)
                        running.remove(wire)
                        continue
                    row, key = todo.popleft()
                    before = None
                    if key in histories:
                        before = histories[key].bind(row)
                    elif row["arm"] in MEMORY:
                        before = str(final_bank(row["arm"], stage))
                    save_to = None
                    if split == "collect" and row["arm"] in LEARN:
                        save_to = stage_dir(ROOT, row) / "train" / episode_id(row)
                    active[wire] = (key, before)
                    spec = dict(row, sha=SHA, checkpoint=checkpoint(ROOT, row))
                    wire.send(dict(row=spec, snapshot=before, save_to=save_to))
    if split == "collect":
        for arm, history in histories.items():
            history.bank.save(final_bank(arm, stage))
    scores = {}
    for row in rows:
        r = read(result_file(ROOT, row))
        key = f"{r['arm']}-{r['task']}"
        scores[key] = scores.get(key, 0) + int(r["success"])
    log(label, "complete successes", scores)


def run(arms):
    for arm in arms:
        write_json(ROOT / arm / "manifest.json", list(manifest(arm)))
    learning_streams = [arm for arm in arms if arm != "A0"]
    for stage in range(1, 7):
        run_block(learning_streams, stage, "collect")
        for arm in learning_streams:
            if arm in LEARN:
                train(ROOT, arm, stage)
        run_block(arms if stage == 1 else learning_streams, stage, "eval")
    run_block(arms, 6, "held")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha", required=True)
    args = parser.parse_args()
    global SHA
    SHA = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    if SHA != args.sha:
        raise RuntimeError(f"Unexpected worktree HEAD {SHA}")
    log("start", SHA, ROOT)
    selfcheck()
    core = ["A0", "A2", "A4"]
    run(core)
    decision = report(ROOT, ROOT / "stage1", core)
    log("Stage 1", decision)
    if decision["advance"]:
        run(["A1", "A3"])
        report(ROOT, ROOT / "stage2", ["A0", "A1", "A2", "A3", "A4"])
        log("Stage 2 complete")


if __name__ == "__main__":
    main()
