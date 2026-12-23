"""One long-lived frozen policy, fresh station and policy state on each journal entry."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from .protocol import chains
from ..environments.task_wrapper import BottleEpisode
from ..policy import policy_input
from ..memory.episode import MemoryEpisode
from ..runner import policy_process
from ..stream_state import StreamState


@contextmanager
def claim(journals):
    # Prefer the shortest completed prefix to keep all six arms advancing.
    order = sorted(journals, key=lambda key: len(list(key[0].path.glob("*/commit.json"))))
    for journal, arm, rows in order:
        index = journal.next_index
        if index == len(rows):
            continue
        try:
            directory = journal.begin(index)
        except BlockingIOError:
            continue
        except ValueError:
            if journal.next_index > index:
                continue
            raise
        try:
            yield journal, arm, rows[index], directory
        finally:
            journal.close()
        return
    yield None


def rollout(row, directory, policy, arm, external):
    pid, call = policy
    start = perf_counter()
    with BottleEpisode(row, directory) as env:
        memory = None
        if "stage" in row:
            memory = MemoryEpisode(arm, external, directory, env.capture, env.prompt)
        prompt = memory.prompt if memory else env.prompt
        explore = bool(row["sample"])
        t0 = perf_counter()
        initial = call("start", prompt=prompt, seed=row["policy_seed"], explore=explore,
                       history=memory.history if memory else None, motor=bool(memory and memory.guide))
        initial["start_ms"] = 1000*(perf_counter()-t0)
        session = dict(pid=pid, start=initial, prompt=prompt)
        reason = "chunk_budget"
        for i in range(row["budget"]):
            observation = policy_input(env.capture)
            t0 = perf_counter()
            goal = memory.goal(env) if memory else None
            projection_ms = (perf_counter()-t0)*1000
            command = call("step", **observation, goal=goal)
            command["projection_ms"] = projection_ms
            if command["kind"] == "done":
                reason = "task_done"
                session["terminal"] = command
                break
            if memory:
                memory.observe(i, observation, command)
            env.submit(command, last=i + 1 == row["budget"])
            if (i + 1) % 64 == 0:
                print("progress", row["stream"], row["index"], i + 1, round(perf_counter() - start, 1))
        summary = env.finish()
        session["close"] = call("close")
    (directory / "session.json").write_text(json.dumps(session, allow_nan=False))
    state = memory.finish(f"{arm}/{row['stream']}/{row['index']}", summary["success"]) if memory else {}
    return dict(**row, **summary, termination=reason, arm=arm, elapsed_s=perf_counter() - start), state


def work(root, lane):
    sha = subprocess.check_output(["git", "-C", os.environ["ORA_REPO"], "rev-parse", "HEAD"], text=True).strip()
    print("start", root, lane, sha)
    journals = [(StreamState(root, arm, name, rows), arm, rows) for arm, name, rows in chains(root)]
    journals = journals[lane:] + journals[:lane]
    with policy_process() as policy:
        while True:
            with claim(journals) as job:
                if job is None:
                    break
                journal, arm, row, directory = job
                print("begin", arm, row["stream"], row["index"], row["seed"], row["condition"])
                summary, state = rollout(row, directory, policy, arm, journal.external)
                summary.update(git_sha=sha, lane=lane)
                journal.commit(row["index"], directory, summary, state)
                print("committed", json.dumps(summary))
    print("queue drained", root, lane)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("lane", type=int)
    args = p.parse_args()
    work(args.root, args.lane)
