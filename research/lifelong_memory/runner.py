"""Fresh Ora only. The station and frozen policy use distinct Python environments."""
import argparse
import asyncio
from contextlib import contextmanager
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
from time import perf_counter

from .environments.episode_stream import make_manifest
from .policy import FreshOra, policy_input
from .stream_state import StreamState

PROFILES = {"P0": None, "P1": 0.15, "P2": 0.05}


async def serve_policy(fd):
    policy = FreshOra()
    with Connection(fd) as wire:
        wire.send(os.getpid())
        while True:
            op, args = wire.recv()
            if op == "stop":
                policy.shutdown()
                return
            if op == "start":
                result = await policy.start(**args)
            elif op == "close":
                result = await policy.close_episode()
            elif op == "step":
                result = await policy.step(**args)
            else:
                raise ValueError(op)
            wire.send(result)


@contextmanager
def policy_process():
    parent, child = socket.socketpair()
    python = Path(os.environ["ORA_RUNTIME"]) / "sim-v1/policy/bin/python"
    fd = child.fileno()
    proc = subprocess.Popen([python, "-Bu", "-m", "research.lifelong_memory.runner", "--policy-fd", str(fd)],
                            pass_fds=(fd,))
    child.close()
    with Connection(parent.detach()) as wire:
        def call(op, **args):
            wire.send((op, args))
            return wire.recv()
        try:
            yield wire.recv(), call
            wire.send(("stop", {}))
        finally:
            wire.close()
            proc.wait()
    if proc.returncode:
        raise RuntimeError(f"Policy process exited with {proc.returncode}")


def run_episode(spec, attempt, worker):
    from .environments.task_wrapper import BottleEpisode

    pid, call = worker
    t0 = perf_counter()
    with BottleEpisode(spec, attempt) as env:
        session = dict(pid=pid, prompt=env.prompt, start=call("start", prompt=env.prompt, seed=spec["policy_seed"]))
        reason = "chunk_budget"
        for i in range(spec["budget"]):
            response = call("step", **policy_input(env.capture))
            if response["kind"] == "done":
                reason = "task_done"
                session["terminal"] = response
                break
            env.submit(response, last=i + 1 == spec["budget"])
            if (i + 1) % 32 == 0:
                print(spec["stream"], spec["index"], i + 1, round(perf_counter() - t0, 1))
        summary = env.finish()
        session["close"] = call("close")
    (attempt / "session.json").write_text(json.dumps(session, indent=2, allow_nan=False))
    return dict(**spec, **summary, termination=reason, elapsed_s=perf_counter() - t0)


def run_stream(root, name, specs, worker, sha):
    journal = StreamState(root, "FreshOra", name, specs)
    print("resume", name, journal.next_index, "of", len(specs))
    for spec in specs[journal.next_index:]:
        index = spec["index"]
        try:
            attempt = journal.begin(index)
            summary = run_episode(spec, attempt, worker)
            summary["git_sha"] = sha
            journal.commit(index, attempt, summary, external={})
            print("committed", json.dumps(summary))
        finally:
            journal.close()


def probe_specs(name, cases):
    rows = []
    for seed, profile, budget in cases:
        row = make_manifest(name, [seed], {profile: PROFILES[profile]}, [budget])[0]
        rows.append(dict(row, index=len(rows)))
    return rows


def reset_probe(root, sha):
    b = (102, "P0", 1)
    cases = {"independent": [b], "after-a": [(100, "P1", 2), b], "after-prime": [(101, "P2", 3), b],
             "restarted": [b], "isolated": [b]}
    for group in (("independent",), ("after-a", "after-prime"), ("after-a", "restarted", "isolated")):
        with policy_process() as worker:
            for name in group:
                run_stream(root, name, probe_specs(name, cases[name]), worker, sha)


def profile_probe(root):
    from .environments.task_wrapper import BottleEpisode

    for i, profile in enumerate(("P0", "P1", "P2", "P0")):
        spec = probe_specs("profiles", [(102, profile, 1)])[0]
        with BottleEpisode(spec, root / f"{i}-{profile}") as env:
            env.profile.save(env.oracle)
            print("rebuilt", i, profile, env.prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--policy-fd", type=int)
    mode.add_argument("--seeds", type=int, nargs="+")
    mode.add_argument("--reset-probe", action="store_true")
    mode.add_argument("--profile-probe", action="store_true")
    args = parser.parse_args()
    if args.policy_fd is not None:
        asyncio.run(serve_policy(args.policy_fd))
        return
    sha = subprocess.check_output(["git", "-C", os.environ["ORA_REPO"], "rev-parse", "HEAD"], text=True).strip()
    print("source", sha)
    if args.reset_probe:
        reset_probe(args.root, sha)
    elif args.profile_probe:
        profile_probe(args.root)
    else:
        with policy_process() as worker:
            for seed in args.seeds:
                name = f"seed-{seed}"
                specs = make_manifest(name, [seed], {k: PROFILES[k] for k in ("P0", "P1")}, [128, 192])
                run_stream(args.root, name, specs, worker, sha)


if __name__ == "__main__":
    main()
