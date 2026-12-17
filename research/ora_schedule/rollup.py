"""Observe a running ABC queue from the station env. Never acquire a job or start a policy.

By default print a single snapshot. --watch polls until complete or the workers have
left. Only a fully populated suite gets a native report, with exclusive publication.
"""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "research/ora_sim"), str(REPO)]
from suite_queue import ROOT, SUITES, final, publish
from ora.playground.suite import Suite, load_suite


def occupied(file):
    if not file.is_file():
        return False
    with file.open("r") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def measure(gpus):
    try:
        lines = subprocess.check_output([
            "nvidia-smi", "-i", ",".join(gpus),
            "--query-gpu=index,memory.used,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits"], text=True, timeout=12)
        return {r[0]: list(map(int, r[1:])) for r in (s.split(", ") for s in lines.splitlines())}
    except (ValueError, OSError, subprocess.SubprocessError):
        return {}


def native_report(target, name, cfg, counts):
    # Suite.report writes in place. Use a fresh staging area with read-only inputs
    # and create the result exclusively after the native counts agree.
    with tempfile.TemporaryDirectory(dir=target, prefix=".report-") as d:
        stage = Path(d)
        for task in cfg["tasks"]:
            (stage / task).symlink_to(target / task, target_is_directory=True)
        args = SimpleNamespace(out=stage, suite=name)
        runner = SimpleNamespace(a=args, tasks=cfg["tasks"], seeds=cfg["seeds"],
                                 setup=["abc-sim", "lockstep"])
        Suite.report(runner)
        result = json.loads((stage / "report.json").read_text())
        assert result["trials"] == len(cfg["tasks"]) * len(cfg["seeds"])
        assert all(result[k] == counts[k] for k in ("complete", "error", "success"))
        path = target / "report.json"
        if path.exists():
            assert json.loads(path.read_text()) == result
        else:
            publish(path, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", help="Comma-separated GPU indices for telemetry")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    assert __debug__ and sys.platform == "linux" and os.geteuid() != 0
    out = args.out.resolve(strict=True)
    assert ROOT == Path.cwd() and out.is_relative_to(ROOT / "results")
    plan = json.loads((out / "plan.json").read_text())
    cfg = {name: load_suite(name) for name in SUITES}
    pending = {(s, t, seed) for s, c in cfg.items() for t in c["tasks"] for seed in c["seeds"]}
    assert set(map(tuple, plan["jobs"])) == pending and len(pending) == len(plan["jobs"]) == 2080
    gpus = args.gpus.split(",") if args.gpus else []
    assert all(g.isdecimal() for g in gpus) and len(set(gpus)) == len(gpus)
    counts = {name: Counter() for name in SUITES}
    published = set()
    idle = 0
    while True:
        for job in sorted(pending):
            s, task, seed = job
            path = final(out, job)
            if not path.is_file():
                continue
            r = json.loads(path.read_text())
            assert r["task"] == task and r["seed"] == seed and r["status"] in ("complete", "error")
            assert r["backend"] == plan["backend"] and not r.get("smoke", False)
            assert not (r["status"] == "error" and r["success"])
            if r["status"] == "complete":
                assert r["preset"] == "abc-sim" and r["sim_clock"] == "lockstep"
                assert r["chunk_budget"] == cfg[s].get("task_num_chunks", {}).get(task, cfg[s]["num_chunks"])
            c = counts[s]
            c[r["status"]] += 1
            c["success"] += int(bool(r["success"]))
            c["lost_success"] += int(bool(r.get("lost_success")))
            c["missing_trace"] += int(not r.get("success_trace_complete", False))
            c["chunks"] += r.get("chunks", 0)
            c[r.get("termination_reason") or "infrastructure"] += 1
            pending.remove(job)
        slots = sorted(f.stem for f in out.glob("gpu-*.lock") if occupied(f))
        print(json.dumps(dict(time=time.strftime("%F %T"), finished=2080-len(pending),
                              workers=slots, suites=counts, gpu_used_free_mib_util_temp=measure(gpus) if gpus else {})),
              flush=True)
        if not args.watch:
            return
        for s in cfg:
            if s not in published and counts[s]["complete"] + counts[s]["error"] == SUITES[s] * 20:
                native_report(out / s, s, cfg[s], counts[s])
                published.add(s)
        if not pending:
            assert published == set(SUITES)
            return
        idle = 0 if slots else idle + 1
        if idle >= 5:
            raise SystemExit("Queue incomplete and no workers left")
        time.sleep(60)


if __name__ == "__main__":
    main()
