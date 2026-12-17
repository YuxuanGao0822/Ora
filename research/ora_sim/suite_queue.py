"""One shared headless ABC queue. Independent workers claim trials via advisory locks."""
import argparse
import asyncio
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ORA_RUNTIME", Path.cwd())).resolve(strict=True)
REPO = Path(os.environ.get("ORA_REPO", HERE.parents[1])).resolve(strict=True)
SUITES = {"abc_crank": 29, "v1": 62, "games_v4": 4, "puzzles_v1": 9}
sys.path.insert(0, str(HERE))
os.umask(0o077)


def publish(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(item, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def uid(job):
    suite, task, seed = job
    return f"{suite}/{task}/seed-{seed:03d}"


def final(out, job):
    return out / (uid(job) + ".json")


def initialize(out, adopt):
    sys.path.insert(0, str(REPO))
    from ora.playground.suite import load_suite
    suites = {s: load_suite(s) for s in SUITES}
    assert {s: len(c["tasks"]) for s, c in suites.items()} == SUITES
    assert all(c["seeds"] == list(range(20)) for c in suites.values())
    assert all(c["abc_rigor"] == "254140d84269579b9fda112be17b36b846449931" for c in suites.values())
    assert all(len(c["tasks"]) == len(set(c["tasks"])) for c in suites.values())
    # Cover each suite immediately. Start high-budget tasks early within each seed.
    names = {s: sorted(c["tasks"], key=lambda t: -c.get("task_num_chunks", {}).get(t, c["num_chunks"]))
             for s, c in suites.items()}
    ordered = [(s, names[s][i]) for i in range(max(SUITES.values())) for s in SUITES if i < len(names[s])]
    jobs = [(s, task, seed) for seed in range(20) for s, task in ordered]
    assert len(set(jobs)) == len(jobs) == 2080
    assert all("/" not in task and ".." not in task for s, task in ordered)
    if adopt:
        row = json.loads(adopt.read_text())
        prior = ("abc_crank", "put_plastic_bottles_in_bin", 0)
        assert row["status"] == "complete" and not row["smoke"] and row["preset"] == "abc-sim"
        assert (row["task"], row["seed"]) == prior[1:] and row["sim_clock"] == "lockstep"
        assert row["chunk_budget"] == 768 and row["backend"] == "Transformers BF16 SDPA"
        assert row["revisions"]["abc_rigor"] == suites["abc_crank"]["abc_rigor"]
        row.update(imported=True, source=str(adopt.resolve().relative_to(ROOT)),
                   source_sha256=hashlib.sha256(adopt.read_bytes()).hexdigest(),
                   final_success=bool(row["success"]), first_success_chunk=None)
    out.mkdir(exist_ok=False, parents=True)
    manifest = dict(jobs=jobs, budgets={s: [c["num_chunks"], c.get("task_num_chunks", {})] for s, c in suites.items()},
                    revision=subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip(),
                    hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")},
                    oracle="End-of-episode task success", preset="abc-sim", backend="Transformers BF16 SDPA")
    publish(out / "plan.json", manifest)
    if adopt:
        publish(final(out, prior), row)
    print("Planned", len(jobs), "trials, imported", int(bool(adopt)), flush=True)


def available_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


class Queue:
    def __init__(self, args, plan):
        self.out = args.out
        self.gpu = args.gpu
        self.plan = plan
        self.owned = None
        self.errors = 0
        self.limit = args.max_trials
        self.count = 0
        self.seen = set()
        self.attempted = set()

    def reserve(self):
        assert not self.owned
        if self.count >= self.limit or self.errors >= 3:
            return None
        if shutil.disk_usage(self.out).free < (20 << 30):
            raise RuntimeError("Less than 20 GiB available")
        deferred = False
        for task in self.plan["jobs"]:
            job = tuple(task)
            if job in self.seen:
                continue
            target = final(self.out, job)
            if target.exists():
                self.seen.add(job)
                continue
            if job in self.attempted:
                deferred = True
                continue
            name = uid(job)
            lock = available_lock(self.out / "locks" / name)
            if not lock:
                continue
            if target.exists():
                lock.close()
                continue
            attempts = self.out / "attempts" / name
            attempts.mkdir(parents=True, exist_ok=True)
            attempt = Path(tempfile.mkdtemp(dir=attempts, prefix=f"gpu{self.gpu}-"))
            self.owned = (job, lock, attempt, time.time())
            self.attempted.add(job)
            print(time.strftime("%F %T"), "CLAIM", name, attempt.name, flush=True)
            return (*job, attempt)
        # Retry a trailing infrastructure failure even if the other workers have left.
        if deferred:
            self.attempted.clear()
            return self.reserve()
        return None

    def complete(self, suite, task, seed, attempt, row):
        job, lock, own_attempt, start = self.owned
        assert job == (suite, task, seed) and own_attempt == Path(attempt)
        base, special = self.plan["budgets"][suite]
        row.update(worker_gpu=self.gpu, worker_pid=os.getpid(), attempt=str(own_attempt.relative_to(self.out)),
                   queue_started=start, queue_finished=time.time(), suite_name=suite, task=task, seed=seed,
                   backend=self.plan["backend"], chunk_budget=special.get(task, base))
        # Like Suite.worker, count a returned token limit as a terminal failure.
        # Only infrastructure exceptions get additional attempts.
        terminal = row["status"] == "complete" or row.get("termination_reason") == "token_limit"
        if terminal:
            if row["status"] == "error":
                assert not row["success"]
            assert row["preset"] == "abc-sim" and row["sim_clock"] == "lockstep"
            assert row["chunks"] <= row["chunk_budget"]
        publish(own_attempt / "result.json", row)
        self.count += 1
        if terminal:
            self.errors = 0
            self.seen.add(job)
            publish(final(self.out, job), row)
        elif row["status"] == "error":
            self.errors += 1
            failures = sum(json.loads(p.read_text())["status"] == "error" for p in own_attempt.parent.glob("*/result.json"))
            if failures >= 3:
                publish(final(self.out, job), row)
                self.seen.add(job)
        else:
            raise RuntimeError("Unknown outcome")
        print(time.strftime("%F %T"), "FINISH", uid(job), row["status"], row.get("success"),
              row.get("chunks"), row.get("termination_reason"), str(row.get("error", ""))[:260], flush=True)
        self.owned = None
        lock.close()


def status(out, plan):
    results = {s: Counter() for s in SUITES}
    pending_errors = []
    for job in plan["jobs"]:
        target = final(out, job)
        if target.exists():
            row = json.loads(target.read_text())
            c = results[job[0]]
            c[row["status"]] += 1
            c["success"] += int(row["status"] == "complete" and bool(row["success"]))
            c["lost_success"] += int(bool(row.get("lost_success")))
            c["budget_end"] += int(row.get("termination_reason") == "chunk_budget")
        elif (out / "attempts" / uid(job)).exists():
            p = out / "locks" / uid(job)
            if p.exists():
                with p.open("r") as f:
                    try:
                        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        results[job[0]]["running"] += 1
                        continue
            pending_errors.append(uid(job))
    for s, c in results.items():
        n = c["complete"] + c["error"]
        print(s, f"{n}/{SUITES[s]*20}", dict(c), "strict percent so far",
              round(100*c["success"]/n, 2) if n else None)
    print("Awaiting retry", len(pending_errors), pending_errors[:6])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["init", "worker", "status"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adopt", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--max-trials", type=int, default=2080)
    parser.add_argument("--station-port", type=int)
    parser.add_argument("--model-port", type=int)
    args = parser.parse_args()
    assert __debug__ and os.geteuid() != 0 and sys.platform == "linux"
    assert ROOT == Path.cwd() and ROOT != REPO
    args.out = args.out.resolve()
    assert args.out.is_relative_to(ROOT / "results")
    if args.mode == "init":
        initialize(args.out, args.adopt)
        return
    plan = json.loads((args.out / "plan.json").read_text())
    if args.mode == "status":
        status(args.out, plan)
        return
    for name, sha in plan["hashes"].items():
        assert (HERE / name).is_file() and hashlib.sha256((HERE / name).read_bytes()).hexdigest() == sha
    assert args.gpu is not None and args.gpu >= 0 and 0 < args.max_trials <= 2080
    gpu = str(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == gpu and os.environ.get("MUJOCO_EGL_DEVICE_ID") == gpu
    args.station_port = args.station_port or 9180 + args.gpu
    args.model_port = args.model_port or 19480 + args.gpu
    assert 1024 <= args.station_port < 65536 and 1024 <= args.model_port < 65536
    assert args.station_port != args.model_port
    owner = available_lock(args.out / f"gpu-{gpu}.lock")
    if not owner:
        raise SystemExit("Another worker owns this GPU")
    for i in range(5):
        info = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free,utilization.gpu",
                                        "--format=csv,noheader,nounits"], text=True)
        free, busy = map(int, info.split(","))
        if free < 43008 or busy > 40:
            raise SystemExit("Insufficient GPU headroom")
        if i < 4:
            time.sleep(1)
    from worker import run_worker

    queue = Queue(args, plan)
    asyncio.run(run_worker(args, queue.reserve, queue.complete))
    if queue.errors >= 3:
        raise SystemExit("Three consecutive infrastructure errors on this worker")


if __name__ == "__main__":
    main()
