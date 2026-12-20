"""One bounded consumer per run_card lock. Re-entering never overwrites a trial.

A worker holds the GPU lock inherited from run_card across small batches.
Use only from ORA_RUNTIME, station Python -IBu. No waiting for other cards.
The last finisher also publishes an audit. No model or validation tuning.
"""
import fcntl
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit
from audit import RT, ROOT, ROT, MIR, ROD, BAG, DISH, OFFSET, S1, S2, S3, read, save, sha

F = RT / "followup-01"
REPO = HERE.parents[2]
STATION = RT / "sim-v1/station/bin/python"
GPU = os.environ["CUDA_VISIBLE_DEVICES"]
COMMIT = os.environ["PROBE_SHA"]
META = ROOT / "control"
TAG = f"{time.time_ns()}-gpu{GPU}"
BASE = [("base", task, seed) for seed in range(5) for task in S1]
ADD = [("base", OFFSET, seed) for seed in range(5)]
PROBES = [(arm, task, seed) for seed in range(5) for task in S2 for arm in ("force","neutral","oracle")]
SPATIAL = [("spatial", task, seed) for seed in range(5) for task in S3]
PLAN = BASE + ADD + PROBES + SPATIAL
# Fast, predeclared examples of each policy path used as the first real trials.
FIRST = [("base", ROD, 0), ("base", MIR, 2), ("base", BAG, 1), ("base", ROT, 3), ("base", DISH, 0)]
CHECKS = [(arm, ROD, 0) for arm in ("force","neutral","oracle","spatial")]

def log(*args):
    print(time.strftime("%F %T"), *args, flush=True)

def suite(task):
    return "abc_crank" if task == DISH else "v1"

def key(job):
    return "-".join(map(str, job))

def trial(job):
    a,t,k = job
    return ROOT / a / suite(t) / t / f"seed-{k:03d}"

def mark(job):
    return META / (key(job)+".json")

def verify():
    assert __debug__ and os.geteuid() and Path.cwd() == RT and RT.resolve() == RT
    assert Path(sys.prefix).resolve() == STATION.parents[1] and ROOT.resolve() == ROOT
    assert GPU in {"1","3","4","5","6"} and os.environ["MUJOCO_EGL_DEVICE_ID"] == GPU
    assert GPU != "6" or (F/"review-full/diagnosis.json").is_file()
    assert not (F/"RELEASE_RESERVE").exists() and not (F/f"release-{GPU}").exists()
    assert "ANALYSIS_COMPLETE" in (F/"analysis-watch.log").read_text()
    assert os.environ["ORA_REPO"] == str(REPO)
    assert len(set(PLAN)) == len(PLAN) == 110
    lock = F / f"job-{GPU}.lock"
    fd, = [int(p.name) for p in Path("/proc/self/fd").iterdir() if p.is_symlink() and p.readlink() == lock]
    assert os.get_inheritable(fd)
    with lock.open() as s:
        try:
            fcntl.flock(s, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError("Exclusive GPU lock missing")
    os.umask(0o077)
    os.environ.update(ABC_PREFETCH="0", ABC_MJB_CACHE="0", ABC_SIM_CACHE_DIR=str(RT/"sim-v1/cache"),
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        YAMCTL_BUILD=str(RT/"sim-v1/yamctl-build"), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    assert sha(F/"run_card.py") == "a1a4426a5cd1b352aaf3db776bafd6ac46108305ee10a88e2f7dc02ea0db89d6"
    assert sha(REPO/"research/ora_baseline/model.json") == "bc433d597cd30cd7b5ffd1778d156c97b96becceccf12ae653c5c2b3296cb9a0"
    assert sha(REPO/"research/ora_sim/worker.py") == "6ddb87be9185ea1b90e28ca1df2ff2ef36bc2b06d303f7c391e9e6c2fbe0d042"
    check_head()
    sys.path.insert(0, str(REPO/"research/ora_baseline"))
    from verify import verify as model_verify
    model_verify()
    META.mkdir(exist_ok=True)
    return fd

def check_head():
    assert shutil.disk_usage(RT).free > (50<<30)
    assert subprocess.check_output(["git","-C",REPO,"rev-parse","HEAD"],text=True).strip() == COMMIT
    subprocess.run(["git","-C",REPO,"diff","--quiet","HEAD","--",HERE,"research/ora_sim","ora","serving"],check=True)

def projection():
    for f in sorted(ROOT.glob("projection*/passed.json"), reverse=True):
        row = read(f)
        if (row["ground_sha256"] == sha(HERE/"ground.py") and row["passed"]
            and row["n_scenes"] >= 3 and row["max_error_px"] < 5 and row["max_wire_error_px"] < 5
            and not row["missing"] and all(sha(f.parent/k) == v for k,v in row["sha256"].items())):
            return f
    return None

@contextmanager
def serial():
    with (META / "queue.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield

def claim(gate):
    # Advisory leases live only until the station subprocess finishes. Never
    # reclaim partial trials without inspecting and preserving their evidence.
    with serial():
        verified = {j for j in PLAN if mark(j).is_file()}
        if (META/"pause").exists():
            return [], []
        order = FIRST + [j for j in BASE + ADD if j not in FIRST] + CHECKS + [
            j for j in PROBES + SPATIAL if j not in CHECKS]
        locks, batch = [], []
        for j in order:
            a,t,k = j
            if j in verified or trial(j).exists():
                continue
            if a == "spatial" and not gate:
                continue
            if a != "base" and (("base",t,k) not in verified or
                    (j not in CHECKS and (a,ROD,0) not in verified)):
                continue
            if batch and a != batch[0][0]:
                continue
            f = (META/(key(j)+".lease")).open("a")
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            batch.append(j)
            locks.append(f)
            if j in FIRST + CHECKS or len(batch) == 2:
                break
        return batch, locks

def verify_episode(j):
    a,t,k = j
    rec = audit.episode(a, suite(t), t, k, trial(j))
    r = rec["result"]
    detail = None
    if a != "base":
        ctrl = audit.episode("base",suite(t),t,k,trial(("base",t,k)))
        detail = audit.pair(ctrl,rec)["summary"]
        if not detail["prefix_verified"]:
            log("PREFIX_DIFFERENCE", j, detail)
    with serial():
        save(mark(j),dict(gpu=GPU, commit=COMMIT, job=j,
            summary_sha256=r["summary_sha256"], trace_sha256=r["trace_sha256"],
            history=r.get("history"), success=r["success"], comparison=detail))
    log("VERIFIED", j, r["chunks"], r["success"], r["stop_source"], r.get("history",{}).get("changed"))

def publish():
    for name, subset in (("stage1",BASE),("complete",PLAN)):
        with serial():
            if not all(mark(j).exists() for j in subset) or (ROOT/f"{name}.json").exists():
                continue
            with (META/f"{name}.lock").open("a") as f:
                dest = ROOT / f"audit-{name}-{time.time_ns()}"
                summary = audit.run(dest)
                assert summary["stage1"] == 25
                if name == "complete":
                    assert not summary["invalid"] and summary["all_episodes_read"] and summary["pairs"] == 80
                save(ROOT/f"{name}.json",dict(path=str(dest),commit=COMMIT,sha256=sha(dest/"audit.sha256")))
                log("REPORT", name, dest)

def main():
    fd = verify()
    gate = projection()
    log("LANE", GPU, TAG, COMMIT, "grounding gate",gate)
    with serial():
        if not (ROOT/"plan.json").exists():
            save(ROOT/"plan.json", dict(jobs=PLAN,first=FIRST,canaries=CHECKS,commit=COMMIT,
                 revision=audit.REVISION, stride=16, projection=str(gate) if gate else None))
        else:
            assert read(ROOT/"plan.json")["jobs"] == [list(j) for j in PLAN]
    while True:
        check_head()
        jobs, locks = claim(gate)
        if not jobs:
            publish()
            log("NO_AVAILABLE_JOBS",len([j for j in PLAN if mark(j).exists()]))
            return
        with socket.socket() as a, socket.socket() as b:
            a.bind(("127.0.0.1",0))
            b.bind(("127.0.0.1",0))
            ports = [str(s.getsockname()[1]) for s in (a,b)]
        arm = jobs[0][0]
        tag = f"{time.time_ns()}-{GPU}-{arm}"
        spec = META / (tag+".jobs")
        save(spec, [[suite(t), t, k] for _, t, k in jobs])
        env = dict(os.environ, ORA_PROBE_ARM=arm, ORA_PROBE_ACTIVE=str(META/(tag+".active")))
        cmd = [STATION,"-IBu",HERE/"trace_text.py","--jobs",spec,"--out",ROOT/arm,
               "--model-port",ports[0],"--station-port",ports[1],"--stride","16"]
        log("START", jobs)
        try:
            p = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL,
                               pass_fds=(fd, *(f.fileno() for f in locks)))
            for j in jobs:
                if (trial(j)/"summary.json").exists():
                    verify_episode(j)
            p.check_returncode()
            assert all(mark(j).exists() for j in jobs)
        finally:
            for f in locks:
                f.close()
        publish()

if __name__ == "__main__":
    main()
