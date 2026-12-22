"""Resident workers for native tray prefixes, paired branches and independent evaluation."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time
import traceback

RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P = RT/"followup-08-gdn-branch-rl"
HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2]
sys.path.insert(0, str(HERE))
TRAY = "ball_tray_balancing"
DISH = "load_plates_into_dish_rack"
MIRROR = "reasoning_pnp_a_mirror_image"
START = int((P/"start").read_text())
ORIGINAL_DEADLINE = START+19620
# The initial schedule stays immutable for audit. A later invocation can
# explicitly request enough time to finish both arms and the complete eval.
DEADLINE = ORIGINAL_DEADLINE
if os.environ.get("ORA08_FINISH_PAIRS") == "1":
    DEADLINE = int(os.environ["PROBE_DEADLINE"])


def guard():
    if shutil.disk_usage(P).free < 200 << 30:
        raise RuntimeError("Disk reserve")
    if time.time() >= DEADLINE:
        raise TimeoutError("Study wall limit")


def put(path, obj):
    guard()
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    with tmp.open("x") as f:
        json.dump(obj, f, allow_nan=False)
    os.link(tmp,path)
    tmp.unlink()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def prepare(out):
    for key, name in dict(HOME="home",XDG_CACHE_HOME="xdg",TMPDIR="tmp",ABC_SIM_CACHE_DIR="abc",
        YAMCTL_BUILD="yamctl",HF_HOME="hf",TORCH_HOME="torch",TRITON_CACHE_DIR="triton",
        TORCHINDUCTOR_CACHE_DIR="inductor",CUDA_CACHE_PATH="cuda",TORCH_EXTENSIONS_DIR="ext",
        __GL_SHADER_DISK_CACHE_PATH="gl",MPLCONFIGDIR="mpl",MESA_SHADER_CACHE_DIR="mesa",
        NUMBA_CACHE_DIR="numba",TORCH_COMPILE_DEBUG_DIR="debug").items():
        d = out/"cache"/name
        d.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(d)
    os.environ.update(ORA_RUNTIME=str(RT), ORA_REPO=str(SRC),ABC_MJB_CACHE="0",ABC_PREFETCH="0",
        TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",HF_HUB_DISABLE_PROGRESS_BARS="1",PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",
        TORCHINDUCTOR_COMPILE_THREADS="1")
    bg = Path("agent_ui_backgrounds/v2")
    dest = Path(os.environ["ABC_SIM_CACHE_DIR"])/bg
    if not dest.exists():
        shutil.copytree(RT/"sim-v1/cache"/bg, dest)


def check(sha_expected):
    guard()
    assert __debug__ and os.geteuid() and sys.flags.isolated and Path.cwd() == RT
    assert SRC.resolve() == SRC and SRC.parent == P
    git = ["git","--no-optional-locks","-C",SRC]
    assert subprocess.check_output(git+["rev-parse","HEAD"],text=True).strip() == sha_expected
    assert not subprocess.check_output(git+["status","--porcelain"])
    assert read(P/"audit.json")["suite_budget"] == 768


def gpu_lock():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu in ("1","3","4","5","6") and gpu == os.environ["MUJOCO_EGL_DEVICE_ID"]
    lock = RT/f"followup-01/job-{gpu}.lock"
    fd, = [int(p.name) for p in Path("/proc/self/fd").iterdir() if p.is_symlink() and p.readlink()==lock]
    assert os.get_inheritable(fd)
    with lock.open() as f:
        try:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:
            return fd
    raise RuntimeError("No card lock")


def sample(obs, live=False):
    m = obs["live_metrics" if live else "metrics"]
    sc = obs["live_scene" if live else "scene"]
    row = dict(chunk=obs["chunk"], completed=obs["completed"], success=bool(m["success"]))
    if "hold_complete" not in m:
        return row
    for key in ("hold_complete","ball_lost_after_hold","inside_tray","ball_dropped","tray_table_contact",
                "both_handles_gripped","ball_gripper_contact","settling","lifted","handles_held",
                "late_placement","early_placement","rough_placement"):
        row[key] = bool(m.get(key,sc.get(key,False)))
    row.update(z=float(m["tray_lift_m"]),tilt=float(sc["tray_tilt_deg"]),
               dz=1000*float(sc["handle_height_diff_m"]), air_s=float(m.get("continuous_hold_s",0)))
    row["safe"] = row["inside_tray"] and not row["ball_dropped"] and not row["ball_lost_after_hold"]
    row["eligible"] = row["hold_complete"] and row["both_handles_gripped"] and row["safe"] and not row["ball_gripper_contact"]
    return row


def make_snapshot(pol, station, obs, job, out):
    seed = job["seed"]
    dest = P/"snapshots"/job["id"]
    dest.mkdir()
    ph, pt = dest/"physics.npz",dest/"policy.pt"
    before = pol.signature()
    meta = station.save(ph)
    pol.save(pt)
    assert meta["sha256"] == sha(ph) and obs["signature"] == meta["signature"]
    # One continuous continuation and a matching continuation after a full
    # restore. The saved snapshot precedes both. Neither is a training sample.
    try:
        (P/"control"/("continuity-"+job["batch"])).mkdir()
        test = True
    except FileExistsError:
        test = False

    def step(check_obs):
        actions, rows = pol.step(check_obs["images"],check_obs["state"])
        result = station.step(actions) if actions is not None else station.drain()
        return dict(policy=pol.signature(),physics=result["signature"],
                    tokens=[r["returned_ids"] for r in rows],
                    action=hashlib.sha256(actions.tobytes()).hexdigest() if actions is not None else None)

    if test:
        expected = step(obs)
    pol.end()
    restored = station.restore(ph)
    assert restored["signature"] == obs["signature"]
    probe = out/"restored"
    probe.mkdir()
    pol.start(probe,seed,None,restored["prompt"],snapshot=pt,train=False,record=False)
    assert before == pol.signature()
    ref = dict(seed=seed, chunk=obs["chunk"], completed=obs["completed"], sha256=sha(pt),
               policy_signature=before,physics_sha=sha(ph),signature=obs["signature"],
               restore_max_abs=restored["restore_max_abs"],image_hashes=restored["image_hashes"],
               metrics=sample(obs,True),observed=sample(obs),resume_test=test)
    if test:
        actual = step(restored)
        put(dest/"continuity.json",dict(direct=expected,restored=actual))
        assert expected==actual and expected["action"] is not None
    put(dest/"verified.json",ref)
    return str(dest)


def branch_reward(rows, initial, horizon, success):
    safe = []
    for r in rows:
        if not r["safe"]:
            break
        safe.append(r)
    assert initial["z"] > 0
    descent = max([0.] + [1. if r["tray_table_contact"] else
                  min(1.,1.-r["z"]/initial["z"]) for r in safe])
    stable = len(safe)/horizon*math.exp(-statistics.mean(r["tilt"] for r in safe)/3) if safe else 0.
    sync = math.exp(-statistics.mean(abs(r["dz"]) for r in safe)/8) if safe else 0.
    parts = dict(descent=.25*descent, stability=.15*stable, synchrony=.10*sync)
    return dict(reward=1. if success else min(.5,sum(parts.values())), parts=parts,
                survival=len(safe), descent=descent)


def episode(pol, station, job, path, version):
    start = time.time()
    mode, seed, task = job["mode"],job["seed"],job.get("task",TRAY)
    train = mode in ("scan","train")
    collect = mode == "collect"
    if train or collect:
        assert task == TRAY and 20 <= seed <= 43
    else:
        assert mode=="eval" and task in (TRAY,DISH,MIRROR) and 0<=seed<(10 if task==TRAY else 5)
    pt, ref, snapshot, extra = None, None, None, {}
    if train:
        d = Path(job["snapshot"])
        assert d.parent==P/"snapshots" and d.resolve()==d
        ref = read(d/"verified.json")
        pt = d/"policy.pt"
        assert ref["seed"]==seed and sha(pt)==ref["sha256"] and sha(d/"physics.npz")==ref["physics_sha"]
        obs = station.restore(d/"physics.npz")
        assert obs["signature"] == ref["signature"]
    else:
        obs = station.reset(seed,task)
    policy_seed = job["policy_seed"] if train else 10000+seed if task==MIRROR else None
    horizon = job["horizon"] if train else 200 if collect else 1152 if task==MIRROR else 768
    assert not train or 40<=horizon<=140
    p = job.get("adapter")
    digest = job.get("digest")
    pol.start(path,seed,policy_seed,obs["prompt"],snapshot=pt,train=train,
              adapter=Path(p) if p else None,digest=digest,record=train)
    policy_start = time.time()
    if train:
        assert sample(obs,True)["eligible"]
    z0 = sample(obs,True) if task==TRAY else None
    trajectory, decisions, calls, trials = [], [], 0, []
    reason = "budget"
    rng = random.Random(job.get("decay_seed",0))
    with (path/"physical.jsonl").open("x") as f:
        for k in range(horizon):
            guard()
            alpha = 1.
            scan = mode=="scan" and k%15==0
            if scan:
                alpha = job["alpha"]
            elif mode=="train" and job["arm"]=="B" and k%15==0 and rng.random()<.5:
                alpha = rng.choice(job["levels"])
            actions, rows = pol.step(obs["images"],obs["state"],scale=alpha,scan=scan)
            calls += len(rows)
            if scan:
                r = rows[0]
                trials.append(dict(k=k,alpha=alpha,**{name:r[name] for name in
                    ("route0","route1","flip","sample0","sample1","sample_flip")}))
            if actions is None:
                reason = "done"
                break
            decisions.append(rows[-1]["returned_ids"])
            obs = station.step(actions)
            live = sample(obs,True)
            trajectory.append(live)
            print(json.dumps(dict(k=k,alpha=alpha,live=live,frame=sample(obs)),allow_nan=False),file=f,flush=True)
            if (k+1)%25 == 0:
                print("PROGRESS",job["id"],k+1,round(time.time()-start,2),live.get("air_s"),flush=True)
            if collect and live["eligible"]:
                snapshot = make_snapshot(pol,station,obs,job,path)
                reason = "critical"
                break
            if train and (live["success"] or not live["safe"]):
                reason = "success" if live["success"] else "ball_lost"
                break
        if snapshot is None:
            obs = station.drain()
            tail = sample(obs)
            print(json.dumps(dict(settled=tail),allow_nan=False),file=f)
            if trajectory and reason!="ball_lost":
                trajectory[-1] = tail
        else:
            tail = trajectory[-1]
    pol.end()
    success = tail["success"]
    if train:
        extra = branch_reward(trajectory,z0,horizon,success)
        extra.update(snapshot=str(pt),snapshot_sha256=ref["sha256"])
    else:
        extra["saved"] = snapshot
    if task==TRAY:
        lower = [r for r in trajectory if r["hold_complete"] and r["safe"]]
        placed = next((i for i,r in enumerate(lower) if r["tray_table_contact"] and not r["lifted"]),None)
        down = lower if placed is None else lower[:placed+1]
        extra.update(hold_complete=any(r["hold_complete"] for r in trajectory),
                     table_return_with_ball=placed is not None,
                     median_tilt=statistics.median(r["tilt"] for r in down) if down else None,
                     median_abs_dz_mm=statistics.median(abs(r["dz"]) for r in down) if down else None)
    rep = sum(x==y for x,y in zip(decisions,decisions[1:]))
    summary = dict(**extra, task=task, seed=seed, policy_seed=policy_seed, reason=reason, status="complete",
                   mode=mode,sha=version, id=job["id"], gpu=int(os.environ["CUDA_VISIBLE_DEVICES"]),
                   horizon=horizon,chunks=len(decisions),turns=calls,terminal_success=success,
                   binary_success=int(success),guard=not train,adaptive=not train,adapter_sha256=digest,
                   trials=trials, final=tail, seconds=time.time()-start, reset_s=policy_start-start,
                   repeated_chunk_rate=rep/(len(decisions)-1) if len(decisions)>1 else None)
    put(path/"summary.json",summary)
    put(path/"shas.json",{p.name:sha(p) for p in path.iterdir() if p.is_file()})
    return summary


def worker(args):
    fd = gpu_lock()
    worker_id = f"{args.batch}-{os.environ['CUDA_VISIBLE_DEVICES']}-{args.slot}"
    home = P/"workers"/worker_id
    home.mkdir()
    prepare(home)
    from physical import Station
    from policy import Policy
    queue, stop = P/"queue"/args.batch, P/"control"/(args.batch+"-stop")
    config = read(queue/"config.json")
    deadline = config["until"]
    pol = Policy()
    try:
        with Station(home,fd) as station:
            put(home/"ready.json",dict(pid=os.getpid(),sha=args.sha))
            while not stop.exists():
                guard()
                if time.time() >= deadline:
                    raise TimeoutError("Worker phase timeout")
                for item in sorted(queue.glob("job-*.json")):
                    job = read(item)
                    key = job["id"]
                    if job.get("slot",args.slot) != args.slot:
                        continue
                    try:
                        os.link(item,P/"claimed"/(key+".json"))
                    except FileExistsError:
                        continue
                    print("BEGIN",key,time.time(),flush=True)
                    path = P/"episodes"/key
                    path.mkdir()
                    result = episode(pol,station,job,path,args.sha)
                    put(P/"done"/(key+".json"),result)
                    print("END",key,result["reason"],result["chunks"],round(result["seconds"],1),flush=True)
                    break
                else:
                    if not config.get("persistent") and all((P/"done"/(read(item)["id"]+".json")).exists() for item in queue.glob("job-*.json")):
                        return
                    time.sleep(1.)
    finally:
        pol.close()


def pool(args):
    fd = gpu_lock()
    jobs = []
    g = os.environ["CUDA_VISIBLE_DEVICES"]
    batch = P/"queue"/args.batch
    info = read(batch/"config.json")
    assert g in info["gpus"] and time.time()<info["until"]<=DEADLINE
    try:
        for i in range(info["lanes"]):
            guard()
            log = P/"logs"/f"{args.batch}-gpu{g}-{i}.log"
            cmd = [sys.executable,"-IBu",__file__,args.sha,args.batch,"--slot",str(i)]
            with log.open("x") as f:
                jobs.append(subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,pass_fds=(fd,)))
            time.sleep(1.5)
        while True:
            guard()
            if time.time()>=info["until"]:
                raise TimeoutError("Batch limit")
            codes = [j.poll() for j in jobs]
            if all(c is not None for c in codes):
                if any(c!=0 for c in codes):
                    raise RuntimeError(str(codes))
                break
            if any(c not in (0,None) for c in codes):
                (P/"control"/(args.batch+"-stop")).touch(exist_ok=True)
            time.sleep(2)
    finally:
        # Only private child handles of this exact locked run.
        for j in jobs:
            if j.poll() is None:
                j.terminate()
        for j in jobs:
            j.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sha")
    ap.add_argument("batch")
    ap.add_argument("--slot",type=int)
    args = ap.parse_args()
    check(args.sha)
    if args.slot is None:
        pool(args)
    else:
        worker(args)
