"""One lock-inheriting bounded batch; a unique attempt directory on every retry."""
from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import (HERE, ROOT, RT, META, ALL, BASE, SUPPLEMENT, FIRST, ZERO, ABLATE, FACTOR,
                    FRESH, DISCRETE, PREGRASP, CHOICE, BAG, ROD, ROT, MIR, OFFSET, V1, PRIV, LOCK,
                    RULE, SPLITS, REVISION, REFERENCE, REVIEW, key, suite, read, sha, mark, path, prior, verify_host)
from validate import inspect, select, bag_reference, validate_reuse
from lane import GPU, COMMIT, STATION, log, serial, check_head
import lane

FRAME_OLD = "433c637060c2ed6fb8c2d6ca5c58ce814596b93f"
FRAME_HOLD = "investigate:433c637:physical-grasp-site-vs-encoder-frame"
FRAME_REJECTED = META / "frame-invalid"


def publish(p,data):
    tmp = p.with_suffix(f".{time.time_ns()}.tmp")
    with tmp.open("x") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
    os.link(tmp,p)
    tmp.unlink()


def skipped(j):
    return META / (key(j)+".skip")


def ready(j):
    return mark(j).is_file() or skipped(j).is_file()


def available():
    p = META/"pause"
    h = META/"hold"
    return (shutil.disk_usage(RT).free > (100<<30) and (not h.exists() or h.read_text().strip()==FRAME_HOLD) and
            (not p.exists() or p.read_text().strip() == "retire:b8e111a51757ce4c1efdfb05167eda47f1c5f248"))


def check_frame_repair():
    # Existing run only. Independent same-q audit, locked interface and zero controls
    # must all remain unchanged. The exact old hold stays effective on old workers.
    if not (META/"hold").exists() and not FRAME_REJECTED.exists():
        return
    evidence = ROOT/"frame-audit-1797830238159876098"/"frame_audit.json"
    assert sha(evidence) == "e90c3f43171f1458c21967258e567ff5e84772d4b1196e7d2cb258cbd9d19249"
    data = read(evidence)
    assert data["passed"] and data["zero_identical"] and data["revision"] == REVISION
    assert all(sha(mark(tuple(x["job"]))) == x["control_sha256"] for x in data["source_manifests"])
    assert sha(LOCK) == "83e4074ba0dc103266fc8a10f8757b4818b3ae1ddbd98348e4624694b234a38f"


def exclude_old_frames():
    # Called under queue.lock before each claim. An old lane may still be finishing
    # its final trial. Its own lease protects that trial until its marker is complete.
    if not (META/"hold").exists() and not FRAME_REJECTED.exists():
        return
    FRAME_REJECTED.mkdir(exist_ok=True)
    for j in FACTOR:
        if j[0] not in ("micro","combined"):
            continue
        src = mark(j)
        dest = FRAME_REJECTED/src.name
        if not src.exists() or dest.exists():
            continue
        r = read(src)
        if r["commit"] != FRAME_OLD:
            continue
        assert tuple(r["job"]) == j and r["changed"] and not r.get("reuse")
        p = Path(r["path"])
        assert p.is_relative_to(ROOT/"attempts"/key(j))
        assert sha(p/"summary.json")==r["summary_sha256"] and sha(p/"plans.jsonl")==r["files"]["plans.jsonl"]
        # Move only the completion ticket. Preserve every original attempt in situ.
        src.rename(dest)
        log("FRAME_EXCLUDED",j,p)


def setup():
    assert available()
    fd = verify_host()
    with serial():
        check_frame_repair()
        exclude_old_frames()
        if not (ROOT/"design.json").exists():
            publish(ROOT/"design.json",dict(created=time.time(), initial_commit=COMMIT, revision=REVISION,
                first=FIRST, base=BASE, supplement=SUPPLEMENT, zero=ZERO, route_rule=RULE,
                contrasts=ABLATE, factorial=FACTOR, pregrasp_if_clipped=PREGRASP,
                conditional_reset=FRESH, discrete=DISCRETE, splits=SPLITS, privileged=sorted(PRIV),
                upstream_commit=REFERENCE, reviewed_pairs=REVIEW, jobs=ALL, free=shutil.disk_usage(RT).free))
        assert read(ROOT/"design.json")["jobs"] == [list(j) for j in ALL]
    return fd


def pass_zero():
    return all(mark(j).exists() and read(mark(j))["match"] is True for j in ZERO)


def order():
    # These controls are real trials, not additional samples. The geometry arms
    # never unlock until all four full zero-correction comparisons have passed.
    yield from FIRST
    yield from (j for j in BASE if j not in FIRST)
    yield from SUPPLEMENT
    if all(mark(j).exists() for j in BASE+SUPPLEMENT):
        yield from ZERO
        yield from ABLATE
    else:
        return
    if not all(mark(j).exists() for j in ABLATE+ZERO):
        return
    if not LOCK.exists():
        publish(LOCK,select())
    if not pass_zero() and not (META/"zero_mismatch.json.flag").exists():
        failures = [j for j in ZERO if not read(mark(j))["match"]]
        publish(META/"zero_mismatch.json.flag",dict(jobs=failures))
        log("ZERO_MISMATCH_2B_BLOCKED",failures)
    if pass_zero():
        route = read(LOCK)["route"]
        for j in FACTOR:
            a,t,k = j
            if a == "macro" and k < 5 and (route == "user" or (t == ROT and route == "prefill")):
                if not mark(j).exists():
                    origin = ("spatial" if route == "user" else "prefill",t,k)
                    p = prior(origin) if route == "user" else path(origin)
                    r = read(p/"summary.json")
                    assert r["base_revision"] == REVISION
                    hashes = validate_reuse(p,t,k,route)
                    publish(mark(j),dict(job=j,path=str(p),reuse=origin,privileged=True,**hashes,
                            commit=r["commit"],success=r["success"],chunks=r["chunks"],elapsed=0))
                continue
            if a == "combined" and not mark(("macro",t,k)).exists():
                continue
            yield j
        rods = [("combined",ROD,k) for k in range(10)]
        if all(mark(j).exists() for j in rods):
            if any(read(mark(j))["clipped"] for j in rods):
                yield from PREGRASP
            else:
                for j in PREGRASP:
                    if not ready(j):
                        publish(skipped(j),dict(reason="no executed wrist clipping on combined rod trials"))
    for j in FRESH:
        if ready(j):
            continue
        _,t,k = j
        if t == BAG and k < 5:
            file = META / f"bag-baseline-{k}.ref"
            if not file.exists():
                publish(file,bag_reference(k))
            b = read(file)
        else:
            b = read(mark(("base",t,k)))
        if not b["eligible"]:
            publish(skipped(j),dict(reason="no observed natural stop or unmet 40% policy observation"))
            continue
        yield j
    yield from DISCRETE


def take():
    with serial():
        exclude_old_frames()
        for j in order():
            if ready(j):
                continue
            a,t,k = j
            # A crash cannot turn a partial directory into a scored trial.
            f = (META/(key(j)+".lease")).open("a")
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            if ready(j):
                f.close()
                continue
            attempts = ROOT/"attempts"/key(j)
            attempts.mkdir(exist_ok=True)
            prev = sorted(attempts.iterdir())
            archived = FRAME_REJECTED/mark(j).name
            excluded = prev and archived.exists() and Path(read(archived)["path"]).parents[3] == prev[-1]
            if prev and not excluded and not (prev[-1]/"failure.json").exists():
                publish(prev[-1]/"failure.json",dict(job=j,reason="orphaned attempt",time=time.time()))
            version_attempts = sum((v/"start.json").is_file() and read(v/"start.json")["commit"] == COMMIT
                                   for v in prev)
            if version_attempts >= 3 or (prev and time.time()-prev[-1].stat().st_mtime < 35):
                f.close()
                continue
            # Avoid flooding the queue if a new implementation path fails its first trial.
            family = t if a == "base" else a
            failures = list((META/"issues").glob(f"{COMMIT}-{family}-*.json"))
            if len(failures) >= 3:
                f.close()
                continue
            d = attempts/f"{time.time_ns()}-gpu{GPU}"
            d.mkdir()
            return j,d,f,family


def sample_gpu(d):
    with (d/"gpu.csv").open("a") as f:
        subprocess.run(["nvidia-smi","-i",GPU,
            "--query-gpu=timestamp,index,memory.used,memory.free,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits"],stdout=f,timeout=12,check=False)


def run(j,d,fd,lease):
    a,t,k = j
    mode = "done_or_budget"
    if a in ("reset","reset_diag"):
        # Assign the same trigger to both arms before either is run. Prefer
        # a natural stop when there is one, irrespective of terminal success.
        # Only non-stoppers with unmet conditions at start(461) use the clock.
        b = read(META/f"bag-baseline-{k}.ref") if t == BAG and k < 5 else read(mark(("base",t,k)))
        if b["stop"]:
            mode = "done"
    env = dict(os.environ, ORA_PROBE_ARM=a, ORA_PROBE_ACTIVE=str(d/"active.json"), RESET_TRIGGER=mode)
    with socket.socket() as one,socket.socket() as two:
        for sock in (one,two):
            sock.bind(("127.0.0.1",0))
        ports = [str(x.getsockname()[1]) for x in (one,two)]
    p = d/a/suite(t)/t/f"seed-{k:03d}"
    cmd = [STATION,"-IBu",HERE/"trial.py","--suite",suite(t),"--task",t,"--seed",str(k),
           "--out",d/a,"--model-port",ports[0],"--station-port",ports[1],"--stride","16"]
    log("START", j, d.name)
    publish(d/"start.json",dict(job=j,commit=COMMIT,gpu=GPU,time=time.time(),available=shutil.disk_usage(RT).free))
    with (d/"worker.log").open("x") as out:
        child = subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                                 pass_fds=(fd,lease.fileno()),start_new_session=True)
        started = time.monotonic()
        while child.poll() is None:
            try:
                sample_gpu(d)
            except Exception as e:
                log("GPU_SAMPLE",type(e).__name__)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # Only an isolated process group created by this call can time out.
                if time.monotonic()-started > 4200 and child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=40)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL)
                        child.wait()
                    raise TimeoutError("isolated worker exceeded 70 min")
    if child.returncode:
        raise RuntimeError(f"trial exit={child.returncode}, see {d}/worker.log")
    evidence = inspect(j,p)
    assert evidence["commit"] == COMMIT
    evidence["audit_time"] = time.time()
    publish(mark(j),evidence)
    log("VERIFIED", j, evidence["chunks"],evidence["success"],"prefix",evidence["match"],
        "history",(evidence["history"] or {}).get("changed"))


def main():
    fd = setup()
    log("BATCH",GPU,COMMIT)
    snapshot(fd)
    for _ in range(4):
        check_head()
        if not available():
            return 22
        item = take()
        if item is None:
            final = False
            with serial():
                done = sum(ready(j) for j in ALL)
                log("NO_AVAILABLE",done,len(ALL))
                if done == len(ALL):
                    if not (ROOT/"complete.json").exists():
                        publish(ROOT/"complete.json",dict(time=time.time(),commit=COMMIT,
                            verified=sum(mark(j).is_file() for j in ALL),total=done))
                    final = True
            if final:
                snapshot(fd,final=True)
                return 0
            return 21
        j,d,lease,family = item
        with lease:
            try:
                run(j,d,fd,lease)
            except Exception as e:
                traceback.print_exc()
                issue = dict(job=j,path=str(d),time=time.time(),gpu=GPU,commit=COMMIT,
                             reason=repr(e),trace=traceback.format_exc())
                publish(d/"failure.json",issue)
                publish(META/"issues"/f"{COMMIT}-{family}-{d.name}.json",issue)
                return 20
    return 20


def snapshot(fd,final=False):
    if not final and FRAME_REJECTED.exists() and (META/f"p1-{FRAME_OLD}.audit").exists():
        return
    if not final and not all(mark(j).exists() for j in FIRST):
        return
    stage = "final" if final else "p1" if all(mark(j).exists() for j in BASE) else "first"
    ticket = META/(stage+"-"+COMMIT+".audit")
    with serial():
        if ticket.exists():
            return
        out = ROOT/"logs"/("audit-"+stage+"-"+str(time.time_ns())+".log")
        publish(ticket,dict(stage=stage,log=str(out),gpu=GPU,commit=COMMIT))
    log("SUMMARIZE",stage,out)
    with out.open("x") as f:
        cmd = [STATION,"-IBu",HERE/"summarize.py"] + (["--final"] if final else [])
        p = subprocess.run(cmd,pass_fds=(fd,),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
    log("SUMMARY_EXIT",stage,p.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
