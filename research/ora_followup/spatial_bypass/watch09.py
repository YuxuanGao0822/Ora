"""Detached CPU watchdog for this run only. The existing reserve manager owns all allocations."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common09 import P, RT, ROOT, owned, digest, read

CARDS = (1,3,4,5,6)
LOCKS = RT/"followup-01"
MANAGER = LOCKS/"reserve_v2.py"
MANAGER_SHA = "b0b552e0575fec3d4c444e451b732509b46d96309997a0862185f39427100b0f"
INTERVAL = 10.


def owner(path,locks):
    st=path.stat()
    token=f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    return locks.get(token)


def is_running(pid, program):
    if not pid or pid<=1:
        return False
    p=Path("/proc")/str(pid)
    try:
        if p.stat().st_uid!=os.getuid():
            return False
        # Read only the executable script name on a known job or manager PID.
        return (p/"comm").read_text().strip().startswith("python") and (
            any(x.endswith(b"/"+program.encode()) for x in (p/"cmdline").read_bytes().split(b"\0")[:4]))
    except (FileNotFoundError,ProcessLookupError,PermissionError):
        return False


def inventory():
    output=subprocess.check_output(
        ["nvidia-smi","-i",",".join(map(str,CARDS)),
         "--query-gpu=index,memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits"],
        timeout=5,text=True)
    res={}
    for line in output.splitlines():
        idx,used,free,util=[x.strip() for x in line.split(",")]
        res[int(idx)]=dict(used_mib=int(used),free_mib=int(free),util=int(util) if util.isdigit() else None)
    assert sorted(res)==list(CARDS)
    return res


def publish(folder, name, row):
    dest=folder/name
    tmp=folder/f".{name}-{os.getpid()}"
    tmp.write_text(json.dumps(row,allow_nan=False)+"\n")
    os.replace(tmp,dest)


def children(parent):
    result={}
    if parent:
        try:
            child=(Path("/proc")/str(parent)/"task"/str(parent)/"children").read_text().split()
            for pid in map(int,child):
                if is_running(pid,MANAGER.name):
                    fields=(Path("/proc")/str(pid)/"cmdline").read_bytes().strip(b"\0").split(b"\0")
                    if fields[-1]==str(parent).encode() and fields[-2].isdigit() and int(fields[-2]) in CARDS:
                        result[int(fields[-2])]=pid
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            pass
    return result


def main():
    sha,tag,version=sys.argv[1:]
    os.umask(0o077)
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.getuid()!=0 and Path.cwd()==RT
    assert __debug__ and sys.flags.isolated and ROOT.parent==P and ROOT.resolve()==ROOT
    git=["git","--no-optional-locks","-C",ROOT]
    assert subprocess.check_output(git+["rev-parse","HEAD"],text=True).strip()==sha
    assert not subprocess.check_output(git+["status","--porcelain"])
    run=owned(P/tag)
    cfg=read(run/"design.json")
    assert cfg["sha"]==version and run.name=="study1" and digest(MANAGER)==MANAGER_SHA
    folder=owned(P/"watch")
    folder.mkdir(exist_ok=True)
    lock=(folder/"watch.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pid=cfg["coordinator"]
    misses=absent=verified=0
    last_spawn=-1000.
    tick=time.monotonic()
    manager_child=None
    audit=None
    while not (folder/"stop").exists():
        try:
            now=time.time()
            lines=[s.split() for s in Path("/proc/locks").read_text().splitlines()]
            table={p[5]:int(p[4]) for p in lines if len(p)>=8 and p[1]=="FLOCK" and p[3]=="WRITE"}
            manager=owner(LOCKS/"reserve.lock",table)
            alive=is_running(manager,MANAGER.name)
            jobs={g:owner(LOCKS/f"job-{g}.lock",table) for g in CARDS}
            released=(LOCKS/"RELEASE_RESERVE").exists()
            ok=is_running(pid,"driver09.py")
            misses=0 if ok else misses+1
            failed=(run/"failure.json").exists() or (not (run/"complete.json").exists() and misses>=2)
            event="failed" if failed else "complete" if (run/"complete.json").exists() else (
                "draining" if (run/"finish").exists() else "running")
            # The controller normally publishes finish itself. A lost controller
            # can leave orphaned lanes. Use their native cooperative exit only.
            if failed and not (run/"finish").exists():
                assert read(run/"design.json")==cfg
                (run/"finish").touch(exist_ok=True)
                print("COOPERATIVE_RETURN",time.ctime(),flush=True)
            if manager_child is not None and manager_child.poll() is not None:
                manager_child=None
            absent=0 if manager is not None else absent+1
            # Never start a second allocator. Reopen only the pre-existing
            # CPU service, which owns its own singleton and free-card checks.
            if (not released and absent>=2 and manager_child is None and
                    time.monotonic()-last_spawn>60 and digest(MANAGER)==MANAGER_SHA):
                last_spawn=time.monotonic()
                with (folder/"reserve-recovery.log").open("a") as log:
                    manager_child=subprocess.Popen([RT/"robotwin2-zero-v1/venv/bin/python","-IBu",MANAGER],
                        cwd=RT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                print("RESTORE_SERVICE",manager_child.pid,time.ctime(),flush=True)
            r=children(manager if alive else None)
            info=inventory()
            for g,card in info.items():
                card.update(lock_pid=jobs[g],reserve_pid=r.get(g),
                            reserved=bool(not jobs[g] and r.get(g) and 78*1024-128<=card["used_mib"]<=78*1024+128))
            verified=verified+1 if all(c["reserved"] for c in info.values()) else 0
            log=RT/"followup-09-spatial-bypass-m1/log/jobs1.log"
            progress=max([log.stat().st_mtime]+[p.stat().st_mtime for p in (run/"logs").glob("*.log")])
            row=dict(at=now,local=time.strftime("%F %T"),pid=os.getpid(),sha=sha,study_sha=version,
                     interval_s=INTERVAL,study=event,coordinator_alive=ok,manager=manager,manager_ok=alive,
                     release_requested=released,devices=info,all_reserved_samples=verified,
                     pairs=len(list((run/"pairs").glob("train-*.json"))),
                     evaluated=len(list((run/"receipts").glob("eval-*.json"))),
                     log_age_s=round(now-progress,1),free_gib=shutil.disk_usage(P).free//2**30)
            publish(folder,"status.json",row)
            with (folder/"gpu.jsonl").open("a") as f:
                print(json.dumps(row,allow_nan=False),file=f)
            if event=="complete" and audit is None and not (folder/"audit-launched.json").exists():
                with (folder/"audit.log").open("a") as stream:
                    audit=subprocess.Popen([sys.executable,"-IBu",ROOT/"research/ora_followup/spatial_bypass/audit09.py",
                                            sha,tag,"verified","full"],stdout=stream,stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL,start_new_session=True)
                publish(folder,"audit-launched.json",dict(at=now,pid=audit.pid))
            if audit is not None and audit.poll() is not None:
                publish(folder,"audit-exit.json",dict(code=audit.returncode))
                audit=None
            if released:
                print("RELEASE_REQUEST_RESPECTED",time.ctime(),flush=True)
                return
            if event in ("complete","failed") and verified>=2:
                publish(folder,"restored.json",row)
                if audit is None:
                    print("ALL_FIVE_RESERVED",time.ctime(),flush=True)
                    return
        except Exception:
            traceback.print_exc()
        tick+=INTERVAL
        if tick<time.monotonic():
            tick=time.monotonic()+INTERVAL
        time.sleep(max(0.,tick-time.monotonic()))


if __name__=="__main__":
    main()
