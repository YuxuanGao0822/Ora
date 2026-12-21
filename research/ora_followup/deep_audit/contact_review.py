"""Supplementary no-rollout contact review. Called with the same GPU lease as an audit."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import ROOT, BASE, MUG, DISH, SPLITS, mark, path, sha, read, audit, verify_host
from aggregate import csv_file
from contact_runs import contact_runs


def main():
    fd = verify_host()
    assert fd>=0 and shutil.disk_usage(ROOT).free > (100<<30)
    out = ROOT/f"contact-review-{time.time_ns()}"
    out.mkdir()
    print("CONTACT_REVIEW",out)
    runs, files, counts = [], [], []
    for j in BASE:
        _,task,seed = j
        if task not in (MUG,DISH) or not mark(j).exists():
            continue
        p = path(j)
        h = read(mark(j))
        for name in ("physics_trace.jsonl.gz","summary.json"):
            assert sha(p/name)==h["files"][name]
        rows = contact_runs(p)
        entry = dict(task=task,seed=seed,arm="base",privileged=False,success=h["success"],
                     split="exploratory" if seed<5 else "held_out")
        files.append(dict(**entry,path=str(p),sha256=h["files"]["physics_trace.jsonl.gz"],
                          operations=len(rows),distinct_objects=len({e["body"] for e in rows})))
        for i,row in enumerate(rows):
            runs.append({**row, **entry, "operation_index":i})
        print("PROCESSED",j,len(rows))
    for task in (MUG,DISH):
        for split,ids in SPLITS.items():
            trial = [x for x in files if x["seed"] in ids and x["task"]==task]
            obs = [x for x in runs if x["seed"] in ids and x["task"]==task]
            for kind in sorted({x["kind"] for x in obs}):
                v = [x for x in obs if x["kind"]==kind]
                counts.append(dict(task=task,split=split,kind=kind,episodes=len(trial),
                                   episode_seeds=sorted({x["seed"] for x in v}),segments=len(v),
                                   with_pre_release=sum(x.get("t_pre_release") is not None for x in v),
                                   with_post=sum(x.get("t_post_release_1") is not None for x in v)))
    meta = dict(analysis_commit=os.environ["PROBE_SHA"], complete=len(files)==20, files=files, counts=counts)
    audit.save(out/"contact_runs.json",dict(**meta,runs=runs))
    audit.save(out/"contact_status.json",meta)
    csv_file(out/"contact_counts.csv",counts)
    csv_file(out/"contact_runs.csv",runs)
    with (out/"SHA256SUMS").open("x") as f:
        for x in sorted(out.iterdir()):
            if x.name != "SHA256SUMS":
                print(sha(x),x.name,sep="  ",file=f)
    print("CONTACT_DONE",out,len(files),len(runs),sha(out/"SHA256SUMS"))


if __name__=="__main__":
    main()
