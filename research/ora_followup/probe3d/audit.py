"""Read-only alignment negative controls and provenance for the selected evaluation cohort."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ora_features import DEEP, P, TASKS, room


def test(row):
    path = Path(row["source"])
    assert path.resolve()==path and path.is_relative_to(DEEP/"attempts")
    with gzip.open(path/"physics_trace.jsonl.gz","rb") as f:
        phys = [json.loads(b) for b in f if b'"phase":"initial"' in b or b'"phase":"chunk_end"' in b]
    with (path/"episode_trace.jsonl").open("rb") as f:
        obs = [r for r in map(json.loads,f) if r["turn_type"]=="capture" and r["phase"] in ("initial","start")]
    assert [r["chunk_idx"] for r in obs]==list(range(len(obs)))
    assert len(phys)==row["chunks"]+1 and len(obs)==row["observations"]
    # Budget exhaustion can stop before the next observation after the last action.
    assert len(phys)-len(obs) in (0,1)
    a = np.array([r["q14"] for r in obs[1:]])
    b = np.array([r["q14"] for r in phys[:len(obs)]])
    true = np.abs(a-b[:-1]).max(1)
    late = np.abs(a-b[1:]).max(1)
    early = np.abs(a[1:]-b[:-2]).max(1)
    mask = np.array([r["phase"]=="start" for r in obs[1:]])
    assert mask.all() and true.max()<2e-6
    return dict(task=row["task"],seed=row["seed"],observations=len(obs),n_start=len(a),
                q14_max=true.max(),same_within_tol=int((true<2e-6).sum()),
                late_outside_tol=int((late>=2e-6).sum()),early_outside_tol=int((early>=2e-6).sum()),
                earlier_n=len(early),triplets=row["available"],unique=row["unique"],selected=row["selected"],
                thread_mismatch=row.get("thread_label_mismatch"),control_sha256=row["sha256_control"],
                **{p:row["phases"].get(p,0) for p in ("pregrasp","carry","contact","pre_release","hover","fall")})


def main():
    assert __debug__ and os.geteuid() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    room()
    records = []
    for t in TASKS:
        meta = json.loads((P/"data"/(t+".json")).read_bytes())
        with (P/"data"/(t+".jsonl")).open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==meta["sha256"]
        for row in meta["source"]:
            room()
            records.append(test(row))
        print("ALIGN",t,len(records),flush=True)
    assert len(records)==40
    dest = P/("align-"+str(time.time_ns())+".csv")
    with dest.open("x") as f:
        w = csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    print("DONE",dest,flush=True)


if __name__=="__main__":
    main()
