"""Post-hoc consistency checks, transition contrasts and support, CPU only."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

RT=Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P=RT/"followup-07-memory-ablation"
Q=RT/"followup-06-3d-probe"
SIGNS={n:np.asarray(list(itertools.product((-1.,1.),repeat=n))) for n in (5,10)}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def guard():
    if shutil.disk_usage(P).free<200<<30 or time.time()>=float(os.environ["PROBE_DEADLINE"]):
        raise RuntimeError("Disk/time budget")


def line(p):
    with p.open() as f:
        return [json.loads(b) for b in f]


def csvout(p,rows):
    guard()
    with p.open("x") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def check(task,out):
    root=P/"features"/task
    data=line(Q/"data"/(task+".jsonl"))
    index=json.loads((root/"index.json").read_bytes())
    checks=line(root/"checks.jsonl")
    old=json.loads((Q/"features"/task/"ora.json").read_bytes())
    cases=[]
    assert len(checks)==len(index["samples"])==dict(bar=200,tray=100)[task]
    expect=Counter({s:20 if task=="bar" else 10 for s in range(10)})
    assert Counter(c["seed"] for c in checks)==expect
    assert len({c["row"] for c in checks})==len(checks)
    for c,s in zip(checks,index["samples"],strict=True):
        j=c["row"]
        assert s["row"]==j and s["decoded_sha256"]==old["samples"][j]["decoded_sha256"]
        assert all(c[k]==s[k]==data[j][k] for k in ("chunk","seed"))
        r,p=c["history_kv"],c["history_pos"]
        assert (s["resident"],s["offset"])==(r,p)
        assert (c["A4_identical_KV_tensors"],c["A4_fresh_GDN_layers"],
                c["A5_empty_attention_layers"],c["A5_identical_GDN_tensors"])==(16,24,8,48)
        a=c["arms"]
        assert a["A1"]==a["A4"]==[r,p] and a["A3"]==a["A5"]==[0,p] and a["A2"]==[0,0]
        item=dict(seed=c["seed"],chunk=c["chunk"],row=j,phase=data[j]["phase"],kv=r,pos=p,
                  n=s["n"],A4_KV_bytechecks=16,A4_fresh_gdn=24,A5_empty_kv=8,A5_gdn_bytechecks=48)
        if task=="bar":
            lo,hi=c["span"]
            assert a["A5p"]==[hi-lo,p] and lo==912
            k=min(c["chunk"],4)
            assert c["retained_actions"]==k
            m=c["window_positions"]
            assert all(x[0]<x[1]<x[2] for x in m)
            assert all(u[2]==v[0] for u,v in zip(m,m[1:]))
            assert a["A6"]==[r+k*924,p+k*183] and a["A6"][1]==m[-1][2]
            assert sum(int(t[3]==924) for t in m)>=k
            item.update(prompt_n=hi-lo,A6_kv=a["A6"][0],A6_position=a["A6"][1],
                        A6_actions=k,A6_think_turns=len(m)-k)
        cases.append(item)
    csvout(out/"interventions.csv",cases)
    return dict(sha=index["sha"],task=task,frames=len(cases),n_seeds=len(expect),
                checks_sha=sha(root/"checks.jsonl"),index_sha=sha(root/"index.json"),
                inputs=sha(Q/"data"/(task+".jsonl")),matched_rgb=len(cases),
                routes_sha=sha(root/"routes.jsonl"),phase=dict(Counter(c["phase"] for c in cases)),
                peak_gib=index["peak_allocated_gib"],elapsed=index["elapsed"],
                summary={k:[min(c[k] for c in cases),max(c[k] for c in cases)]
                         for k in cases[0] if k not in ("phase","row","seed")})


def flip(x):
    return float(np.mean(np.abs((SIGNS[len(x)]*x).mean(1))>=abs(x.mean())-1e-12))


def profile(task,out):
    root=P/"stats"/task
    manifest=json.loads((root/"manifest.json").read_bytes())
    assert sha(root/"deltas.csv")==manifest["files"]["deltas.csv"]
    diff=defaultdict(dict)
    fold={}
    with (root/"deltas.csv").open() as f:
        for r in csv.DictReader(f):
            seed=int(r["seed"])
            key=r["label"],r["probe"],r["readout"],r["contrast"]
            assert fold.setdefault(seed,int(r["fold"]))==int(r["fold"])
            diff[key].setdefault(int(r["layer"]),{})[seed]=float(r["delta"])
    result=[]
    for (name,probe,read,c),d in diff.items():
        for before,after in ((8,16),(16,28)):
            x=np.array([d[after][s]-d[before][s] for s in range(10)])
            y=np.array([x[[s for s in fold if fold[s]==j]].mean() for j in range(5)])
            result.append(dict(task=task,label=name,probe=probe,readout=read,contrast=c,
                               before=before,after=after,later_minus_earlier=x.mean(),sd=x.std(ddof=1),
                               neg=(x< -1e-12).sum(),pos=(x>1e-12).sum(),
                               seed_p=flip(x),fold_p=flip(y)))
    csvout(out/"depth.csv",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=["bar","tray"])
    task=parser.parse_args().task
    assert __debug__ and os.geteuid() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    guard()
    out=P/"stats"/(task+"_check")
    out.mkdir()
    record=check(task,out)
    profile(task,out)
    with (out/"audit.json").open("x") as f:
        json.dump(record,f,ensure_ascii=False,indent=2)
    print("AUDIT_OK",record)
