"""CPU-only receipts audit for M1. No model loads, simulations or eval selection."""
import collections
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common09 import ROOT, RT, P, owned, read, write, digest, room

BOOL = ("terminal_success","hold_complete","table_return_with_ball","late_placement",
        "ball_lost_after_hold","rough_placement","early_placement")
DESC = ("descending_abs_dz_mm","descending_tilt_deg","descending_ball_radial_offset_mm")
SIZE = tuple(f"{phase}_{var}" for phase in ("pre","post","lower")
             for var in ("pos_mm","rot_deg","grip"))
CONT = (*DESC,*SIZE)
META = ("id","arm","iteration","slot","seed","noise_seed","policy_seed","chunks","reason","think_turns",
        "guard_hits","peak_reserved_gib","seconds","episode_return","final_reward","first_hold_chunk",
        "first_return_chunk","first_failure_chunk","touch_bonus","z_ref_m","descending_chunks",
        "pre_chunks","post_chunks","lower_chunks","initial","first_grid","trace_sha256","motion_sha256",
        "actions_sha256","batch_sha256","model_sha","sha")
COLS = (*BOOL,*CONT)


def save(path,rows):
    assert rows
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def median(values):
    present = [x for x in values if x is not None]
    return statistics.median(present) if present else None


def summarize(arm,rows,split):
    result = dict(split=split,arm=arm,n=len(rows),
                  chunks=sum(r["chunks"] for r in rows),worker_seconds=sum(r["seconds"] for r in rows))
    for key in BOOL:
        result[key] = sum(r[key] for r in rows)
        result[key+"_rate"] = result[key]/len(rows)
    for key in CONT:
        result[key]=median(r[key] for r in rows)
        result[key+"_n"]=sum(r[key] is not None for r in rows)
    return result


def exact(gain,loss):
    n=gain+loss
    return min(1., 2.*sum(math.comb(n,i) for i in range(1+min(gain,loss)))/(2**n))


def contrast(split,idx,arm,ref,seeds):
    pairs = [(idx[(arm,k)],idx[(ref,k)]) for k in seeds]
    for key in BOOL+CONT:
        ds = [a[key]-b[key] for a,b in pairs if a[key] is not None and b[key] is not None]
        gain,loss = sum(d>0 for d in ds),sum(d<0 for d in ds)
        yield dict(split=split,contrast=arm+"-"+ref,metric=key,available=len(ds),
                   mean_delta=statistics.mean(ds) if ds else None,median_delta=median(ds),
                   higher=gain,lower=loss,tied=len(ds)-gain-loss,
                   mcnemar_exact=exact(gain,loss) if key in BOOL else None)


def audit_episode(run,r):
    p=run/"episodes"/r["id"]
    for f,key in [("actions.jsonl","actions_sha256"),("trace.jsonl","trace_sha256"),("motion.npz","motion_sha256")]:
        assert digest(p/f)==r[key]
    n=r["chunks"]
    assert r["stage"] in ("smoke","train","eval")
    ev=r["stage"]=="eval"
    assert ev==(r["batch_sha256"] is None)
    assert ev==(r["seed"]<20) and r["policy_seed"]==0
    assert n<=(768 if ev else 300)
    if ev:
        assert (r["reason"]=="budget" and n==768) or r["reason"]=="done"
    trace=[json.loads(line) for line in (p/"trace.jsonl").read_text().splitlines()]
    assert len(trace)==n+2 and trace[0]["kind"]=="reset" and trace[-1]["kind"]=="drain"
    assert trace[-1]["success"]==r["terminal_success"]
    assert trace[0]["physical_sha"]==r["initial"] and trace[-1]["physical_sha"]==r["drained"]
    assert math.isclose(math.fsum(z["reward"] for z in trace),r["episode_return"],abs_tol=1e-6)
    assert math.isclose(math.fsum(z["parts"].get("potential",0) for z in trace),
                        trace[-1]["phi"]-trace[0]["phi"],abs_tol=1e-6)
    for key in ("lift","hold","terminal","failure","touch"):
        assert sum(key in z["parts"] for z in trace)<=1
    with np.load(p/"motion.npz",allow_pickle=False) as data:
        u=data["u"]
        assert np.isfinite(u).all()
        if n:
            assert u.shape==(n,14) and data["base"].shape==data["executed"].shape==(n,5,20)
            assert np.max(np.abs(u))<=1.
            if r["arm"]=="Base":
                assert (u==0).all() and np.array_equal(data["base"],data["executed"])
    lower=[]
    for k,z in enumerate(trace[:-2]):
        if z["hold_complete"]:
            if (not z["safe"] or z["return_with_ball"] or z["rough_placement"] or z["late_placement"]
                    or z["early_placement"] or z["success"]):
                break
            lower.append(u[k])
    norm=[None]*3
    if lower:
        a=np.array(lower,dtype=float).reshape(-1,7)
        norm=[float(np.median(x)) for x in (30*np.linalg.norm(a[:,:3],axis=1),
              math.degrees(.15)*np.linalg.norm(a[:,3:6],axis=1),.05*np.abs(a[:,6]))]
    r.update(lower_chunks=len(lower),lower_pos_mm=norm[0],lower_rot_deg=norm[1],lower_grip=norm[2])
    return {k:r[k] for k in META+COLS}


def paired_motion(run,r,s):
    assert r["seed"]==s["seed"] and r["initial"]==s["initial"]
    out = dict(first_grid_equal=r["first_grid"]==s["first_grid"],
               initial_images_equal=r["initial_images"]==s["initial_images"])
    with (np.load(run/"episodes"/r["id"]/"motion.npz") as a,
          np.load(run/"episodes"/s["id"]/"motion.npz") as b):
        n=min(r["chunks"],s["chunks"])
        for key in ("base","u","executed"):
            axes=tuple(range(1,a[key].ndim))
            changed=np.flatnonzero(np.any(a[key][:n]!=b[key][:n],axis=axes)) if n else ()
            out[key+"_first_difference"]=int(changed[0]+1) if len(changed) else None
            out[key+"_equal"]=not len(changed) and r["chunks"]==s["chunks"]
    out["physical_end_equal"]=r["drained"]==s["drained"]
    return out

def training(run,cfg,gate,out,smoke_only):
    all_rows, updates, matches, epochs,checkpoints=[],[],[],[],[]
    for stage,plan in [("smoke",[cfg["smoke"]])]+([] if smoke_only else [("train",cfg["training"])]):
        init=read(run/"receipts"/f"update-{stage}-both-00.json")
        state=init["weights"]
        assert init["design"]==gate["preflight"]["controls"]
        assert init["config"]==gate["config"]
        for i,seeds in enumerate(plan,1):
            pair=read(run/"pairs"/f"{stage}-{i:02d}.json")
            assert seeds==pair["seeds"] and len(set(seeds))==12 and all(20<=s<60 for s in seeds)
            episodes={}
            for a in "CS":
                item=pair["results"][a]
                rec=read(run/"receipts"/f"update-{stage}-{a}-{i:02d}.json")
                m=rec["metrics"]
                assert m==item["metrics"] and rec["previous"]==state[a]
                assert m["arm"]==a and m["iteration"]==i and m["optimizer_steps"]>0
                assert abs(m["ratio_first"]-1)<=1.e-5 and m["advantage_variance"]>0
                assert m["all_finite"] and not m["oom"]
                assert rec["sha"]==cfg["sha"] and rec["ids"]==item["episodes"]
                rows=[read(run/"receipts"/(label+".json")) for label in rec["ids"]]
                assert [r["seed"] for r in rows]==seeds
                assert all(r["model_sha"]==state[a]["model_sha"] and r["arm"]==a
                           and r["sha"]==cfg["sha"] and r["iteration"]==i for r in rows)
                assert sum(r["chunks"] for r in rows)==m["n"]
                episodes[a]=rows
                audited=[audit_episode(run,r) for r in rows]
                all_rows.extend([dict(stage=stage,**r) for r in audited])
                state[a]=rec["weight"]
                path=run/"weights"/state[a]["model"]
                assert digest(path)==state[a]["model_sha"]
                assert digest(path.with_name("opt-"+path.name))==rec["optimizer_sha256"]
                checkpoints.append(dict(stage=stage,iteration=i,arm=a,**state[a],optimizer_sha=rec["optimizer_sha256"]))
                update = {k:v for k,v in m.items() if k!="epoch_stats"}
                update.update(stage=stage,sha=cfg["sha"],episode_return=statistics.mean(r["episode_return"] for r in rows),
                              peak_worker=item["peak_worker"],pair_seconds=pair["end"]-pair["start"],
                              worker_seconds=sum(r["seconds"] for r in rows),model_sha=state[a]["model_sha"],
                              **{k:sum(r[k] for r in rows) for k in BOOL})
                updates.append(update)
                epochs.extend([dict(stage=stage,arm=a,iteration=i,**e) for e in m["epoch_stats"]])
            for c,s in zip(episodes["C"],episodes["S"],strict=True):
                assert c["noise_seed"]==s["noise_seed"] and c["initial"]==s["initial"]
                assert c["slot"]==s["slot"]
                if i==1:
                    matches.append(dict(stage=stage,seed=c["seed"],**paired_motion(run,c,s)))
    save(out/"training.csv",[r for r in updates if r["stage"]==("smoke" if smoke_only else "train")])
    save(out/"epochs.csv",epochs)
    save(out/"train-episodes.csv",all_rows)
    save(out/"checkpoints.csv",checkpoints)
    save(out/"initial-pairing.csv",matches)
    return state


def evaluate(run,cfg,state,out):
    assert state==read(run/"training-complete.json")["weights"]
    done=read(run/"eval-complete.json")
    raw=[read(run/"receipts"/(label+".json")) for label in done["episodes"]]
    assert done["sha"]==cfg["sha"] and len(raw)==60
    idx={}
    for r in raw:
        k,a = r["seed"],r["arm"]
        assert r["sha"]==cfg["sha"] and r["iteration"]==40 and r["stage"]=="eval"
        assert r["model_sha"]==(None if a=="Base" else state["S" if a=="Static" else a]["model_sha"])
        assert (a,k) not in idx
        idx[a,k]=r
    audited=[audit_episode(run,r) for r in sorted(raw,key=lambda row:(row["seed"],row["arm"]))]
    save(out/"eval-episodes.csv",audited)
    summary,paired,contrasts,static=[],[],[],[]
    for split,seeds,arms in (("primary",range(10),["Base","C","S","Static"]),
                             ("blind",range(10,20),["C","S"])):
        for a in arms:
            summary.append(summarize(a,[idx[a,k] for k in seeds],split))
        compare=[("S","C")]
        if split=="primary":
            compare.extend([("S","Base"),("C","Base"),("S","Static")])
        for a,ref in compare:
            contrasts.extend(contrast(split,idx,a,ref,seeds))
        for k in seeds:
            row=dict(split=split,seed=k)
            assert len({idx[a,k]["initial"] for a in arms})==1
            for a in ("Base","C","S","Static"):
                for field in ("id","chunks","reason",*COLS):
                    row[a+"_"+field]=idx.get((a,k),{}).get(field)
            row["same_initial_images"]=all(idx[a,k]["initial_images"]==idx["C",k]["initial_images"] for a in arms)
            paired.append(row)
            if k<10:
                x=paired_motion(run,idx["S",k],idx["Static",k])
                static.append(dict(seed=k,**x,**{key:value for key,value in row.items()
                                               if key.startswith(("S_","Static_"))}))
    save(out/"summary.csv",summary)
    save(out/"eval-pairs.csv",paired)
    save(out/"contrasts.csv",contrasts)
    save(out/"counterfactual-v16.csv",static)


def main():
    sha,tag,name,mode=sys.argv[1:]
    assert mode in ("smoke","full")
    room()
    assert Path.cwd()==RT and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert ROOT.parent==P and ROOT.resolve()==ROOT and sys.flags.isolated
    git=["git","--no-optional-locks","-C",ROOT]
    assert subprocess.check_output(git+["rev-parse","HEAD"],text=True).strip()==sha
    assert not subprocess.check_output(git+["status","--porcelain"])
    run=owned(P/tag)
    cfg=read(run/"design.json")
    gate=read(run/"gate0.json")
    assert cfg["sha"]==gate["sha"] and gate["pass_all"]
    out=owned(P/name)
    out.mkdir()
    write(out/"gate0.json",gate)
    write(out/"design.json",cfg)
    state=training(run,cfg,gate,out,mode=="smoke")
    if mode=="full":
        verified=read(run/"complete.json")
        assert verified["backbone_after"]==gate["preflight"]["weights"]
        assert verified["sha"]==cfg["sha"] and all(v==0 for v in verified["exits"].values())
        assert state==verified["weights"]
        evaluate(run,cfg,state,out)
        write(out/"complete.json",verified)
    hashes={p.name:digest(p) for p in sorted(out.iterdir())}
    write(out/"audit.json",dict(study_sha=cfg["sha"],audit_sha=sha,mode=mode,files=hashes))
    print("VERIFIED",mode,len(hashes),out)


if __name__=="__main__":
    main()
