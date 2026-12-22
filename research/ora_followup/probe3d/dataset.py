"""Build probes only from original, byte-audited three-camera observations."""
from pathlib import Path
import csv, gzip, hashlib, json, os, shutil, subprocess, sys, time
from collections import Counter

import numpy as np
RT=Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P=RT/"followup-06-3d-probe"
D=RT/"followup-03-deep-audit"
R=P/"src"
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(R)]
from labels import labels
TASKS=dict(bar="reasoning_pnp_c_build_target_length",cube="reasoning_pnp_a_rotate_90",
           tray="ball_tray_balancing",mug="hang_mug_on_mug_rack")


def room():
    assert time.time()<int(os.environ["PROBE_DEADLINE"]) and shutil.disk_usage(P).free>=200<<30


def dump(p,o):
    with p.open("x") as f:
        print(json.dumps(o,allow_nan=False),file=f)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def geometry():
    import mujoco as mj
    from abc_sim.task_eval.mug_hanging_geometry import measure_rack_pegs, measure_handle_aperture
    xml=RT/"sim-v1/abc-rigor/abc_sim/models/yam_mug_tree_scene.xml"
    model=mj.MjModel.from_xml_path(str(xml))
    data=mj.MjData(model)
    mj.mj_forward(model,data)
    rack=model.body("mug_tree").id
    # Identify outer ends in the rack's horizontal plane.
    T=data.xmat[rack].reshape(3,3)
    tips,pegs=[],[]
    for peg in measure_rack_pegs(model,data,rack):
        radius=np.linalg.norm((peg.endpoints@T.T)[:,:2],axis=1)
        assert abs(radius[0]-radius[1])>.01
        tips.append(peg.endpoints[radius.argmax()].tolist())
        pegs.append(peg.endpoints.tolist())
    centers={}
    for name in ("mug_1","mug_2","mug_3"):
        h=measure_handle_aperture(model,data,model.body(name).id)
        yz=h.origin+np.argwhere(h.opening)[:,::-1].mean(0)*h.resolution
        centers[name]=[float(h.x_faces.mean()),*yz.tolist()]
    return dict(peg_tips=tips,handle_center=centers,endpoints=pegs,xml_sha256=digest(xml))


def sample(rows):
    """Cover time, phase, contact and pose changes. No outcome/score stratification."""
    n=min(len(rows),36)
    assert n>=30,len(rows)
    states=np.array([r["state"] for r in rows]).reshape(-1,2,10)
    xyz=states[:,:,:3]*1000
    pose=np.concatenate((xyz,states[:,:,3:9]*45,states[:,:,9:]*45),2).reshape(len(rows),-1)
    delta=np.linalg.norm(pose[:,None]-pose[None,:],axis=2)
    index=np.array([r["chunk"] for r in rows])
    distance=delta.clip(0,180)+np.abs(index[:,None]-index[None,:])*100/(1+index.max())
    selected=[0]
    phases=Counter([rows[0]["phase"]])
    while len(selected)<n:
        novelty=distance[:,selected].min(1)
        distinct=delta[:,selected].min(1)
        weights=np.array([(1+2.5/(1+phases[r["phase"]]))*
                  (2 if r["phase"]=="pre_release" else 1) for r in rows])
        score=(novelty+.01)*weights*np.where(distinct<1,.025,1.)
        score[selected]=-1.
        k=int(score.argmax())
        selected.append(k)
        phases[rows[k]["phase"]]+=1
    keep=[rows[i] for i in sorted(selected)]
    return keep, int((np.linalg.norm(np.diff(pose[sorted(selected)],axis=0),axis=1)<1).sum())


def episode(task,seed,extra):
    control=D/"control"/f"base-{TASKS[task]}-{seed}.json"
    ref=json.loads(control.read_bytes())
    assert ref["job"]==["base",TASKS[task],seed] and not ref["privileged"] and not ref["changed"] and ref["eligible"]
    ep=Path(ref["path"])
    assert ep.resolve(strict=True)==ep and ep.is_relative_to(D/"attempts")
    for name in ("summary.json","episode_trace.jsonl","physics_trace.jsonl.gz","captures_public.jsonl",
                 "captures.jsonl","plans.jsonl","policy_text.jsonl"):
        assert digest(ep/name)==ref["files"][name],name
    summary=json.loads((ep/"summary.json").read_bytes())
    assert summary["status"]=="complete" and not summary["prompt_updates"] and summary["seed"]==seed
    trace=[json.loads(x) for x in (ep/"episode_trace.jsonl").read_bytes().splitlines()]
    cap={r["chunk_idx"]:r for r in trace if r["turn_type"]=="capture" and r["phase"] in ("initial","start")}
    public={r["chunk"]:r for r in map(json.loads,(ep/"captures_public.jsonl").read_bytes().splitlines())}
    obs={r["chunk"]:r for r in map(json.loads,(ep/"captures.jsonl").read_bytes().splitlines())}
    assert sorted(cap)==sorted(public)==sorted(obs)==list(range(len(cap)))
    keys={r["frame_id"]:r for r in trace if r["turn_type"]=="keyframe"}
    phys={}
    with gzip.open(ep/"physics_trace.jsonl.gz","rb") as f:
        for raw in f:
            if b'"phase":"initial"' in raw or b'"phase":"chunk_end"' in raw:
                row=json.loads(raw)
                k=0 if row["phase"]=="initial" else row["meta"]["chunk"]
                assert k==len(phys)
                phys[k]=row
    assert len(phys)==1+summary["chunks"]
    meta=dict(phys[0]["meta"],**extra)
    if task=="bar":
        meta["lane_start_xyz"]=next(r["geometry"]["lane_start_xyz"] for r in trace
                        if r["turn_type"]=="geometry" and r["phase"]=="initial")
    assert meta["seed"]==seed and meta["task"]==TASKS[task]
    rows,seen=[],set()
    dup=badshift=total=stored=prevshift=0
    err=0
    for k,c in cap.items():
        fid=c["frame_id"]
        s=public[k]["state20"]
        hashes=public[k]["rgb_sha256"]
        assert s==c["state20"] and len(s)==20
        assert hashes==obs[k]["rgb_sha256"]==c["rgb_sha256"] and len(hashes)==3
        t=max(0,k-1)
        f=phys[t]
        delta=float(np.max(np.abs(np.array(f["q14"])-c["q14"])))
        err=max(err,delta)
        assert delta<2e-6,(task,seed,k,t,delta)
        if k>0:
            total+=1
            badshift+=int(not np.array_equal(c["q14"],phys[k]["q14"]))
            prevshift+=int(t>0 and not np.array_equal(c["q14"],phys[t-1]["q14"]))
        if fid not in keys:
            continue
        stored+=1
        paths=[f"frames/{fid}-{side}.jpg" for side in ("top","left","right")]
        assert paths==keys[fid]["images"]
        for rel,sha in zip(paths,hashes,strict=True):
            assert (ep/rel).resolve(strict=True)==ep/rel and digest(ep/rel)==sha==ref["files"][rel],(rel,sha)
        if tuple(hashes) in seen:
            dup+=1
            continue
        seen.add(tuple(hashes))
        y=labels(task,f,meta,obs[k]["metrics"],summary)
        rows.append(dict(task=task,seed=seed,chunk=k,frame_id=fid,physical_chunk=t,tick=f["tick"],
                 sim_s=f["sim_s"],episode=str(ep),state=s,images=[str(ep/v) for v in paths],
                 rgb_sha256=hashes,prompt=summary["prompt"],labels=y,phase=y["phase"],active=y["active"]))
    chosen,still=sample(rows)
    prefix=0
    while prefix in cap and cap[prefix]["frame_id"] in keys:
        prefix+=1
    info=dict(task=task,seed=seed,observations=len(cap),terminal_excluded=len(keys)-stored,
              available=stored,unique=len(rows),duplicates=dup,prefix=prefix,selected=len(chosen),
              adjacent_small_motion=still,q14_max=err,wrong_future_mismatch=badshift,wrong_future_total=total,
              wrong_past_mismatch=prevshift,sha256_control=digest(control),chunks=summary["chunks"],
              verified_triplets=stored,source=str(ep),phases=dict(Counter(r["phase"] for r in chosen)))
    if task=="mug":
        info["thread_label_mismatch"]=sum(not r["labels"]["capture_mug_threaded_matches"] for r in rows)
    return info,chosen


def main(sha,*tasks):
    assert Path.cwd()==RT and os.geteuid() and sys.flags.isolated and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert subprocess.check_output(["git","-C",R,"rev-parse","HEAD"],text=True).strip()==sha
    assert HERE.parents[2]==R and Path(sys.prefix).resolve()==RT/"sim-v1/station"
    out=P/"data"
    out.mkdir(exist_ok=True)
    os.chdir(P)
    for task in tasks:
        room()
        extra=geometry() if task=="mug" else {}
        report=[]
        all_rows=[]
        for seed in range(10):
            room()
            info,selected=episode(task,seed,extra)
            print("SEED",task,seed,info["available"],len(selected),info["phases"],info["q14_max"],flush=True)
            report.append(info)
            all_rows.extend(selected)
        path=out/f"{task}.jsonl"
        with path.open("x") as f:
            for r in all_rows:
                print(json.dumps(r,allow_nan=False),file=f)
        dump(out/f"{task}.json",dict(sha=sha,rows=len(all_rows),source=report,
                                    geometry=extra,sha256=digest(path)))
        print("DATA",task,len(all_rows),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
