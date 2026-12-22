"""Match archived observations and discrete prefixes. This module writes no files."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"probe3d"))
import history
import ora_features as of

P=of.RT/"followup-07-memory-ablation"
Q=of.P
assert of.REPO==P/"src"
BAR="d1c386800098e0632a3372e5d416e542ca4640d21deabcadd6d04647168b56a7"


def plans(task):
    meta = history.read(Q/"data"/f"{task}.json")
    raw = (Q/"data"/f"{task}.jsonl").read_bytes()
    assert of.sha256(raw)==meta["sha256"]
    data = [json.loads(t) for t in raw.splitlines()]
    if task=="bar":
        b=(Q/"features/bar/history.json").read_bytes()
        assert of.sha256(b)==BAR
        manifest=json.loads(b)
        assert manifest["input_sha256"]==meta["sha256"] and manifest["revision"]==of.REVISION
    else:
        assert task=="tray"
        manifest=history.read(P/"tray.json")
    samples=manifest["samples"]
    assert len(samples)==len({s["row"] for s in samples})==dict(bar=200,tray=100)[task]
    selected = {s["row"]:s for s in samples}
    info=[]
    for seed in range(10):
        of.room()
        subset = [(j,r) for j,r in enumerate(data) if r["seed"]==seed]
        a = {s["chunk"]:s["row"] for s in samples if s["seed"]==seed}
        m=meta["source"][seed]
        ep=Path(m["source"])
        assert m["seed"]==seed and all(r["episode"]==str(ep) for j,r in subset)
        name=dict(bar="reasoning_pnp_c_build_target_length",tray="ball_tray_balancing")[task]
        ctrl=of.DEEP/"control"/f"base-{name}-{seed}.json"
        assert of.sha256(ctrl.read_bytes())==m["sha256_control"]
        control=history.read(ctrl)
        assert control["eligible"] and not control["changed"] and not control["privileged"]
        for key in ("captures_public.jsonl","episode_trace.jsonl","summary.json","policy_text.jsonl","opening_input.json"):
            if key not in control["files"]:
                assert key=="opening_input.json"
                continue
            assert of.sha256((ep/key).read_bytes())==control["files"][key]
        if task=="bar":
            profile,(prefix,opening,chosen)=history.episode(task,seed,subset,1152,20)
            assert a==chosen and profile==manifest["prefix_profiles"][seed] and len(a)==20
        else:
            prefix,opening=tray_prefix(ep,seed,max(a))
            assert len(a)==10
        for k,j in a.items():
            r=data[j]
            assert (r["chunk"],r["seed"])==(k,seed)
            assert prefix[k]["rgb_sha256"]==r["rgb_sha256"] and prefix[k]["state"]==r["state"]
        info.append((seed,prefix,opening,a))
    print("PREFLIGHT",task,len(samples),sum(len(x[1]) for x in info),"prefix observations",
          sum(len(t["token_ids"]) for _,prefix,_,_ in info for row in prefix for t in row["text"]),"text ids",
          flush=True)
    return info,selected


def tray_prefix(ep,seed,maximum):
    manifest=history.read(ep/"summary.json")
    op=history.read(ep/"opening_input.json")
    assert manifest["base_revision"]==of.REVISION and manifest["task"]=="ball_tray_balancing"
    assert manifest["seed"]==seed and manifest["arm"]=="base" and not manifest.get("prompt_updates")
    assert op["verified"] and not op["privileged"] and not op["prefill"]
    actions={x["chunk_idx"]-1:x for x in history.rows(ep/"episode_trace.jsonl") if x["turn_type"]=="action"}
    texts={}
    for t in history.rows(ep/"policy_text.jsonl"):
        if t["kind"]!="done":
            assert t["generated"] and not t["chat"] and not t["privileged"] and t["session_index"]==0
            texts.setdefault(t["chunk"],[]).append(t)
    prefix=[]
    seq=0
    for row in history.rows(ep/"captures_public.jsonl"):
        k=row["chunk"]
        if k>maximum:
            break
        assert k==len(prefix)
        images=[]
        for side,h in zip(history.SIDES,row["rgb_sha256"],strict=True):
            fn=history.frame_id(k)+"-"+side+".jpg"
            p=ep/"frames"/fn
            if not p.is_file():
                p=P/"render/tray"/str(seed)/fn
            assert p.resolve()==p and of.sha256(p.read_bytes())==h
            images.append(str(p))
        for t in texts.get(k,[]):
            assert t["observation_seq"]==seq
            seq+=1
        assert actions[k]["observation_seq"]==seq
        seq+=1
        prefix.append(dict(chunk=k,seed=seed,images=images,state=row["state20"],rgb_sha256=row["rgb_sha256"],
                           text=texts.get(k,[]),action=actions[k]["action_tokens"]))
    assert len(prefix)==maximum+1
    return prefix,op


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    plans("bar")
    sys.path.insert(0,str(HERE))
    from tray import select
    selected,episodes,checksum=select()
    total=0
    for seed,ep,targets in episodes:
        total+=sum(len(t["token_ids"]) for t in history.rows(ep/"policy_text.jsonl")
                   if t["kind"]!="done" and t["chunk"]<=max(targets))
    print("TRAY_TEXT",total,flush=True)
