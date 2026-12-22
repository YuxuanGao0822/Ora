"""Independent check of the frozen feature bank and of historical behavior.

frozen uses locked GPU 1 and the exact PEFT wrapper, with adapters disabled.
history is CPU-only and compares completed held-out Base trials to 03.
"""
from pathlib import Path
import csv
import json
import os
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from experiment import check, guard, gpu_lock, P, TRAY, read, put, sha
from reprobe import (reference, checked, F7, SEVEN, THREE, REV, PIN,
                     setup_cache, replay_episode, plans)

OUT = P/"deliver/evidence/gdn-branch-rl"


def frozen(version):
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="1"
    gpu_lock()
    old, index = reference()
    root = P/"parity"
    root.mkdir()
    setup_cache(root)
    import numpy as np
    import torch
    import ora_features as of
    from policy import Policy
    of.P = SEVEN
    episodes, sources = plans(index["samples"])
    ref = np.load(checked(F7/"A1_l28_last.npy",old["features"]["A1_l28_last.npy"]),
                  allow_pickle=False)
    assert ref.shape[0]==100
    records = {}
    data = np.empty_like(ref)
    worker = Policy()
    start = time.monotonic()
    try:
        worker.switch(None,None)
        with torch.inference_mode():
            for plan in episodes:
                guard()
                seed = plan[0]
                rows = replay_episode(worker, "Base", plan)
                positions = [i for i,x in enumerate(index["samples"]) if x["seed"]==seed]
                assert len(positions)==len(rows)==10
                a = np.stack([rows[index["samples"][i]["row"]] for i in positions])
                assert a.dtype==ref.dtype and np.isfinite(a).all()
                data[positions] = a
                b = ref[positions]
                records[seed] = dict(equal_rows=int(np.all(a==b,axis=1).sum()),
                    changed_elements=int((a!=b).sum()), max_abs=float(np.abs(a.astype(float)-b).max()))
                print("BASE_CHECK",seed,records[seed],round(time.monotonic()-start,1),flush=True)
        assert set(records)==set(range(10))
        with (root/"Base_l28_last.npy").open("xb") as f:
            np.save(f,data,allow_pickle=False)
        meta=dict(sha=version, source=PIN, revision=REV, adapter=None, samples=100,
                  trajectory_frames=sum(s["frames"] for s in sources),
                  identical_bytes=ref.tobytes()==data.tobytes(), old_sha256=old["features"]["A1_l28_last.npy"],
                  new_sha256=sha(root/"Base_l28_last.npy"), elapsed=time.monotonic()-start, by_seed=records)
        put(OUT/"frozen-parity.json",meta)
        print("FROZEN_PARITY",meta["identical_bytes"],flush=True)
    finally:
        worker.close()


def compare(batch):
    from gate import lines
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and batch.isalnum()
    out = []
    for row in sorted((P/"queue"/batch).glob("job-*.json")):
        job = read(row)
        if job["arm"]!="Base" or job["task"]!=TRAY:
            continue
        guard()
        seed = job["seed"]
        ctl=read(THREE/"control"/f"base-{TRAY}-{seed}.json")
        folder=Path(ctl["path"])
        assert folder.is_relative_to(THREE/"attempts") and folder.resolve()==folder
        a = read(folder/"summary.json")
        opening = read(folder/"opening_input.json")
        for name in ("episode_trace.jsonl","policy_text.jsonl"):
            checked(folder/name,ctl["files"][name])
        with (folder/"episode_trace.jsonl").open() as f:
            archive = [r["action_tokens"] for r in map(json.loads,f) if r["turn_type"]=="action"]
        with (folder/"policy_text.jsonl").open() as f:
            original = json.loads(next(f))["token_ids"]
        d=P/"episodes"/job["id"]
        b=read(P/"done"/(job["id"]+".json"))
        loaded=read(d/"loaded.json")
        assert a["base_revision"]==REV and a["seed"]==b["seed"]==seed
        assert b==read(d/"summary.json") and b["adapter_sha256"] is None
        assert not loaded["enabled"] and loaded["prefix_turns"]==0
        assert opening["effective_seed"]==loaded["effective_seed"]
        turns=lines(d/"turns.jsonl")
        current=[r["returned_ids"] for r in turns if r["kind"]=="action"]
        assert len(archive)==a["chunks"] and len(current)==b["chunks"]
        first = next((i for i,(x,y) in enumerate(zip(archive,current)) if x!=y),None)
        if first is None and len(current)!=len(archive):
            first = min(len(current),len(archive))
        out.append(dict(seed=seed,id=job["id"],effective_seed=loaded["effective_seed"],
                        old_success=a["success"],current_success=b["terminal_success"],
                        current_hold=b["hold_complete"],opening_ids_equal=original==turns[0]["returned_ids"],
                        old_chunks=len(archive),current_chunks=len(current),first_fsq_diff_zero_based=first,
                        old_summary=sha(folder/"summary.json"),current_summary=sha(d/"summary.json")))
    assert sorted(r["seed"] for r in out)==list(range(10))
    with (OUT/"historical-base.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(sorted(out,key=lambda r:r["seed"]))
    print("BASE_HISTORY",len(out))


if __name__=="__main__":
    check(sys.argv[1])
    if sys.argv[2]=="frozen":
        frozen(sys.argv[1])
    else:
        assert sys.argv[2]=="history"
        compare(sys.argv[3])
