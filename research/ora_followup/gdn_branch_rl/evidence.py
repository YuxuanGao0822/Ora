"""Publish only small aggregate receipts. Never publish image or tensor contents."""
import csv
import json
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from experiment import check, read, put, sha, P, TRAY, guard, START
from gate import collect_receipts, lines, checked


def csvout(path, data):
    guard()
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def prefixes(out):
    seen, snaps, errors = collect_receipts()
    assert not errors and seen == set(range(20,44))
    records, verified = [], []
    for marker in sorted((P/"done").glob("*.json")):
        guard()
        m = read(marker)
        if m["mode"]!="collect":
            continue
        folder = P/"episodes"/m["id"]
        hashes = read(folder/"shas.json")
        for key,digest in hashes.items():
            checked(folder/key,digest)
        assert m == read(folder/"summary.json")
        assert m["seed"] in seen and m["task"]==TRAY
        inp = read(folder/"loaded.json")
        assert inp["effective_seed"]==0 and inp["prefix_turns"]==0 and not inp["enabled"]
        frames = lines(folder/"physical.jsonl")
        live = [o["live"] for o in frames if "live" in o]
        assert len(live)==m["chunks"]
        assert not any(r["eligible"] for r in live[:-1])
        all_frames = live+[m["final"]]
        first = lambda key: next((r["chunk"] for r in all_frames if r[key]),None)
        n = m["seed"]
        if m["saved"]:
            s = snaps[n]["ref"]
            assert live[-1]==s["metrics"]
            verified.append(dict(seed=n,id=m["id"],chunk=s["chunk"],completed=s["completed"],
                     hold_s=s["metrics"]["air_s"],camera_hold_s=s["observed"]["air_s"],
                     tilt_deg=s["metrics"]["tilt"],handle_dz_mm=s["metrics"]["dz"],
                     tray_lift_mm=s["metrics"]["z"]*1000,restore_max_abs=s["restore_max_abs"],
                     compared_continuation=s["resume_test"],physics_sha256=s["physics_sha"],
                     policy_sha256=s["sha256"],policy_signature=s["policy_signature"],
                     state_signature=s["signature"]))
        records.append(dict(seed=n, gpu=m["gpu"],id=m["id"],sha=m["sha"],chunks=m["chunks"],
                            turns=m["turns"],reason=m["reason"],seconds=m["seconds"],
                            max_hold_s=max(r["air_s"] for r in all_frames),
                            first_hold=first("hold_complete"),first_eligible=first("eligible"),
                            first_lift=first("lifted"),first_exit=next((r["chunk"] for r in all_frames
                                if r["ball_dropped"] or not r["inside_tray"]),None),
                            verified=n in snaps,ever_two_handles=any(r["both_handles_gripped"] for r in all_frames),
                            raw_manifest=sha(folder/"shas.json")))
    records.sort(key=lambda r:r["seed"])
    csvout(out/"acquisition.csv",records)
    if verified:
        csvout(out/"snapshots.csv",sorted(verified,key=lambda r:r["seed"]))
    summary = dict(start=START, n=len(records), seeds=sorted(snaps), n_snapshots=len(snaps),
                   hold_complete=sum(r["first_hold"] is not None for r in records),
                   chunks=sum(r["chunks"] for r in records), turns=sum(r["turns"] for r in records),
                   no_lift=sum(r["first_lift"] is None for r in records),
                   no_two_handles=sum(not r["ever_two_handles"] for r in records),
                   rejected_first_exit=sum(r["first_exit"] is not None and not r["verified"] for r in records),
                   near=[r["seed"] for r in records if 8<=r["max_hold_s"]<10],
                   continuation=[r["seed"] for r in verified if r["compared_continuation"]],
                   snapshot_gate=len(snaps)>=8 and any(r["compared_continuation"] for r in verified))
    put(out/"acquisition.json",summary)
    print("PREFIXES",summary)


def scan(out,tag):
    root = P/"gate"/tag
    gate = read(root/"gate.json")
    assert gate["launch_check"] and len(gate["episodes"])==40
    rows = []
    for ep in gate["episodes"]:
        m = read(P/"done"/(ep["id"]+".json"))
        fields = {k:v for k,v in ep.items() if k not in ("path","channels","trials")}
        rows.append(dict(**fields,**ep["channels"],gpu=m["gpu"],seconds=m["seconds"],restore_s=m["reset_s"],
                         **{"reward_"+k:v for k,v in m["parts"].items()},repeat=m["repeated_chunk_rate"]))
    csvout(out/"branches.csv",rows)
    csvout(out/"routes.csv",[dict(id=r["id"],seed=r["seed"],**event)
                              for r in gate["episodes"] for event in r["trials"]])
    print("BRANCHES",len(rows),"chunks",sum(r["chunks"] for r in rows),
          "means",statistics.mean(r["seconds"] for r in rows),statistics.mean(r["restore_s"] for r in rows))


if __name__=="__main__":
    check(sys.argv[1])
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    out = P/"deliver/evidence/gdn-branch-rl"
    out.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)==2:
        prefixes(out)
    else:
        scan(out,sys.argv[2])
