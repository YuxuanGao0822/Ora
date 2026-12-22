"""Descriptive, post-hoc sanity checks on fixed OOF predictions; no fitting."""
import csv
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ora_features import P, room

ARMS = ("mean","prop","vit","vit_global","l8_grid","l16_grid","l28_grid",
        "l8_last","l16_last","l28_last","vggt3","vggt1","vggt_best","fusion")
TARGETS = {"bar":{"bar_yaw_sincos":2},
           "tray":{"ball_tray_offset_2d":2,"tray_dz_mm":1},
           "cube":{"cube_slot_offset_3d":2,"cube_nearest_offset_3d":2},
           "mug":{"mug_peg_rel_3d":3}}


def calculate(task, raw, stats):
    meta = json.loads((stats/"manifest.json").read_bytes())
    assert hashlib.sha256(raw).hexdigest()==meta["raw_sha256"]
    rows = [json.loads(s) for s in raw.splitlines()]
    assert len(rows)==360 and len({(r["seed"],r["chunk"]) for r in rows})==360
    scopes = {"all":np.ones(len(rows),dtype=bool),
              "held":np.array([r["labels"]["held"] for r in rows])}
    if task=="tray":
        scopes["inside"] = np.array([r["labels"]["ball_inside"] for r in rows])
        scopes["inside_held"] = scopes["inside"] & scopes["held"]
    if task in ("cube","mug"):
        scopes["pre_release"] = np.array([r["phase"]=="pre_release" for r in rows])
    if task=="cube":
        scopes["margin_4mm"] = np.array([abs(r["labels"]["cube_signed_margin_mm"])<=4 for r in rows])
        scopes["pre_release_margin_4mm"] = scopes["pre_release"] & scopes["margin_4mm"]
    path = stats/"predictions.csv"
    with path.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==meta["csv_sha256"][path.name]
    estimates = defaultdict(dict)
    with path.open() as f:
        for item in csv.DictReader(f):
            name = item["label"]
            if name not in TARGETS[task] or item["arm"] not in ARMS:
                continue
            i = int(item["frame"])
            ref = rows[i]
            assert int(item["seed"])==ref["seed"] and int(item["chunk"])==ref["chunk"]
            output = estimates[name,item["arm"],item["probe"]]
            assert i not in output
            output[i] = [float(item[f"pred_{j}"]) for j in range(TARGETS[task][name])]
    seeds = np.array([r["seed"] for r in rows])
    for name,width in TARGETS[task].items():
        y = np.array([r["labels"][name] for r in rows]).reshape(len(rows),-1)[:,:width]
        if task=="bar":
            angle = lambda x: np.rad2deg(np.arctan2(x[:,0],x[:,1]))/2.
            baseline = np.array([[0.,-1.]]*len(rows))
            def error(x):
                return np.abs((angle(x)-angle(y)+90.)%180.-90.)
            fixed = "perpendicular"
        else:
            baseline = np.zeros_like(y)
            def error(x):
                return np.linalg.norm(x-y,axis=1)
            fixed = "zero"
        prior = error(baseline)
        for arm,probe in [(fixed,"fixed")]+[(a,p) for a in ARMS for p in ("linear","mlp")]:
            if probe=="fixed":
                score = prior
            else:
                z = estimates[name,arm,probe]
                x = np.array([z[i] for i in range(len(rows))])
                assert x.shape==y.shape and np.isfinite(x).all()
                score = error(x)
            for scope,mask in scopes.items():
                groups = np.unique(seeds[mask])
                means = np.array([score[mask&(seeds==g)].mean() for g in groups])
                priors = np.array([prior[mask&(seeds==g)].mean() for g in groups])
                assert len(means)
                yield dict(task=task,scope=scope,label=name,metric="axial_deg" if task=="bar" else
                           "xy_mm" if task in ("cube","tray") and width==2 else "mae_mm" if width==1 else "xyz_mm",
                           probe=probe,arm=arm,n_seeds=len(means),n_frames=int(mask.sum()),mean=means.mean(),
                           sd=means.std(ddof=1) if len(means)>1 else None,median=np.median(score[mask]),
                           fixed=fixed,fixed_mean=priors.mean(),gain_vs_fixed=(priors-means).mean(),
                           wins=int((means<priors).sum()),n_le4mm=int((score[mask]<=4).sum()) if task=="cube" else None)


def main():
    room()
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.geteuid()
    dest = P/("anchors-"+str(time.time_ns())+".csv")
    with dest.open("x") as f:
        w = None
        for t in TARGETS:
            room()
            for r in calculate(t,(P/"data"/(t+".jsonl")).read_bytes(),P/"stats"/t):
                if w is None:
                    w = csv.DictWriter(f,fieldnames=r)
                    w.writeheader()
                w.writerow(r)
    print("ANCHORS",dest)


if __name__=="__main__":
    main()
