"""Secondary within-episode check using existing cross-fitted scores, without refitting."""
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ora_features import P, room, LAYERS


def main():
    assert __debug__ and os.geteuid() and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    room()
    root = P/"stats/bar_history"
    pred = root/"predictions.csv"
    with pred.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==json.loads(
            (root/"manifest.json").read_text())["csv_sha256"]["predictions.csv"]
    history = json.loads((P/"features/bar/history.json").read_text())
    num = {(s["seed"],s["chunk"]):s["prior_evictions"] for s in history["samples"]}
    assert len(num)==200 and all(n==k for (_,k),n in num.items())
    halves = np.array([sorted(k for g,k in num if g==seed) for seed in range(10)])
    assert halves.shape==(10,20) and np.all(np.diff(halves,axis=1)>0)
    index = {(g,int(k)):j for g,row in enumerate(halves) for j,k in enumerate(row)}
    errors = defaultdict(lambda:np.full((10,20),np.nan))
    with pred.open() as f:
        for r in csv.DictReader(f):
            name = r["label"]
            if name not in ("bar_yaw_sincos","bar_lane_offset_3d"):
                continue
            i = int(r["seed"])
            j = index[i,int(r["chunk"])]
            if name=="bar_yaw_sincos":
                def theta(tag):
                    return np.rad2deg(np.arctan2(float(r[tag+"_0"]),float(r[tag+"_1"])))/2.
                e = abs((theta("y")-theta("pred")+90.)%180.-90.)
            else:
                e = np.linalg.norm([float(r["y_"+str(k)])-float(r["pred_"+str(k)]) for k in range(3)])
            out = errors[r["probe"],name,r["arm"]]
            assert np.isnan(out[i,j])
            out[i,j] = e
    records = []
    for label in ("bar_yaw_sincos","bar_lane_offset_3d"):
        for probe in ("linear","mlp"):
            for layer in LAYERS:
                masks = {"early":slice(0,10),"late":slice(10,20)}
                values = {}
                for suffix in ("last","promptless","history"):
                    err = errors[probe,label,f"l{layer}_{suffix}"]
                    assert np.isfinite(err).all()
                    for half,s in masks.items():
                        values[suffix,half] = err[:,s].mean(1)
                for ref in ("promptless","last"):
                    earlier = values[ref,"early"] - values["history","early"]
                    later = values[ref,"late"] - values["history","late"]
                    diff = later-earlier
                    records.append(dict(label=label,probe=probe,layer=layer,ref=ref,
                                        early_median_k=np.median(halves[:,:10]),late_median_k=np.median(halves[:,10:]),
                                        early_ref=values[ref,"early"].mean(),late_ref=values[ref,"late"].mean(),
                                        early_history=values["history","early"].mean(),late_history=values["history","late"].mean(),
                                        early_gain=earlier.mean(),late_gain=later.mean(),
                                        late_minus_early=diff.mean(),diff_sd=diff.std(ddof=1),n_larger=int((diff>0).sum()),
                                        **{f"change_seed_{i}":d for i,d in enumerate(diff)}))
    dest = P/("trajectory-"+str(time.time_ns())+".csv")
    with dest.open("x") as f:
        w = csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    print("TRAJECTORY",dest)


if __name__=="__main__":
    main()
