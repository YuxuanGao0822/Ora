"""Descriptive subgroups of stored predictions. No refitting or forward passes."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np


P = Path("/data1/workspace/gaoyuxuan2/ora-runtime/followup-07-memory-ablation")
Q = P.parent/"followup-06-3d-probe"


def guard():
    assert __debug__ and os.geteuid() and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    if time.time() >= float(os.environ["PROBE_DEADLINE"]) or shutil.disk_usage(P).free < 200 << 30:
        raise RuntimeError("Time or storage limit")


def verified(path, checksum):
    assert path.resolve(strict=True) == path
    assert hashlib.sha256(path.read_bytes()).hexdigest() == checksum
    return path


def rows(root, files, name):
    with verified(root/name, files[name]).open(newline="") as f:
        return list(csv.DictReader(f))


def analyze(task):
    guard()
    root = P/"stats"/task
    meta = json.loads((root/"manifest.json").read_bytes())
    files = meta["files"]
    archive = verified(Q/"data"/(task+".jsonl"), meta["source_sha256"])
    data = [json.loads(line) for line in archive.read_bytes().splitlines()]
    samples = rows(root, files, "samples.csv")
    selected = [data[int(r["row"])] for r in samples]
    assert len(samples) == {"bar": 200, "tray": 100}[task]
    for item, r in zip(selected, samples, strict=True):
        assert (item["seed"], item["chunk"]) == (int(r["seed"]), int(r["chunk"]))
    seed = np.array([r["seed"] for r in selected])
    groups = {"all": np.ones(len(seed), dtype=bool)}
    if task == "bar":
        route = P/"stats/bar_routes"
        hashes = json.loads((route/"manifest.json").read_bytes())["sha256_outputs"]
        paired = [r for r in rows(route, hashes, "pairs.csv")
                  if r["layer"] == "final" and r["arm"] == "A4"]
        mapped = {(r["seed"], r["chunk"], r["row"]): r for r in paired}
        assert len(paired) == len(mapped) == len(samples)
        assert all(r["ref_class"] == "action" for r in paired)
        after = np.array([mapped[r["seed"], r["chunk"], r["row"]]["arm_class"] for r in samples])
        assert set(after) == {"action", "think"}
        groups.update(A4_action=after == "action", A4_think=after == "think")
        # A geometric label also requires choosing a particular bar. Condition
        # on the pre-intervention physical record, not a policy prediction.
        mode = np.array([r["labels"]["active_mode"] for r in selected])
        assert set(mode) <= {"pinch", "two_fingers", "touch", "nearest"}
        groups.update(pinch=mode == "pinch", nearest=mode == "nearest",
                      contact_no_pinch=np.isin(mode, ("two_fingers", "touch")))
        targets = ("bar_lane_offset_3d",)
    else:
        phase = np.array([r["phase"] for r in selected])
        groups.update(no_exit=phase != "fall", exit=phase == "fall")
        targets = ("ball_tray_offset_2d", "tray_tilt_deg", "tray_dz_mm")
    results = []
    means = {(r["label"], r["probe"], r["readout"], r["arm"]): float(r["mean"])
             for r in rows(root, files, "summary.csv") if int(r["layer"]) == 28}
    with np.load(verified(root/"oof.npz", files["oof.npz"]), allow_pickle=False) as scores:
        for label in targets:
            truth = np.array([r["labels"][label] for r in selected], dtype=float).reshape(len(seed), -1)
            for probe in ("linear", "mlp"):
                for read in ("last", "grid"):
                    errs = {}
                    for arm in ("A1", "A3", "A4", "A5"):
                        pred = scores[f"{label}_{probe}_28_{read}_{arm}"]
                        assert pred.shape == truth.shape
                        err = np.linalg.norm(pred-truth, axis=1)
                        assert np.isfinite(err).all()
                        assert abs(err.mean()-means[label, probe, read, arm]) < 1e-8
                        errs[arm] = err
                    for group, mask in groups.items():
                        subset = np.unique(seed[mask])
                        for left, right in (("A1", "A4"), ("A1", "A3"), ("A5", "A3")):
                            diff = errs[left]-errs[right]
                            by_seed = np.array([diff[mask & (seed == s)].mean() for s in subset])
                            results.append(dict(task=task, label=label, probe=probe, layer=28,
                                readout=read, group=group, contrast=left+"-"+right,
                                frames=int(mask.sum()), seeds=len(subset), left_frame_mean=errs[left][mask].mean(),
                                right_frame_mean=errs[right][mask].mean(), delta_frame_mean=diff[mask].mean(),
                                delta_seed_mean=by_seed.mean(), positive_seeds=int((by_seed>0).sum()),
                                seed_ids=" ".join(map(str, subset))))
    guard()
    filename = "bar-objects.csv" if task == "bar" else "tray-support.csv"
    with (root.parent/filename).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print("Within-subset summaries", task, len(results), flush=True)


if __name__ == "__main__":
    analyze(sys.argv[1])
