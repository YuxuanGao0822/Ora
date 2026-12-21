"""Amax, under run_card. Replay measured joint positions from the four Zero traces.

Use the station encoder MJCF in private MuJoCo data. No stepping, rendering,
IK, model inference, controller invocation, or edits to any trial. Frame errors
are evaluated at the same instantaneous q, never across a moving action block.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import HERE, ROOT, REVISION, ZERO, audit, mark, read, sha, verify_host
from aggregate import csv_file


SIDES = ("left", "right")
STATION = HERE.parents[2] / "serving/sglang/omni_yam/data/mujoco/yam/yam_station_visual.xml"
# The q14 readings and the anchor may use float32. Compare in mm and degrees.
POS_TOL_MM, ANG_TOL_DEG = .002, .001


def physical_plans(file):
    with gzip.open(file, "rb") as stream:
        for line in stream:
            if b'"phase":"plan"' in line:
                row = json.loads(line)
                if row["phase"] == "plan":
                    yield row


def source(job, names):
    h = read(mark(job))
    assert tuple(h["job"]) == job and not h["privileged"] and not h["changed"]
    p = Path(h["path"])
    assert p.resolve().is_relative_to(ROOT / "attempts")
    for name in names:
        assert sha(p/name) == h["files"][name]
    info = dict(job=job, commit=h["commit"], control_sha256=sha(mark(job)),
                files={name:h["files"][name] for name in names}, chunks=h["chunks"])
    return p, h, info


def run():
    fd = verify_host()
    assert fd >= 0 and shutil.disk_usage(ROOT).free > 100 << 30
    import mujoco
    import numpy as np

    def angle(a, b):
        return float(np.rad2deg(np.arccos(np.clip(((a*b).sum()-1.)/2., -1., 1.))))

    def mm(delta):
        return float(1000*np.linalg.norm(delta))

    def maximum(row, name, value):
        assert np.isfinite(value)
        row[name] = max(row.get(name, 0.), float(value))

    model = mujoco.MjModel.from_xml_path(str(STATION))
    data = mujoco.MjData(model)
    sites = [model.site(s+"_grasp_site").id for s in SIDES]
    # EefStateEncoder and yc_encode, including the signed finger convention.
    joints = [f"{s}_{j}" for s in SIDES for j in (
        "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "left_finger", "right_finger")]
    adr = [int(model.jnt_qposadr[model.joint(name).id]) for name in joints]
    rows, sources, failures = [], [], []
    for job in ZERO:
        _, task, seed = job
        p, h, control = source(job, ("plans.jsonl", "physics_trace.jsonl.gz"))
        base, b, ref = source(("base", task, seed), ("plans.jsonl",))
        assert h["match"] and h["chunks"] == b["chunks"] and all(h["zero"].values())
        sources.extend([control, ref])
        stats = [dict(arm="zero", privileged=False, task=task, seed=seed, side=s,
                      held_samples=0, chunks=h["chunks"]) for s in SIDES]
        first = {}
        with (p/"plans.jsonl").open() as plans, (base/"plans.jsonl").open() as originals:
            sequence = zip(physical_plans(p/"physics_trace.jsonl.gz"), map(json.loads, plans),
                           map(json.loads, originals), strict=True)
            for k, (live, z, orig) in enumerate(sequence, 1):
                assert k == live["meta"]["chunk"] == z["chunk"] == orig["chunk"]
                assert not z["changed"] and z["before"] == z["sent"]
                assert all(z[name] == orig[name] for name in (
                    "before", "sent", "anchor", "seed", "knots", "stationary"))
                q = np.asarray(live["q14"], dtype=float).reshape(2, 7)
                assert np.isfinite(q).all()
                fingers = (1.-q[:, 6:])*0.0475
                data.qpos[adr] = np.hstack([q[:, :6], fingers, -fingers]).ravel()
                mujoco.mj_fwdPosition(model, data)
                for i, side in enumerate(SIDES):
                    row, hand = stats[i], live["arms"][side]
                    pos, rot = np.asarray(hand["xyz"]), np.asarray(hand["R"])
                    enc, R = data.site_xpos[sites[i]], data.site_xmat[sites[i]].reshape(3, 3)
                    delta, local = pos-enc, rot.T @ R
                    if k == 1:
                        first[side] = delta, local
                        anchor = np.asarray(z["anchor"]).reshape(2, 10)[i]
                        row.update(delta_xyz_mm=(1000*delta).tolist(), live_to_encoder_axes=local.tolist(),
                                   frame_angle_deg=angle(rot, R), first_anchor_mm=mm(anchor[:3]-enc),
                                   first_anchor_rot6d_max_abs=float(np.max(np.abs(
                                       anchor[3:9]-R[:, :2].T.ravel()))))
                    translation, axes = first[side]
                    maximum(row, "max_delta_drift_mm", mm(delta-translation))
                    maximum(row, "max_axes_drift_deg", angle(local, axes))
                    for obj in live["objects"].values():
                        if not obj["grasps"][side]:
                            continue
                        row["held_samples"] += 1
                        x, r = np.asarray(obj["xyz"]), np.asarray(obj["R"])
                        # Old probe used the live site's basis as the encoder's basis.
                        maximum(row, "old_max_xyz_mm", mm(enc + R @ rot.T @ (x-pos) - x))
                        maximum(row, "old_max_xy_mm", mm((enc + R @ rot.T @ (x-pos) - x)[:2]))
                        maximum(row, "old_max_rot_deg", angle(R @ rot.T @ r, r))
                        # Predict using only the first-plan calibration for this arm.
                        inv = (rot @ axes).T
                        maximum(row, "fixed_max_xyz_mm", mm(enc + translation + R @ inv @ (x-pos) - x))
                        maximum(row, "fixed_max_rot_deg", angle(R @ inv @ r, r))
            assert k == h["chunks"] and k > 0
        assert sum(s["held_samples"] for s in stats) > 0
        for s in stats:
            s["passed"] = (s["first_anchor_mm"] <= POS_TOL_MM and s["first_anchor_rot6d_max_abs"] <= 2e-5
                           and s["max_delta_drift_mm"] <= POS_TOL_MM and s["max_axes_drift_deg"] <= ANG_TOL_DEG
                           and s.get("fixed_max_xyz_mm", 0.) <= POS_TOL_MM
                           and s.get("fixed_max_rot_deg", 0.) <= ANG_TOL_DEG)
            if not s["passed"]:
                failures.append([task, s["side"]])
        rows.extend(stats)
        print("FRAME_CHECK", task, stats, flush=True)
    out = ROOT / f"frame-audit-{time.time_ns()}"
    out.mkdir()
    csv_file(out/"frame_rows.csv", rows)
    audit.save(out/"frame_audit.json", dict(
        analysis_commit=os.environ["PROBE_SHA"], revision=REVISION, source_manifests=sources,
        encoder_xml={x.name:sha(x) for x in (STATION, STATION.with_name("yam_mink_minimal.xml"))},
        position_tolerance_mm=POS_TOL_MM, angular_tolerance_deg=ANG_TOL_DEG,
        zero_identical=True, rows=rows, passed=not failures, failures=failures,
        convention="xyz_live - xyz_encoder in world mm, R_live.T @ R_encoder at first measured q. "
                   "Held samples are body-hand-plan observations, not trials. Instantaneous SE(3) "
                   "reconstruction checks frame consistency only, not physics after playback."))
    with (out/"SHA256SUMS").open("x") as f:
        for name in ("frame_rows.csv", "frame_audit.json"):
            print(sha(out/name), name, sep="  ", file=f)
    print("FRAME_AUDIT_FAILED" if failures else "FRAME_AUDIT_OK", out, sha(out/"SHA256SUMS"), flush=True)
    if failures:
        raise RuntimeError(f"Nonconstant frame mapping or anchor inconsistency: {failures}")


if __name__ == "__main__":
    run()
