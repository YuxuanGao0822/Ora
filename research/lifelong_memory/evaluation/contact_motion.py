"""Offline kinematic check of tangential motion at real finger contact locations."""
import csv
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys

import mujoco as mj
import numpy as np

from ..environments.diagnostics import Diagnostics
from .evaluate_fresh_ora import read_commits


def tangent_speeds(model, data, groups, positions, velocities, eligible):
    """Per finger, median over penetrating contact points on the loaded surface."""
    jac = np.empty((3, model.nv))
    speed = np.full((*eligible.shape, 2), np.nan)
    for tick in np.flatnonzero(eligible.any(axis=(1, 2))):
        # Rebuild only collision geometry and kinematics at the pre-integration state.
        data.qpos[:] = positions[tick - 1]
        data.qvel[:] = velocities[tick - 1]
        mj.mj_fwdPosition(model, data)
        points = {}
        for c in data.contact:
            g, h = map(int, c.geom)
            if h in groups.fingers:
                g, h = h, g
            if g not in groups.fingers or h not in groups.objects or c.dist > 0:
                continue
            a, f = groups.fingers[g]
            b = groups.objects[h]
            if not eligible[tick, b, a]:
                continue
            mj.mj_jac(model, data, jac, None, c.pos, model.geom_bodyid[g])
            velocity = jac @ data.qvel
            mj.mj_jac(model, data, jac, None, c.pos, model.geom_bodyid[h])
            velocity -= jac @ data.qvel
            tangent = c.frame.reshape(3, 3)[1:] @ velocity
            points.setdefault((b, a, f), []).append(float(np.linalg.norm(tangent)))
        for key, values in points.items():
            speed[(tick, *key)] = median(values)
    return speed


def measure(directory):
    model = mj.MjModel.from_binary_path(str(directory / "scene.mjb"))
    data = mj.MjData(model)
    groups = Diagnostics(model, data)
    report = json.loads((directory / "physical.json").read_bytes())
    p, dt = report["thresholds"], report["dt_s"]
    with np.load(directory / "physical.npz") as f:
        loaded = (f["normal_force_n"] >= p["finger_normal_n"]).all(axis=-1)
        z = f["bottle_center"][..., 2]
        free = (z - z[0] >= p["lift_m"]) & ~f["other_contact"]
    if (directory / "execution.npz").exists():
        with np.load(directory / "execution.npz") as f, np.load(directory / "initial.npz") as init:
            positions, velocities = f["qpos"], np.vstack((init["qvel"], f["qvel"]))
    else:
        with np.load(directory / "trajectory.npz") as f:
            positions, velocities = f["qpos"], f["qvel"]
    speeds = tangent_speeds(model, data, groups, positions, velocities, loaded & free[..., None])
    width = ceil(p["slip_s"] / dt)
    for e in report["events"]:
        if e["kind"] != "grasp":
            continue
        b, a = list(groups.names).index(e["name"]), ["left", "right"].index(e["arm"])
        samples = speeds[e["tick"]:e["last_tick"] + 1, b, a].min(axis=1)
        # NaNs disqualify windows with a missing finger, loss of load or external support.
        means = np.convolve(samples, np.ones(width) / width, "valid")
        peak = int(np.nanargmax(means)) if np.isfinite(means).any() else None
        yield dict(name=e["name"], arm=e["arm"], grasp_tick=e["tick"],
                   eligible_ticks=int(np.isfinite(samples).sum()),
                   peak_window_tick=None if peak is None else e["tick"] + peak,
                   peak_30ms_mm_s=None if peak is None else 1000 * means[peak])


def main(root, selection):
    episodes, _ = read_commits(root / "fresh")
    sources = []
    if selection == "replay":
        for condition, folder in (("P0", "native"), ("P1", "0.15"), ("P2", "0.05")):
            sources.append((1, condition, None, root / "calibration" / folder))
    else:
        for (seed, condition, budget), episode in episodes.items():
            if seed == int(selection):
                sources.append((seed, condition, budget, root / "fresh" / episode["attempt"] / "oracle"))
    output = root / "motion"
    output.mkdir(exist_ok=True)
    rows = []
    for seed, condition, budget, directory in sources:
        for row in measure(directory):
            rows.append(dict(seed=seed, condition=condition, budget=budget, **row))
    with (output / f"{selection}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(selection, len(sources), len(rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
