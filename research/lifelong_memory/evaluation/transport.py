"""Sensitivity analysis within a grasp, excluding motion supported by the table or bin."""
import csv
import json
from math import ceil
from pathlib import Path
import sys

import numpy as np

from .evaluate_fresh_ora import read_commits


def spans(valid):
    return np.flatnonzero(np.diff(valid, prepend=False, append=False)).reshape(-1, 2)


def transport(directory):
    report = json.loads((directory / "physical.json").read_bytes())
    p, dt = report["thresholds"], report["dt_s"]
    with np.load(directory / "physical.npz") as f:
        names, arms = list(f["bottle_names"]), ["left", "right"]
        loaded = (f["normal_force_n"] >= p["finger_normal_n"]).all(axis=-1)
        other, xyz, z = f["other_contact"], f["relative_xyz"], f["bottle_center"][..., 2]
    for grasp in report["events"]:
        if grasp["kind"] != "grasp":
            continue
        name, arm, tick = (grasp[k] for k in ("name", "arm", "tick"))
        b, a = names.index(name), arms.index(arm)
        events = {e["kind"]: e for e in report["events"]
                  if (e["name"], e["arm"], e["grasp_tick"]) == (name, arm, tick)}
        start, stop = grasp["reference_tick"], grasp["last_tick"] + 1
        free = ~other[start:stop, b] & (z[start:stop, b] - z[0, b] >= p["lift_m"])
        peak = onset = None
        # New baseline upon leaving each support. No rotation-only trigger.
        for i, j in spans(free):
            if j - i < ceil(p["lift_s"] / dt):
                continue
            window = slice(start + i, start + j)
            valid = loaded[window, b, a]
            if not valid.any():
                continue
            pos = xyz[window, b, a].astype(float)
            delta = np.linalg.norm(pos - pos[valid.argmax()], axis=1)
            peak = max(peak or 0., float(delta[valid].max()))
            for lo, hi in spans(valid & (delta >= p["slip_m"])):
                if hi - lo >= ceil(p["slip_s"] / dt) and onset is None:
                    onset = int(start + i + lo)
        yield dict(name=name, arm=arm, grasp_tick=tick, last_tick=stop - 1,
                   stable_lift="stable_lift" in events, slip="slip" in events,
                   airborne_mm=None if peak is None else 1000 * peak, airborne_slip_tick=onset,
                   drop="drop" in events, release="release" in events, censored="censored" in events,
                   fall_tick=events.get("fall", {}).get("tick"), opening_tick=events.get("opening", {}).get("tick"),
                   final_placement=report["bottles"][b]["final_placement"])


def main(root):
    episodes, _ = read_commits(root / "fresh")
    rows = []
    for condition, folder in (("P0", "native"), ("P1", "0.15"), ("P2", "0.05")):
        for grasp in transport(root / "calibration" / folder):
            rows.append(dict(source="replay", seed=1, condition=condition, budget=None, **grasp))
    for (seed, condition, budget), episode in episodes.items():
        for grasp in transport(root / "fresh" / episode["attempt"] / "oracle"):
            rows.append(dict(source="fresh", seed=seed, condition=condition, budget=budget, **grasp))
    with (root / "fresh/evaluation/transport.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Scored {len(rows)} grasps across calibration and {len(episodes)} closed-loop episodes")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
