"""Apply the locked P1 to each 128-chunk P0 tape, with full native reconstruction checks."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from ..fixed_action_replay import replay
from ..runner import PROFILES
from .evaluate_fresh_ora import read_commits, SEEDS, CONDITIONS


def validate(root, seed):
    fresh = root / "fresh"
    episodes, _ = read_commits(fresh)
    source = fresh / episodes[seed, "P0", 128]["attempt"] / "oracle"
    out = root / "validation" / str(seed)
    with np.load(source / "execution.npz") as f:
        command, positions, velocities = f["hold"], f["qpos"], f["qvel"]
    for name in CONDITIONS:
        trial = out / name
        trial.mkdir(parents=True)
        result = replay(seed, command, PROFILES[name], trial)
        with np.load(trial / "trajectory.npz") as a:
            np.testing.assert_array_equal(a["command"], command)
            if name == "P0":
                np.testing.assert_array_equal(a["qpos"], positions)
                np.testing.assert_array_equal(a["qvel"][1:], velocities)
                assert result["in_bin"] == episodes[seed, "P0", 128]["in_bin"]
            else:
                contacts = json.loads((trial / "contacts.json").read_bytes())
                first = min(p["first_tick"] for p in contacts["pairs"] if p["targeted"])
                diff = np.flatnonzero((a["qpos"] != positions).any(axis=1))
                np.testing.assert_equal(diff[0], first)
                result["first_difference"] = first
        result.update(source=str(source.relative_to(root)), condition=name)
        (trial / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(seed, name, len(command), result["in_bin"], result.get("first_difference"))


def summarize(root):
    rows = []
    for seed in SEEDS:
        for name in CONDITIONS:
            data = json.loads((root / "validation" / str(seed) / name / "result.json").read_bytes())
            rows.append(dict(seed=seed, condition=name, ticks=data["ticks"], in_bin=data["in_bin"],
                             first_difference=data.get("first_difference"),
                             **{k: sum(b[k] for b in data["bottles"])
                                for k in ("stable_lift", "slip", "drop", "release", "censored")}))
    with (root / "validation/paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if len(sys.argv) == 2:
        summarize(directory)
    else:
        validate(directory, int(sys.argv[2]))
