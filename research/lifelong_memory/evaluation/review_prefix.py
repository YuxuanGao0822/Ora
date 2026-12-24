"""Compare paired archived states around the first differing motor block, without replay."""
import csv
from pathlib import Path
import sys

import numpy as np

from .research_review import read, save


def tape(root, row):
    d = root/row["attempt"]
    p = read(d/"oracle/action_provenance.json")
    with np.load(d/"oracle/execution.npz") as f:
        states = {k:f[k] for k in ("qpos","qvel","measured")}
    with np.load(d/"oracle/physical.npz") as f:
        states["positions"] = f["bottle_center"]
    return p["chunks"], states


def compare(root, audit):
    def rows(name):
        with (audit/name).open() as f:
            return list(csv.DictReader(f))
    by = {(x["arm"], x["seed"]):x for x in rows("episode_index.csv") if x["phase"]=="formal"}
    prev, result = None, []
    for r in sorted(rows("first_motor.csv"), key=lambda x:x["seed"]):
        if not r["first_chunk"]:
            continue
        seed = r["seed"]
        ref, treatment = by["B0",seed], by[r["arm"],seed]
        if prev != seed:
            prev = seed
            index, b = tape(root, ref)
        sequence, t = tape(root, treatment)
        j = int(r["first_chunk"])-1
        u, v = index[j], sequence[j]
        obs, pre, end = u["observation_tick"], u["pre_tick"], min(u["post_tick"], v["post_tick"])
        same = (pre == v["pre_tick"] and obs == v["observation_tick"]
                and np.array_equal(b["qpos"][:pre+1], t["qpos"][:pre+1])
                and np.array_equal(b["qvel"][:pre], t["qvel"][:pre])
                and np.array_equal(b["measured"][:pre], t["measured"][:pre]))
        disp = np.linalg.norm(b["positions"][end]-t["positions"][end],axis=-1)
        result.append(dict(arm=r["arm"], stream=r["stream"], seed=seed, index=r["index"],
                           first_chunk=j+1, obs_tick=obs, pre_tick=pre, common_end=end, prefix_equal=same,
                           measured_changed=not np.array_equal(b["measured"][pre:end], t["measured"][pre:end]),
                           max_object_mm=1000*disp.max(), base_success=ref["success"], actual_success=treatment["success"],
                           base_placed=ref["placed"], actual_placed=treatment["placed"]))
    save(audit/"prefix_physics.csv", result)


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use the audit directory, not the original archive")
    compare(root, out)
