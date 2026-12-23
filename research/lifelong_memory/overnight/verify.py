"""Check scoring, appearance and initial scene equivalence before calibration."""
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np

from .protocol import GRID, MUG, PLATES, ALTERNATIVES, episode, regime
from ..environments.task_wrapper import BottleEpisode


def main():
    root = Path(os.environ["D"]) / os.environ.get("CHECKS", "checks")
    reference = Path(os.environ["ORA_RUNTIME"]) / "lifelong-memory-m1/calibration/native/trajectory.npz"
    with np.load(reference) as tape:
        resting = tape["qpos"][-1]
    first = None
    rows = []
    probes = [episode(1, "P0", {}), episode(1, "P0", {}, "A1")]
    for name in ("C_med", "C_hard", "C_sym"):
        for sign in ("P1+", "P1-") if name != "C_sym" else ("P1+",):
            probes.append(episode(1, name + sign[-1], regime(GRID[name], sign)))
    probes.extend([episode(1, "P0", {}, None, variant="bottle_1"),
                   episode(100, "backup", ALTERNATIVES[MUG], task=MUG),
                   episode(100, "backup", ALTERNATIVES[PLATES], task=PLATES)])
    for i, spec in enumerate(probes):
        with BottleEpisode(spec, root / str(i)) as station:
            env = station.station.env
            profile = station.profile
            profile.save(station.oracle)
            rgb = np.stack(station.capture["images"])
            if first is None:
                first = (rgb, env.data.qpos.copy(), env.data.qvel.copy(), profile.centers.copy())
            row = dict(i=i, task=spec["task"], condition=spec["condition"], appearance=spec["appearance"],
                       objects=profile.objects, axes=np.asarray(profile.axes).tolist())
            if spec["appearance"]:
                np.testing.assert_array_equal(env.data.qpos, first[1])
                np.testing.assert_array_equal(env.data.qvel, first[2])
                np.testing.assert_array_equal(profile.centers, first[3])
                row["changed_pixels"] = int(np.any(rgb != first[0], axis=-1).sum())
                assert (row["changed_pixels"] > 0) == (spec["appearance"] == "A1")
                # Identical stationary four-in-bin pose from M1. This is never a rollout observation.
                env.data.qpos[:] = resting
                env.data.qvel[:] = 0
                mj.mj_forward(env.model, env.data)
                info = env.evaluate_task().to_info(squeeze=True)
                row["stationary_score"] = int(info["num_bottles_in_bin"])
                assert info["success"] and row["stationary_score"] == 4
            rows.append(row)
            print(json.dumps(row))
    (root / "verification.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
