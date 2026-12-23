"""Screen intermediate interventions on two fixed development tapes before fresh sampling."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np

from ..fixed_action_replay import make_env, canonical, Diagnostics, TASK
from ..environments.physics_randomization import apply_profile
from ..evaluation.calibrate import attempts, write


def replay(job):
    source, seed, cfg = job
    with np.load(source / "oracle/execution.npz") as f:
        tape, reference = f["hold"], f["qpos"]
    env = make_env(seed)
    try:
        treatment = apply_profile(env, TASK, cfg, "A0")
        diag = Diagnostics(env.model, env.data, treatment.objects, treatment.centers)
        for q in tape:
            env._step_single(env._as_single_action(canonical(q)))
            diag.sample(env.model, env.data)
        if not cfg:
            np.testing.assert_array_equal(diag.qpos, reference)
        score = env.evaluate_task().to_info(squeeze=True)
        return dict(seed=seed, **{k: cfg.get(k) for k in ("mass", "offset", "slide", "torsion")},
                    contacts=treatment.matches, placed=int(score["num_bottles_in_bin"]))
    finally:
        env.close()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    refs = [(d, r["seed"]) for r, d in attempts(root / "sweep")
            if r["seed"] in (100, 101) and r["task"] == TASK and r["condition"] == "P0"]
    configs = [{}] + [dict(mass=m, offset=d, slide=s, torsion=.006)
                      for m, d, s in product((.080, .110, .150), (.040, -.040), (.15, .22, .30))]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(replay, [(d, seed, c) for d, seed in refs for c in configs]))
    write(root / "development/replay_grid.csv", rows)
    print("Replayed", len(rows), "tapes")
