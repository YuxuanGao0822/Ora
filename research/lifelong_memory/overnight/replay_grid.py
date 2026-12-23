"""Screen intermediate interventions on two fixed development tapes before fresh sampling."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse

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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--mass", nargs="+", type=float, default=[.080, .110, .150])
    p.add_argument("--offset", nargs="+", type=float, default=[.040])
    p.add_argument("--slide", nargs="+", type=float, default=[.15, .22, .30])
    p.add_argument("--torsion", nargs="+", type=float, default=[.006])
    p.add_argument("--name", default="replay_grid")
    a = p.parse_args()
    root = a.root
    refs = [(d, r["seed"]) for r, d in attempts(root / "sweep")
            if r["seed"] in (100, 101) and r["task"] == TASK and r["condition"] == "P0"]
    configs = [{}] + [dict(mass=m, offset=d*sign, slide=s, torsion=t)
                      for m, d, s, t, sign in product(a.mass, a.offset, a.slide, a.torsion, (1, -1))]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(replay, [(d, seed, c) for d, seed in refs for c in configs]))
    write(root / "development" / (a.name + ".csv"), rows)
    print("Replayed", len(rows), "tapes")
