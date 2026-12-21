"""Read the pinned simulator's actual problem tables without constructing a station."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P = RT / "followup-05-rl-native"
REPO = P / "src"
SRC = Path("ora/sim/abc/tasks/reasoning_pnp/group_d/task_061_knapsack.py")


def main(sha):
    assert __debug__ and os.geteuid() and sys.flags.isolated
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and Path.cwd() == P
    assert Path(sys.prefix).resolve() == RT / "sim-v1/station"
    assert subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip() == sha
    assert shutil.disk_usage(P).free >= 200 << 30
    os.environ.update(ORA_REPO=str(REPO), ORA_RUNTIME=str(RT), ABC_MJB_CACHE="0", ABC_PREFETCH="0",
                      ABC_SIM_CACHE_DIR=str(P/"cache/abc"))
    sys.path.insert(0, str(REPO / "research/ora_sim"))
    from layout import verify
    layout, rev = verify()
    assert rev["ora"] == sha
    sys.path.insert(0, str(layout))
    from ora.sim.abc.tasks.reasoning_pnp.group_d import task_061_knapsack as task
    assert Path(task.__file__).resolve() == layout/SRC
    assert (layout/SRC).read_bytes() == (REPO/SRC).read_bytes()
    entries, keys, bag = [], [], []
    for seed in range(120):
        episode = task.instance(seed)
        g = episode.goal
        k = tuple(g["weights"]), tuple(g["scores"]), int(g["capacity"])
        assert k == task._PROBLEMS[seed % len(task._PROBLEMS)]
        keys.append(k)
        bag.append((tuple(sorted(zip(*k[:2], strict=True))), k[-1]))
        entries.append(dict(seed=seed, set="eval" if seed < 20 else "train",
                            weights=k[0], scores=k[1], capacity=k[2], optimum=int(g["optimum"])))
    result = dict(revisions=rev, source=str(task.__file__),
                  source_sha256=hashlib.sha256((layout/SRC).read_bytes()).hexdigest(),
                  generated_table_size=len(task._PROBLEMS), distinct_train=len(set(keys[20:])),
                  distinct_eval=len(set(keys[:20])), overlap=len(set(keys[:20]) & set(keys[20:])),
                  unordered_overlap=len(set(bag[:20]) & set(bag[20:])))
    print("SPLIT", result)
    path = P / f"split-{time.time_ns()}.json"
    with path.open("x") as stream:
        print(json.dumps(dict(**result, entries=entries)), file=stream)
    assert result["overlap"] == 0 and len(set(keys)) == 120
    print("SPLIT_OK", path)


if __name__ == "__main__":
    main(sys.argv[1])
