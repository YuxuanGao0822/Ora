"""Integration check using held-back development attempts only, outside all evaluation journals."""
import json
from pathlib import Path
import sys

from ..data.context import opening
from ..evaluation.calibrate import attempts
from ..memory.bank import update
from ..memory.episode import raw_block
from ..runner import policy_process
from .protocol import TASK, episode
from .worker import rollout


def probe(root, lane):
    arm = ("B2", "B3", "B4", "B5", "B6")[lane % 5]
    parent = root / str(lane)
    directory = parent / "000001" / "try"
    directory.parent.mkdir(exist_ok=True, parents=True)
    s, source = next((s, d) for s, d in attempts(root.parent / "sweep")
                     if s["seed"] == 100 and s["condition"] == "P0" and s["task"] == TASK)
    rows = [json.loads(x) for x in (source / "experience.jsonl").read_text().splitlines()]
    task = json.loads((source / "session.json").read_text())["prompt"]
    cmd = json.loads((source / "commands.jsonl").read_text().splitlines()[0])
    import numpy as np
    with np.load(source / "first.npz") as f:
        obs = dict(images=[f[f"jpeg{i}"].tobytes() for i in range(3)], state=f["state"].tolist())
    raw_block(parent / "raw.npz", task, obs, cmd)
    prior, _ = update(arm, {}, opening(source), rows, s["success"], "raw.npz")
    trial = dict(episode(101 + lane//5, "P0", {}), budget=24, index=1, stage="probe", stream="probe")
    with policy_process() as policy:
        if arm == "B4":
            _, call = policy
            call("start", prompt=task, motor=True)
            goal = dict(anchor=obs["state"][:10], arm=0, phase="approach")
            first = call("step", **obs, goal=goal)
            assert first["candidates"]["token_ids"][0] == cmd["token_ids"]
            assert len(first["candidates"]["token_ids"]) == 8
            print("native anchor", first["candidates"]["token_ids"][0], "ms", first["candidates"]["extra_ms"])
            call("close")
        summary, _ = rollout(trial, directory, policy, arm, prior)
    metrics = json.loads((directory / "memory.json").read_text())
    print("smoke", arm, summary["chunks"], metrics)


if __name__ == "__main__":
    probe(Path(sys.argv[1]), int(sys.argv[2]))
