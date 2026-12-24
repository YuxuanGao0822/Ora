"""Retrospective audits. No objects from this module are used to construct a policy request."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .calibrate import physical, separation, write


def calibration(root):
    out = root / "development"
    with (out / "grasps.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["sample"])]
    for row in rows:
        row["positive"] = row["positive"] == "True"
        row["slip"] = row["slip"] == "True"
        row["seed"] = int(row["seed"])
        for k in row:
            if k.startswith(("grasp_mm", "grasp_rot", "lift_mm")):
                row[k] = float(row[k])
    # Positive without detected slip vs unsuccessful with measured slip.
    # Equal windows avoid predicting a failure merely from truncated early motion.
    scores = []
    for window in ("any", "full_100ms"):
        grips = [r for r in rows if r["positive"] != r["slip"]
                 and (window == "any" or float(r["lift_duration_s"]) >= .0999)]
        for r in separation(grips):
            scores.append(dict(window=window, **r))
    write(out / "slip_specific.csv", scores)

    tests = []
    for log in sorted((root / "smoke").glob("*/000001/try/memory.json")):
        lane = int(log.parents[2].name)
        arm = ("B2", "B3", "B4", "B5", "B6")[lane % 5]
        session = json.loads((log.parent / "session.json").read_bytes())
        memory = json.loads(log.read_bytes())
        with (log.parent / "commands.jsonl").open() as f:
            actions = [json.loads(line) for line in f]
        candidates = [x["candidates"] for x in actions if x["candidates"]]
        tests.append(dict(lane=lane, arm=arm, actions=len(actions), retrieved=memory["retrieved"],
                          fresh=session["start"]["fresh"], released=session["close"]["released"],
                          prefix_tokens=session["start"].get("history_tokens", 0), guided=len(candidates),
                          changed_native=sum(any(c["changed_slots"]) for c in candidates),
                          changed_logp=sum(c["selected"] != np.argmax(c["logp"]) for c in candidates)))
    write(out / "smoke.csv", tests)

    params = []
    for item in json.loads((root / "checks-v2/verification.json").read_bytes()):
        params.append({k: item.get(k) for k in ("i", "task", "condition", "appearance",
                                                 "changed_pixels", "stationary_score")})
    write(out / "static_checks.csv", params)

    counts = Counter()
    for phase in ("sweep", "refine", "recovery"):
        for path in sorted((root / phase).glob("B0/*/*/commit.json")):
            entry = json.loads(path.read_bytes())
            r = entry["summary"]
            with (path.parent / entry["attempt"] / "commands.jsonl").open() as f:
                for line in f:
                    a = json.loads(line)
                    counts[phase, int(bool(r["sample"])), a["action_temperature"], a["action_top_k"]] += 1
    write(out / "temperatures.csv", [dict(phase=k[0], explore=k[1], temperature=k[2], top_k=k[3], blocks=v)
                                    for k, v in counts.items()])
    print(len(rows), "exploratory segments,", len(tests), "probe lanes,", counts)


def formal(root):
    out = root / "formal/evaluation"
    out.mkdir(exist_ok=True)
    rows = []
    for path in sorted((root / "formal").glob("B*/s*/*/commit.json")):
        entry = json.loads(path.read_bytes())
        r, state = entry["summary"], entry["external"]
        attempt = path.parent / entry["attempt"]
        # Audit the persisted state, separately from the unrestricted evaluation record.
        def keys(obj):
            if isinstance(obj, dict):
                for name, value in obj.items():
                    yield name
                    yield from keys(value)
            elif isinstance(obj, list):
                for value in obj:
                    yield from keys(value)

        forbidden = {"mass", "friction", "slide", "torsion", "offset", "condition", "profile",
                     "stage", "body_ipos", "com_offset_mm", "seed", "qpos", "qvel", "appearance"}
        bad = sorted(forbidden.intersection(keys(state)))
        trace = json.loads((attempt / "oracle/action_provenance.json").read_bytes())
        chunks = json.loads((attempt / "oracle/chunks.json").read_bytes())
        hits = [c["success"] for c in chunks]
        edges = np.flatnonzero(np.diff([False, *hits, False])).reshape(-1, 2)
        longest = max((int(j-i) for i, j in edges), default=0)
        rows.append(dict(arm=r["arm"], stream=r["stream"], index=r["index"], seed=r["seed"],
                         condition=r["condition"], appearance=r["appearance"], stage=r["stage"],
                         success=int(r["success"]), first_success_chunk=r["first_success_chunk"],
                         max_success_run=longest, last_success_chunk=int(edges[-1, 1]) if len(edges) else None,
                         forbidden_keys=" ".join(bad), empty_state=not state, segments=len(trace["segments"]),
                         commands=len(trace["chunks"]), ticks=r["ticks"],
                         score_consistent=r["in_bin"] == r["post_step_in_bin"],
                         **physical(r, attempt)))
    write(out / "physics.csv", rows)
    print(len(rows), "episodes,", sum(bool(x["forbidden_keys"]) for x in rows), "flagged snapshots,",
          sum(not x["score_consistent"] for x in rows), "post-step differences")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("development", "formal"))
    args = p.parse_args()
    (calibration if args.phase == "development" else formal)(args.root)
