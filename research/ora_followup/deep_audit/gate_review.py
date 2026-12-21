"""Post hoc audit of actual inhibited opening commands. Read verified trials only.

The controller can command a nearly closed gripper even when the native policy
requests a wide opening. Separate this from tiny changes in closure, and test
which parts of the exact release predicate fail. No simulation or inference.
"""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import (FACTOR, PREGRASP, REVISION, ROOT, SPLITS, audit, mark, read, sha, verify_host)
from aggregate import csv_file, dist, lines, public

CONTROLLER = "792c3385c0c28e8268adaa39cdd34afa87777a8a"
JOBS = [j for j in FACTOR if j[0] in ("micro", "combined")] + PREGRASP
FILES = ("plans.jsonl", "outcomes.jsonl", "summary.json")
LONG = 30


def assess(m, rod):
    """Non-exclusive reasons for failing align._stats, in the arm's own target frame."""
    reasons = []
    if m["xy_mm"] is not None and m["xy_mm"] >= 2:
        reasons.append("xy")
    if m["axis_deg"] >= 3:
        reasons.append("axis")
    if not rod and m["overhang_mm"] > 0:
        reasons.append("footprint")
    return reasons


def check_episode(job):
    h = read(mark(job))
    assert tuple(h["job"]) == job and h["privileged"] and h["match"]
    assert h["commit"] == CONTROLLER and not h.get("reuse")
    p = Path(h["path"])
    assert p.resolve(strict=True).is_relative_to(ROOT / "attempts")
    hashes = {name:sha(p/name) for name in FILES}
    assert all(v == h["files"][name] for name, v in hashes.items())
    source = dict(job=job, commit=h["commit"], ticket=sha(mark(job)), files=hashes)
    s = read(p/"summary.json")
    assert s["base_revision"] == REVISION and s["commit"] == h["commit"]
    assert s["chunks"] == h["chunks"] and s["final_success"] == h["success"]
    row = dict(**public(job), chunks=s["chunks"], success=h["success"], stop=s["stop_source"],
               full_budget=s["chunks"] == s["chunk_budget"])
    counts = Counter()
    examples = []
    previous = {}
    longest = end = k = 0
    for k, (x, out) in enumerate(zip(lines(p/FILES[0]), lines(p/FILES[1]), strict=True), 1):
        assert k == x["chunk"] == out["chunk"]
        assert set(x["diagnostics"]["encoder_frames"]) == {"left", "right"}
        streaks = {}
        for side, a in out["arms"].items():
            if a["phase"] != "placement" or not a["changed"]:
                continue
            d = x["diagnostics"]["arms"][side]
            assert d["changed"] and d["body"] == a["body"] and d["measured_before"] == a["measured_before"]
            counts["edited"] += 1
            if a["release_allowed"]:
                counts["allowed"] += 1
                counts["lost_after_allowed"] += int(not a["held_after"])
                continue
            if not a["gate_steps"]:
                continue
            counts["inhibited"] += 1
            if not a["held_after"]:
                counts["lost_while_inhibited"] += 1
                continue
            counts["held"] += 1
            col = {"left":9, "right":19}[side]
            candidates = []
            for i, b in enumerate(d["rows"]):
                if not b["gate"]:
                    continue
                assert abs(x["before"][i][col] - b["policy_grip"]) < 1e-5
                assert abs(x["sent"][i][col] - b["sent_grip"]) < 1e-5
                if x["before"][i][col] <= .30 and x["sent"][i][col] >= .70:
                    candidates.append(i)
            if not candidates:
                continue
            # One observation per arm/chunk. Use the largest actual opening discrepancy.
            i = max(candidates, key=lambda t: x["sent"][t][col] - x["before"][t][col])
            b, ik = d["rows"][i], d["ik"][i]
            pre, pred = a["measured_before"], b["predicted_after"]
            key = side, a["body"], a["reference"]["name"]
            streaks[key] = previous.get(key, 0) + 1
            longest = max(longest, streaks[key])
            counts["strong"] += 1
            why = assess(pre, d["rod"])
            pred_why = assess(pred, d["rod"])
            assert not (pre["aligned"] and pred["aligned"])
            for name, flag in dict(
                measured_only=not pre["aligned"] and pred["aligned"],
                predicted_only=pre["aligned"] and not pred["aligned"],
                both_fail=not pre["aligned"] and not pred["aligned"],
                measured_xy="xy" in why, measured_axis="axis" in why,
                measured_footprint_only=why == ["footprint"],
                predicted_centered_overhang=not d["rod"] and pred["xy_mm"] < .01 and
                    pred["axis_deg"] < .01 and pred["overhang_mm"] > .01,
                predicted_xy="xy" in pred_why, predicted_axis="axis" in pred_why,
                at_offset_cap=b["offset_mm"] >= 24.99,
                proxy_clipped=b["wrist_proxy_clipped"],
                wrist_stop=b["ik_wrist_stop_with_error"], j6_stop=ik["j6_margin_deg"] <= .05,
                post_aligned=a["measured_after"]["aligned"]).items():
                counts[name] += int(flag)
            if counts["strong"] == 1 or streaks[key] == LONG:
                examples.append(dict(**public(job), side=side, body=a["body"], ref=key[2], chunk=k,
                    streak=streaks[key], knot=i, policy=x["before"][i][col], sent=x["sent"][i][col],
                    measured=pre, predicted=pred, measured_after=a["measured_after"],
                    reasons=why, predicted_reasons=pred_why, ik=ik, offset_mm=b["offset_mm"]))
        end = max(streaks.values(), default=0)
        previous = streaks
    assert k == h["chunks"]
    assert counts["measured_only"] + counts["predicted_only"] + counts["both_fail"] == counts["strong"]
    row.update(longest=longest, end=end, long=longest >= LONG, long_at_end=end >= LONG)
    return row, counts, source, examples


def run():
    fd = verify_host()
    assert fd >= 0 and shutil.disk_usage(ROOT).free > 100 << 30
    assert len(JOBS) == 85 and all(mark(j).is_file() for j in JOBS)
    rows, sources, examples, totals = [], [], [], []
    keys = set()
    for j in JOBS:
        r, counts, source, detail = check_episode(j)
        rows.append(dict(**r, **counts))
        sources.append(source)
        keys.update(counts)
        examples.extend(detail)
        print("GATE", j, r["longest"], r["end"], counts["strong"], flush=True)
    for r in rows:
        for name in sorted(keys):
            r.setdefault(name, 0)
    for arm, task in sorted({j[:2] for j in JOBS}):
        for split, seeds in SPLITS.items():
            sub = [r for r in rows if (r["arm"],r["task"]) == (arm,task) and r["seed"] in seeds]
            if not sub or (arm == "pregrasp" and split != "exploratory"):
                continue
            totals.append(dict(arm=arm, privileged=True, task=task, split=split, n=len(sub),
                long_seeds=[r["seed"] for r in sub if r["long"]],
                long_at_end_seeds=[r["seed"] for r in sub if r["long_at_end"]],
                long_success_seeds=[r["seed"] for r in sub if r["long"] and r["success"]],
                full_budget_long=sum(r["full_budget"] and r["long"] for r in sub),
                longest=dist(r["longest"] for r in sub),
                episodes_with_any={key:sum(r[key] > 0 for r in sub) for key in sorted(keys)}))
    dest = ROOT / f"gate-review-{time.time_ns()}"
    dest.mkdir()
    audit.save(dest/"gate_sources.json", dict(revision=REVISION, analysis=os.environ["PROBE_SHA"],
        trials=sources, controller=CONTROLLER, notes=[
            "Post hoc. Count changed placement arm/chunks, not independent trials or physical openings.",
            "Strong: held at chunk end, no permitted opening, at least one gated knot with policy closure "
            "<=0.30 and sent >=0.70. Use largest discrepancy in that arm/chunk to describe reasons.",
            "Long: >=30 consecutive strong chunks on the same hand, body and target. End is the final streak.",
            "Measured is at plan, predicted is rigid carry, post at chunk end. J6 margins refer to IK, not qpos.",
            "Grid footprint excludes rod cases. Centered prediction requires <0.01 mm, <0.01 deg and >0.01 mm overhang.",
            "Micro-only grid uses nearest cell. Rod Micro-only has no XY condition. Reasons can overlap.",
            "An inhibited command does not imply that allowing release would have succeeded."]))
    csv_file(dest/"gate_episodes.csv", rows)
    csv_file(dest/"gate_splits.csv", totals)
    csv_file(dest/"gate_examples.csv", examples)
    with (dest/"SHA256SUMS").open("x") as f:
        for path in sorted(dest.glob("gate_*")):
            print(sha(path), path.name, sep="  ", file=f)
    print("GATE_DONE", dest, sha(dest/"SHA256SUMS"), flush=True)


if __name__ == "__main__":
    run()
