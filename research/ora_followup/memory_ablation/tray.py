"""Optional tray history reconstruction, without a rollout or policy call.

From ora-runtime, under followup-01/run_card.py 1, run the station Python
with -IBu, this file and the checkout SHA. Set PROBE_DEADLINE in UTC seconds.
The old data are read only. The renderer writes only into the current run.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "probe3d"))
import render


P = render.RT / "followup-07-memory-ablation"
Q = render.RT / "followup-06-3d-probe"
TASK = "ball_tray_balancing"
OUT = P / "render/tray"
N = 10


def digest(p):
    assert p.resolve(strict=True) == p
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def select(include_exit=False):
    """Fixed chronological rule, never conditioned on predictions or accuracy."""
    path = Q / "data/tray.jsonl"
    source = json.loads((Q / "data/tray.json").read_bytes())
    checksum = digest(path)
    assert checksum == source["sha256"] == json.loads((Q / "features/tray/ora.json").read_bytes())["input_sha256"]
    rows = list(render.readlines(path))
    assert len(rows) == source["rows"] == 360 and all(r["task"] == "tray" for r in rows)
    assert len({(r["seed"], r["chunk"]) for r in rows}) == len(rows)
    selected, plans = [], []
    for seed in range(10):
        render.room()
        subset = [(r["chunk"], j, r) for j, r in enumerate(rows) if r["seed"] == seed]
        assert len(subset) == 36
        ep, = {Path(r["episode"]) for _, _, r in subset}
        assert ep.is_relative_to(render.DEEP / "attempts") and ep.resolve(strict=True) == ep
        control = render.DEEP / "control" / f"base-{TASK}-{seed}.json"
        info, = (r for r in source["source"] if r["seed"] == seed)
        assert digest(control) == info["sha256_control"]
        mark = json.loads(control.read_bytes())
        assert mark["job"] == ["base", TASK, seed] and mark["path"] == str(ep)
        assert mark["eligible"] and not mark["privileged"] and not mark["changed"]
        for name in ("captures_public.jsonl", "physics_trace.jsonl.gz", "plans.jsonl", "episode_trace.jsonl",
                     "summary.json", "policy_text.jsonl"):
            render.room()
            assert digest(ep / name) == mark["files"][name]
        _, first = next(render.boundaries(ep))
        assert first["meta"]["task"] == TASK and first["meta"]["seed"] == seed
        joints = {obj["joint"] for obj in first["objects"].values()}
        assert {"ball_tray_joint", "ball_tray_ball_joint"} <= joints
        public = list(render.readlines(ep / "captures_public.jsonl"))
        eligible = [(k, j, r) for k, j, r in sorted(subset)
                    if k>=4 and (r["phase"] in ("carry", "fall", "hover") or r["labels"]["held"])]
        chosen = eligible[:N]
        # If the time budget covers each seed's first sampled exit, keep
        # the same N and reserve slot ten to ensure exit coverage.
        if include_exit and not any(r["phase"]=="fall" for _,_,r in chosen):
            chosen[-1] = next(entry for entry in eligible[N:] if entry[2]["phase"]=="fall")
        assert len(chosen) == N
        targets = []
        for k, j, r in chosen:
            assert k >= 4 and r["physical_chunk"] == k-1 and k == public[k]["chunk"]
            assert r["state"] == public[k]["state20"] and r["rgb_sha256"] == public[k]["rgb_sha256"]
            assert r["images"] == list(map(str, render.triplet(ep / "frames", k)))
            selected.append(dict(seed=seed, chunk=k, row=j))
            targets.append(k)
        counts = Counter(r["phase"] for _, _, r in chosen)
        print("TRAY_TARGETS", seed, targets, dict(counts), flush=True)
        plans.append((seed, ep, targets))
    print("TRAY_BUDGET", len(selected), "anchors", sum(max(p[2])+1 for p in plans), "prefix frames", flush=True)
    return selected, plans, checksum


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    parser.add_argument("--include-exit",action="store_true")
    args = parser.parse_args()
    assert HERE.parents[2] == P/"src" and Path(render.__file__).resolve() == HERE.parent/"probe3d/render.py"
    # The imported module resolves globals at call time, including the cache
    # paths, disk/deadline checks, station verification and current directory.
    render.P, render.SRC, render.OUT, render.TASK = P, P/"src", OUT, TASK
    rev = render.prepare(args.sha)
    dest = P / "tray.json"
    if dest.exists():
        raise FileExistsError(dest)
    selected, plans, checksum = select(args.include_exit)
    from ora.playground import station_server

    cfg = SimpleNamespace(task="put_plastic_bottles_in_bin", seed=0, variant="abc_crank", view=False,
                          preset="abc-sim", sim_clock="lockstep", view_port=None)
    stamp = time.time_ns()
    results = []
    render.room()
    adapter = station_server.load_adapter("abc_da", cfg)
    try:
        adapter.background("studio", "white")
        with (OUT/f"audit-{stamp}.jsonl").open("x") as f:
            for seed, ep, targets in plans:
                render.room()
                result = render.render(adapter, seed, ep, targets, f)
                if result["reached"] != N or result["verified_prefix"] != max(targets):
                    raise RuntimeError(f"Incomplete verified tray history for seed {seed}: {result}")
                results.append(result)
    finally:
        adapter.close()
    render.room()
    with (OUT/f"summary-{stamp}.json").open("x") as f:
        json.dump(dict(revisions=rev, task=TASK, episodes=results, input_sha256=checksum,
                       rule="first ten carry, fall, hover or both-handle-contact rows per seed with k>=4",
                       replace_last_with_first_exit_if_missing=args.include_exit), f,
                  allow_nan=False)
    # Publish only after all ten histories meet the original SHA checks.
    tmp = OUT / f"selection-{stamp}.json"
    with tmp.open("x") as f:
        json.dump({"samples": selected}, f, allow_nan=False)
    os.link(tmp, dest)
    print("TRAY_READY", len(selected), dest, digest(dest), flush=True)


if __name__ == "__main__":
    main()
