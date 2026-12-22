"""CPU-only Stage 0 scan audit and immutable joint-backward request.

From ora-runtime with CUDA_VISIBLE_DEVICES="" and -IBu:
    gate.py SHA BATCH TAG [--window-turns 2|4] [--deadline UNIX_SECONDS]
Use a fresh tag when inspecting incomplete samples or benchmarking window 4.
No code here executes the request or approves a training iteration.
"""
import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics as st
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import P, TRAY, DEADLINE, branch_reward, check, guard, put, read, sha

ALPHAS = (.7, 1., .5, .3, 0.)
SOFT = (.3, .5, .7)
LIMIT = .15
CHANNELS = ("think", "action", "done")


def local(p):
    assert p.is_absolute() and p.is_relative_to(P) and p.resolve(strict=True) == p, p
    return p


def checked(p, digest):
    guard()
    assert sha(local(p)) == digest, f"checksum mismatch: {p}"


def lines(path):
    with local(path).open() as f:
        return [json.loads(line) for line in f]


def collect_receipts():
    seen, snaps, errors = set(), {}, []
    for marker in sorted((P / "done").glob("*.json")):
        guard()
        row = read(local(marker))
        if row["mode"] != "collect":
            continue
        try:
            seed = row["seed"]
            assert 20 <= seed <= 43 and seed not in seen, "duplicate or unallowed seed"
            assert row["task"] == TRAY and row["status"] == "complete" and row["id"] == marker.stem
            seen.add(seed)
            if not row["saved"]:
                continue
            d = local(Path(row["saved"]))
            assert d == P / "snapshots" / marker.stem and row["reason"] == "critical"
            ref = read(local(d / "verified.json"))
            m = ref["metrics"]
            assert ref["seed"] == seed and 1 <= ref["chunk"] == row["chunks"] <= 200
            assert m["eligible"] and m["hold_complete"] and m["both_handles_gripped"]
            assert m["inside_tray"] and not m["ball_dropped"] and not m["ball_lost_after_hold"]
            assert ref["restore_max_abs"] == 0 and len(ref["image_hashes"]) == 3
            checked(d / "physics.npz", ref["physics_sha"])
            checked(d / "policy.pt", ref["sha256"])
            if ref["resume_test"]:
                continuity = read(local(d / "continuity.json"))
                assert continuity["direct"] == continuity["restored"] and continuity["direct"]["action"]
            snaps[seed] = dict(path=str(d), ref=ref)
        except (AssertionError, KeyError, ValueError, OSError) as exc:
            errors.append(dict(file=marker.name, error=repr(exc)))
    return seen, snaps, errors


def scan_one(job, snaps):
    key, seed = job["id"], job["seed"]
    d = local(P / "episodes" / key)
    marker = local(P / "done" / (key+".json"))
    s = read(marker)
    hashes = read(local(d / "shas.json"))
    assert s == read(local(d / "summary.json"))
    assert s["id"] == key and s["mode"] == "scan" and s["status"] == "complete"
    assert s["gpu"] == 1 and s["task"] == TRAY and s["adapter_sha256"] is None
    assert s["guard"] is False and s["adaptive"] is False and s["seed"] == seed
    assert s["policy_seed"] == job["policy_seed"] and s["horizon"] == job["horizon"]
    assert s["snapshot"] == str(Path(snaps[seed]["path"]) / "policy.pt")
    ref = snaps[seed]["ref"]
    assert s["snapshot_sha256"] == ref["sha256"] and s["reason"] in ("done","budget","ball_lost","success")
    assert type(s["terminal_success"]) is bool and int(s["terminal_success"]) == s["binary_success"]
    assert s["terminal_success"] == s["final"]["success"]
    for name in ("summary.json", "loaded.json", "turns.jsonl", "physical.jsonl"):
        checked(d / name, hashes[name])
    loaded = read(d / "loaded.json")
    assert loaded["train"] and not loaded["enabled"] and loaded["digest"] is None
    assert all(loaded[k] == s[k] for k in ("seed", "policy_seed", "snapshot", "gpu"))
    assert loaded["effective_seed"] == loaded["policy_seed"] and loaded["prefix_turns"] > 0
    turns = lines(d / "turns.jsonl")
    assert len(turns) == s["turns"] > 0
    assert len(list(d.glob("turn-*.pt"))) == len(turns)
    chunks = 0
    trials = []
    counts = Counter()
    alpha = job["alpha"]
    for i, t in enumerate(turns):
        assert t["turn"] == loaded["prefix_turns"] + i + 1
        name = f"turn-{t['turn']:04d}.pt"
        checked(d / name, hashes[name])
        assert not t["guarded"] and t["sampling"] == [.6, 20, .5, 0]
        first = not i or turns[i-1]["kind"] == "action"
        scan = first and chunks % 15 == 0
        assert t["scan"] == scan and t["gdn_scale"] == (alpha if scan else 1.)
        if scan:
            item = dict(k=chunks, alpha=alpha, **{k:t[k] for k in
                        ("route0", "route1", "sample0", "sample1", "flip", "sample_flip")})
            for before, after, flag in (("route0", "route1", "flip"), ("sample0", "sample1", "sample_flip")):
                assert {t[before], t[after]} <= {"action", "think", "done"}
                assert t[flag] == (t[before] == "action" and t[after] == "think")
                if alpha == 1.:
                    assert t[before] == t[after]
            trials.append(item)
        counts.update({k:t["channels"][k]["token_count"] for k in CHANNELS})
        if t["kind"] == "action":
            chunks += 1
    assert trials == s["trials"] and chunks == s["chunks"] <= job["horizon"]
    assert (turns[-1]["kind"] == "done") == (s["reason"] == "done")
    trace = lines(d / "physical.jsonl")
    assert len(trace) == chunks+1 and trace[-1]["settled"] == s["final"]
    live = []
    for k, obs in enumerate(trace[:-1]):
        assert obs["k"] == k and obs["alpha"] == (alpha if k % 15 == 0 else 1.)
        state = obs["live"]
        assert all(math.isfinite(state[name]) for name in ("z", "tilt", "dz"))
        assert state["safe"] == (state["inside_tray"] and not state["ball_dropped"]
                                 and not state["ball_lost_after_hold"])
        live.append(state)
    terminal = live.copy()
    if terminal and s["reason"] != "ball_lost":
        terminal[-1] = s["final"]
    score = branch_reward(terminal, ref["metrics"], job["horizon"], s["terminal_success"])
    assert all(math.isclose(score[k], s[k], abs_tol=1e-10) for k in ("reward","descent","survival"))
    # Compare the identical 40-block prefix of EVERY branch before the drain.
    # Never use a long branch's eventual reward, survival or terminal flag here.
    common = branch_reward(live[:40], ref["metrics"], 40, False)
    return dict(id=key, path=str(d), seed=seed, policy_seed=s["policy_seed"], alpha=alpha,
                horizon=s["horizon"], chunks=chunks, turns=len(turns), channels=dict(counts),
                reason=s["reason"], sha=s["sha"], manifest_sha256=sha(d / "shas.json"),
                trials=trials, terminal_success=s["terminal_success"], reward=s["reward"],
                survival=s["survival"], descent=s["descent"], live40_survival=common["survival"],
                live40_descent=common["descent"], live40_success=any(r["success"] for r in live[:40]))


def aggregate(values, scope, seed, alpha):
    common = scope == "live40"
    trials = [t for r in values for t in r["trials"] if not common or t["k"] < 40]
    result = dict(scope=scope, seed=seed, alpha=alpha, n=len(values), trials=len(trials),
                  horizons=" ".join(map(str, sorted({r["horizon"] for r in values}))))
    for name, key, flag in (("greedy", "route0", "flip"), ("sampled", "sample0", "sample_flip")):
        n = sum(t[key] == "action" for t in trials)
        f = sum(t[flag] for t in trials)
        result[name+"_action"] = n
        result[name+"_flips"] = f
        result[name+"_rate"] = f/n if n else None
    for key in ("survival", "descent"):
        v = [r["live40_"+key if common else key] for r in values]
        result[key+"_mean"] = st.mean(v)
        result[key+"_variance"] = st.pvariance(v)
    result["chunks_mean"] = st.mean(min(r["chunks"], 40) if common else r["chunks"] for r in values)
    result["terminal_successes"] = None if common else sum(r["terminal_success"] for r in values)
    result["live_successes"] = sum(r["live40_success"] for r in values) if common else None
    result["mean_reward"] = None if common else st.mean(r["reward"] for r in values)
    return result


def request_groups(rows, seeds, levels):
    # Do not choose by observed alignment error, reward, or measured speed.
    groups = {(seed, a):sorted((r for r in rows if r["seed"] == seed and r["alpha"] == a),
                                key=lambda x:x["policy_seed"]) for a in ALPHAS for seed in seeds}
    first = groups[seeds[0], .7]
    assert all(r["horizon"] == 140 for r in first)
    assert all(len(g)==4 for g in groups.values())
    chosen = [first]
    has_think = lambda g:any(r["channels"].get("think", 0) for r in g)
    if not has_think(first):
        # Prefer the same alpha, then other scanned soft levels. Explicitly
        # mark unsupported levels if the only text occurs in a stress test.
        for a in dict.fromkeys([.7, *sorted(levels, reverse=True), .5, .3, 1., 0.]):
            extra = next((groups[s,a] for s in seeds if has_think(groups[s,a])), None)
            if extra is not None:
                chosen.append(extra)
                break
    return chosen


def main(args):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    check(args.sha)
    assert all(re.fullmatch(r"[A-Za-z0-9_-]+", x) for x in (args.batch, args.tag))
    assert time.time() < args.deadline <= DEADLINE
    dest = P / "gate" / args.tag
    assert dest.resolve() == dest and not dest.exists()
    seen, snaps, errors = collect_receipts()
    seeds = sorted(snaps)[:2]
    resume = sorted(s for s,d in snaps.items() if d["ref"]["resume_test"])
    expected = [(a,s,r) for a in ALPHAS for s in seeds for r in range(4)]
    rows, missing = [], []
    queue = P / "queue" / args.batch
    present = {p.stem for p in (P / "done").glob(args.batch+"-*.json")}
    known = {f"{args.batch}-{i:03d}" for i in range(40)}
    if present-known:
        errors.append(dict(unexpected_ids=sorted(present-known)))
    if queue.exists():
        config = read(local(queue/"config.json"))
        assert config["gpus"] == "1" and config["count"] == 40
        for i, (alpha, seed, branch) in enumerate(expected):
            key = f"{args.batch}-{i:03d}"
            if key not in present:
                missing.append(key)
                continue
            try:
                job = read(local(queue/f"job-{i:03d}.json"))
                assert job["batch"] == args.batch and job["id"] == key and job["mode"] == "scan"
                assert job["seed"] == seed and job["policy_seed"] == 800000 + seed*10 + branch
                assert job["snapshot"] == snaps[seed]["path"] and job["alpha"] == alpha
                assert job["horizon"] == (140 if i<4 else 40)
                rows.append(scan_one(job, snaps))
            except (AssertionError, ValueError, KeyError, OSError, TypeError) as exc:
                errors.append(dict(id=key,error=repr(exc)))
    else:
        missing = sorted(known)
    scan = []
    for scope in ("live40","full"):
        for a in ALPHAS:
            for seed in ("all", *seeds):
                values = [r for r in rows if r["alpha"] == a and (seed == "all" or r["seed"] == seed)]
                if values:
                    scan.append(aggregate(values, scope, seed, a))
    eligible = len(seen) == 24 and len(snaps) >= 8 and bool(resume) and len(rows) == 40 and not errors
    pooled = {r["alpha"]:r for r in scan if r["scope"] == "live40" and r["seed"] == "all"}
    levels = [a for a in SOFT if eligible and all(pooled[a][name] is not None and pooled[a][name] < LIMIT
                                                 for name in ("greedy_rate","sampled_rate"))]
    chosen = request_groups(rows, seeds, levels) if eligible else []
    counts = {ch:sum(r["channels"][ch] for g in chosen for r in g) for ch in CHANNELS}
    info = dict(sha=args.sha, batch=args.batch, n_collected=len(seen), n_verified=len(snaps),
                verified_seeds=sorted(snaps), continuity=resume, scan_seeds=seeds, n_scan=len(rows),
                missing=missing, errors=errors, launch_check=eligible, levels=levels, probability=.5,
                gate_pass=None, scan=scan, episodes=rows, backward_groups=1 if chosen else 0,
                replay_ids=[[r["id"] for r in g] for g in chosen], replay_counts=counts,
                soft_think_count=sum(r["channels"]["think"] for g in chosen for r in g if r["alpha"] in levels),
                note="Request only. Stage 1 also needs safe levels and all Gate 0A runtime tests. "
                     "Levels use pooled live40 rates <.15 among original-action trials, greedy and sampled. "
                     "Live40 uses pre-drain physics from up to 40 actions and intervention indices <40. "
                     "Full includes settlement under the logged stop rule and mixes 140/40 caps at alpha .7. "
                     "Population variances are descriptive, with only two independent snapshots.")
    guard()
    dest.mkdir(parents=True)
    cols = ("scope seed alpha n trials horizons greedy_action greedy_flips greedy_rate "
            "sampled_action sampled_flips sampled_rate survival_mean survival_variance "
            "descent_mean descent_variance chunks_mean terminal_successes live_successes mean_reward").split()
    with (dest/"scan.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(scan)
    info["scan_sha256"] = sha(dest/"scan.csv")
    put(dest/"gate.json", info)
    if eligible:
        assert time.time() < args.deadline
        put(dest/"request.json",dict(stage="gate", arm="B", iteration=0, window_turns=args.window_turns,
                  previous=None, out=str(dest/"update"), deadline=args.deadline, backward_groups=1,
                  groups=[[r["path"] for r in g] for g in chosen]))
    print("SCAN_GATE", {k:v for k,v in info.items() if k not in ("episodes","scan","missing","note")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    parser.add_argument("batch")
    parser.add_argument("tag")
    parser.add_argument("--window-turns", "--window", type=int, choices=(2,4), default=2)
    parser.add_argument("--deadline", type=float, default=DEADLINE)
    main(parser.parse_args())
