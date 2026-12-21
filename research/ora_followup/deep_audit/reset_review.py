"""Matched follow-through at the first intervention, offline on Amax.

Every Base comparison uses exactly the first reset's observation and clock.
Keep a new aggregate pinch, a new pinch of a previously released incorrect
cube, a restored cube, and final episode success as separate observations.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import csv_file, lines, public, split
from design import BAG, MIR, RESET, REVISION, ROOT, ROT, SPLITS, audit, mark, prior, read, sha, verify_host
from phases import HOLD, _frames, _Grasps

ARMS = ("base", "reset", "reset_diag")
GRID = (ROT, MIR)
BODIES = [f"s30a_grid_ans{i}" for i in range(3)]


def load(job):
    arm, task, seed = job
    legacy = task == BAG and arm == "base" and seed < 5
    ticket = {} if legacy else read(mark(job))
    p = prior(job) if legacy else Path(ticket["path"])
    if not legacy:
        assert tuple(ticket["job"]) == job and p.resolve(strict=True).is_relative_to(ROOT/"attempts")
    names = ["summary.json", "episode_trace.jsonl", "captures.jsonl", "text_turns.json"]
    if task in GRID:
        names.append("physics_trace.jsonl.gz")
    if arm != "base":
        names.append("policy_text.jsonl")
    if (p/"interventions.jsonl").is_file():
        names.append("interventions.jsonl")
    hashes = {name:sha(p/name) for name in names}
    if not legacy:
        assert all(ticket["files"][n] == h for n,h in hashes.items())
    s = read(p/"summary.json")
    assert (s["arm"],s["task"],s["seed"],s["base_revision"]) == (*job,REVISION)
    rec = audit.read_trace(p,s)
    events = list(lines(p/"interventions.jsonl")) if "interventions.jsonl" in names else []
    resets = [e for e in events if e.get("channel") == "fresh_session"]
    return dict(p=p, s=s, rec=rec, resets=resets, matched=ticket.get("match"),
                source=dict(job=job, commit=s["commit"], path=str(p), files=hashes,
                            ticket=None if legacy else sha(mark(job))))


def placement(m):
    oh, credits = m["placement_overhang_m"], m["placement_credit"]
    ok = [o <= 1e-9 and c > 0 for o,c in zip(oh,credits,strict=True)]
    assert len(ok) == 3 and sum(ok) == m["num_placed"]
    return ok


def grid(x, key, k, cap):
    geo = x["rec"]["geometry"]["initial"]["objects"]
    assert [o["body"] for o in geo] == BODIES
    diagnosis = x["resets"][0]["text"] if x["resets"] else ""
    named = diagnosis.split(" layout: ")[-1].rstrip(".").split(", ") if " layout: " in diagnosis else []
    colors = [o["label"].removesuffix(" cube") for o in geo]
    assert set(named) <= set(colors)
    study, prev = _Grasps(), None
    n = x["s"]["chunks"]
    boundary, held, after = {}, {}, {}
    max_diff_mm = 0.
    for row in _frames(x["p"]/"physics_trace.jsonl.gz", n):
        if prev is None:
            header = row["meta"]
            assert header["bodies"] == {b:b+"_joint" for b in BODIES}
            assert (header["task"],header["seed"]) == (key["task"],key["seed"])
        row["table_z"] = header["table_z_m"]
        study.observe(row, prev)
        prev = row
        if row["phase"] != "chunk_end":
            continue
        i, m = row["chunk"], row["metrics"]
        state = placement(m)
        if i >= k:
            after[i] = state
        if i in (k-1,k,n):
            boundary[i] = m
            held[i] = [any(row["objects"][b]["grasps"].values()) for b in BODIES]
            for b,oh in zip(BODIES,m["placement_overhang_m"],strict=True):
                max_diff_mm = max(max_diff_mm, 1000*abs(row["objects"][b]["overhang_m"]-oh))
    runs = study.close(prev,key["task"],{}, {})
    at = placement(cap)
    same = all(cap[f] == boundary[k-1][f] for f in ("placement_overhang_m","placement_credit","num_placed"))
    out = []
    for idx,b in enumerate(BODIES):
        episodes = [e for e in runs if e["body"] == b and e["kind"] == "grasp"]
        prior_runs = [e for e in episodes if e["loss"] and e["loss"]["chunk"] < k]
        later = [e for e in episodes if e["t_grasp"]["chunk"] > k]
        changed_inflight = any(e["t_grasp"]["chunk"] == k or (e["loss"] and e["loss"]["chunk"] == k)
                               for e in episodes)
        last = prior_runs[-1] if prior_runs else None
        released = bool(last and not held[k-1][idx])
        eligible = not at[idx] and released
        strict = bool(eligible and last["t_pre_release"] and not changed_inflight and
                      not held[k][idx] and not after[k][idx])
        regained = [i for i,v in after.items() if i > k and v[idx]]
        t = later[0]["t_grasp"]["chunk"] if later else None
        out.append(dict(**key, body=b, color=colors[idx], named=colors[idx] in named,
            capture_placed=at[idx], capture_overhang_mm=1000*cap["placement_overhang_m"][idx],
            capture_credit=cap["placement_credit"][idx], capture_matches_previous_score=same,
            max_physics_score_delta_mm=max_diff_mm, held_at_previous_end=held[k-1][idx],
            prior_loss=last["loss"]["chunk"] if last else None,
            prior_open_command=bool(last and last["t_pre_release"]), released_before=released,
            held_at_inflight_end=held[k][idx], inflight_change=changed_inflight,
            placed_at_inflight_end=after[k][idx], eligible=eligible, first_later_pinch=t,
            same_cube_regrasp=bool(eligible and later), strict_eligible=strict,
            strict_regrasp=bool(strict and later),
            first_later_placed=regained[0] if regained else None,
            placed_after_regrasp=bool(eligible and later and any(i >= t for i in regained)),
            later_placed_then_lost=bool(not at[idx] and regained and not after[n][idx]),
            terminal_placed=after[n][idx], terminal_recovered=not at[idx] and after[n][idx],
            recovered_after_inflight=not at[idx] and not after[k][idx] and after[n][idx],
            terminal_regression=at[idx] and not after[n][idx]))
    return out


def sessions(x, key):
    turns = [r for r in lines(x["p"]/"policy_text.jsonl") if not r["chat"] and r["session_index"]]
    result = []
    for leg,e in enumerate(x["resets"],1):
        texts = [r for r in turns if r["session_index"] == leg]
        assert e["session_index"] == leg and e["old_session_released"] and e["after"]["turns"] == 0
        hi = x["resets"][leg]["chunk"] if leg < len(x["resets"]) else x["s"]["chunks"]
        first = texts[0] if texts else {}
        result.append(dict(**key, leg=leg, trigger=e["trigger"], chunk=e["chunk"],
            observation_seq=e["observation_seq"], new_actions=hi-e["chunk"],
            first_kind=first.get("kind"), forced=first.get("forced"),
            first_rng_turn=first.get("rng_turn"), first_output_tokens=len(first.get("token_ids",[])),
            streamed_segments=sum(r["streamed_as_text"] for r in texts),
            stop_segments=sum(r["kind"]=="done" for r in texts),
            old_kv=len(e["before"]["kv_lengths"]), old_gdn=len(e["before"]["conv_elements"]),
            old_released=e["old_session_released"], new_kv_tokens=sum(e["after"]["kv_lengths"]),
            new_gdn_elements=e["after"]["gdn_tensor_elements"]))
    return result


def compare(task, seed, data):
    trials = {a:load((a,task,seed)) for a in ARMS}
    data["sources"].extend(x["source"] for x in trials.values())
    controls = trials["base"]
    signatures = [(e["trigger"],e["chunk"]) if e else None for e in
                  (next(iter(trials[a]["resets"]),None) for a in ARMS[1:])]
    if not signatures[0] or signatures[0] != signatures[1]:
        data["unmatched"].append(dict(task=task,seed=seed,signatures=signatures))
        return
    trigger, k = signatures[0]
    assert k >= 2
    signatures = set()
    caps = {}
    for a,x in trials.items():
        c, = [c for c in lines(x["p"]/"captures.jsonl") if c["chunk"] == k]
        caps[a] = c["metrics"]
        placement_fields = audit.subset(caps[a],("placement_overhang_m","placement_credit","num_placed"))
        signatures.add(audit.signed([x["rec"]["states"][k],c["rgb_sha256"],placement_fields]))
    aligned = len(signatures) == 1 and all(trials[a]["matched"] for a in ARMS[1:])
    for a,x in trials.items():
        key = dict(**public((a,task,seed)), trigger_type=trigger, first_k=k, aligned=aligned,
                   base_success=controls["s"]["success"])
        n = x["s"]["chunks"]
        p = audit.process(x["rec"], k, n)
        opportunities = n-k
        complete = p["grasp_observations"] == opportunities
        row = dict(**key, success=x["s"]["success"], new_actions=opportunities,
                   score_count=p["grasp_observations"], any_success_later=bool(p["success_chunks"]),
                   new_grasp=bool(p["new_grasp_chunks"]) if complete or p["new_grasp_chunks"] else None,
                   prior_then_any=bool(p["grasp_after_prior_release"]) if complete or
                       p["grasp_after_prior_release"] else None)
        if a != "base":
            segments = sessions(x,key)
            data["sessions"].extend(segments)
            row.update(legs=len(segments), streamed=any(e["streamed_segments"] for e in segments),
                       first_leg_no_actions=not segments[0]["new_actions"])
        if task in GRID:
            objs = grid(x,key,k,caps[a])
            data["objects"].extend(objs)
            row["capture_matches_previous_score"] = all(o["capture_matches_previous_score"] for o in objs)
            for field in ("eligible","same_cube_regrasp","strict_eligible","strict_regrasp","placed_after_regrasp",
                          "terminal_recovered","recovered_after_inflight","terminal_regression","later_placed_then_lost"):
                row[field] = sum(o[field] for o in objs)
            row["previously_placed"] = sum(o["capture_placed"] for o in objs)
        data["episodes"].append(row)
        print("FOLLOW",task,seed,a,trigger,k,opportunities,row.get("same_cube_regrasp"),flush=True)


def totals(rows):
    for task in (*RESET,"grid","all"):
        tasks = GRID if task=="grid" else RESET if task=="all" else (task,)
        for label,seeds in SPLITS.items():
            for trigger in ("done","budget40","all"):
                for arm in ARMS:
                    sub = [r for r in rows if r["aligned"] and r["task"] in tasks and r["arm"] == arm
                           and (trigger == "all" or r["trigger_type"] == trigger) and r["seed"] in seeds]
                    if not sub:
                        continue
                    result = dict(task=task,arm=arm,privileged=arm=="reset_diag",split=label,trigger=trigger,
                        n=len(sub), actions=sum(r["new_actions"] > 0 for r in sub),
                        wins=sum(r["success"] and not r["base_success"] for r in sub),
                        losses=sum(not r["success"] and r["base_success"] for r in sub),
                        base_success=sum(r["base_success"] for r in sub))
                    for field in ("streamed","new_grasp","prior_then_any","eligible","same_cube_regrasp","strict_eligible",
                                  "strict_regrasp","placed_after_regrasp","terminal_recovered",
                                  "recovered_after_inflight","previously_placed","terminal_regression","later_placed_then_lost"):
                        observed = [r for r in sub if r.get(field) is not None]
                        if observed:
                            result[field+"_n"] = len(observed)
                            result[field+"_yes"] = sum(bool(r[field]) for r in observed)
                    if task in (*GRID,"grid"):
                        result["eligible_with_actions"] = sum(bool(r["eligible"] and r["new_actions"]) for r in sub)
                    yield result


def run():
    fd = verify_host()
    assert fd >= 0 and shutil.disk_usage(ROOT).free > 100<<30
    data = {k:[] for k in ("episodes","sessions","objects","unmatched","sources","skipped")}
    for task in RESET:
        for seed in range(10):
            tickets = [mark((a,task,seed)) for a in ARMS[1:]]
            if all(f.with_suffix(".skip").exists() for f in tickets):
                data["skipped"].append(dict(task=task,seed=seed,split=split(seed)))
            else:
                assert all(f.exists() for f in tickets)
                compare(task,seed,data)
    dest = ROOT/f"reset-review-{time.time_ns()}"
    dest.mkdir()
    data["totals"] = list(totals(data["episodes"]))
    for k in ("episodes","sessions","objects","totals"):
        csv_file(dest/f"reset_{k}.csv",data.pop(k))
    audit.save(dest/"reset_sources.json",dict(**data,revision=REVISION,commit=os.environ["PROBE_SHA"],
        notes=["Only first matched trigger per seed, retaining second-session outcomes. Exclude unmatched prefixes from totals.",
               "A natural stop gives Base no opportunity, a budget trigger can leave Base actions. Count only chunks > k.",
               "New grasp = total count 0 to positive. Prior then any does not require the same body.",
               f"Grid eligibility = not placed at start(k), antipodal pinch >= {1000*HOLD:g} ms lost before k and free at k-1.",
               "Strict also requires prior opening, no intervening stable transition in k, still free and unplaced at end(k).",
               "Terminal recovery compares final score to capture, even if k itself restored placement. Check recovery after k separately.",
               "Strict eligibility conditions on end(k), potentially affected by interpolation. Use it as a sensitivity check only.",
               "Episodes are the statistical units. For same-cube regrasp use eligible_yes, also show eligible_with_actions.",
               "Coordinates or text generation never count as evidence of correct planning. A streamed segment can be empty."]))
    with (dest/"SHA256SUMS").open("x") as f:
        for path in sorted(dest.glob("reset_*")):
            print(sha(path),path.name,sep="  ",file=f)
    print("RESET_REVIEW_DONE",dest,sha(dest/"SHA256SUMS"),flush=True)


if __name__ == "__main__":
    run()
