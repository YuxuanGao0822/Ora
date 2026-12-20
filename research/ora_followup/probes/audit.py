"""Read-only episode audit on Amax. Call inside the locked probe worker.

Run from ORA_RUNTIME with --out followup-02-probes/<new-audit-directory>.
Optional --labels is a reviewed copy of coding_template.json. Raw turns include
the measured policy's text only. No text is re-tokenized or sent to the policy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import time


RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
ROOT = RT / "followup-02-probes"
HIST = RT / "results/abc-bf16-v2"
DONE = 252173
REVISION = "88b958391af7f29bcbbd166727d104d45391b713"
ROT, MIR, ROD, BAG, OFFSET = ("reasoning_pnp_" + t for t in (
    "a_rotate_90", "a_mirror_image", "c_build_target_length", "d_knapsack", "a_copy_offset"))
DISH = "load_plates_into_dish_rack"
S2 = (ROT, MIR, ROD, BAG)
S1 = (*S2, DISH)
S3 = (ROT, MIR, OFFSET, ROD)
CONFIG = ("suite", "task", "seed", "chunk_budget", "policy_seed", "backend", "sim_clock",
          "preset", "camera_shapes", "image_quality", "decode_options")
OUTCOME = ("success", "chunks", "termination_reason", "reasoning_turns")
KEYS = ("success", "goal_satisfied_now", "released", "num_grasped", "num_placed",
        "selected_mm", "target_mm", "connected_mm", "bars_in_lane", "chain_ok",
        "endpoints_aligned", "supported", "outside_bars", "selected_weight",
        "capacity", "overweight", "selected_score", "placed_score", "optimum",
        "num_plates_in_rack", "num_upright_plates_in_rack", "placement_success",
        "upright_success", "precision_30mm_success", "precision_15mm_success",
        "precision_5mm_success", "episode_done")
CODING = {
    "a": "开局规划中明确出现与任务规则或可核验场景相矛盾的关系、数值或目标。",
    "b": "初始规划有正确的具体目标或约束，随后在未满足条件时主动停止或明确声称完成。",
    "c": "明确识别尚存的具体错误，之后确有新的执行机会并尝试但未修复。若之后又误报完成，另记为混合。",
    "unknown": "缺证、其他、混合或无法区分。只见提前结束、夹爪运动或文字关键词均不足以判类。",
}


def dump(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def read(p):
    return json.loads(p.read_bytes())


def save(p, x):
    with p.open("x", encoding="utf-8") as f:
        json.dump(x, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def subset(d, keys):
    return {k: d[k] for k in keys if k in d}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def signed(x):
    """Compare exact logged numeric arrays, including order and sign of zero."""
    return hashlib.sha256(dump(x).encode()).hexdigest()


def metric_getter(prompt):
    match = re.search(r"knapsack capacity is (\d+)\b", prompt, flags=re.I)

    def collect(m):
        v = subset(m, KEYS)
        if match and m.get("selected_weight") is not None:
            v["capacity"] = int(match[1])
            v["overweight"] = m["selected_weight"] > v["capacity"]
        return v

    return collect


def history(suite, task, seed, row):
    f = HIST / suite / task / f"seed-{seed:03d}.json"
    if not f.is_file():
        return {"path": str(f), "missing": True}
    old = read(f)
    check((old.get("suite", suite), old["task"], old["seed"]) == (suite, task, seed), "history ID")
    return dict(path=str(f), sha256=sha(f), original=subset(old, OUTCOME),
                changed=[k for k in OUTCOME if old.get(k) != row[k]],
                config_changed=[k for k in (*CONFIG, "prompt") if old.get(k) != row.get(k)])


def read_trace(p, row):
    actions, states, images, scores = {}, {}, {}, {}
    motion, token_counts = {}, {}
    turns, chats, stops, geom, handshakes = {}, set(), [], {}, []
    n = row["chunks"]
    metric = metric_getter(row["prompt"])
    trace = hashlib.sha256()
    with (p / "episode_trace.jsonl").open("rb") as stream:
        for line in stream:
            trace.update(line)
            e = json.loads(line)
            check(all(e[key] == row[key] for key in ("arm", "task", "suite", "seed")), "trace identity")
            kind, i, tid = e["turn_type"], e.get("chunk_idx"), e.get("turn_id")
            if kind == "verified":
                handshakes.append(e["model"])
            if kind == "capture" and e["phase"] in ("initial", "start"):
                check(i not in states, "duplicate capture")
                states[i] = signed([e["q14"], e["state20"]])
                if e.get("rgb_sha256"):
                    images[i] = e["rgb_sha256"]
            if kind == "capture" and e.get("eef_delta_norm_m") is not None:
                # Displacement between start(i) and the next capture. An early drain can
                # leave the last action with no subsequent image. Expose this denominator.
                # A budget's sequential final capture spans the last two actions.
                # Key each displacement by the first action that contributes to it.
                window = i - 1
                if window > 0:
                    motion[window] = e["eef_delta_norm_m"]
            if kind == "action":
                check(i == len(actions) + 1, "action order")
                actions[i] = signed([e["action_tokens"], e["actions"]])
                token_counts[i] = len(e["action_tokens"])
            if kind == "chunk_end":
                check(i == len(scores) + 1, "chunk order")
                scores[i] = metric(e["env_submetrics_dict"])
            if kind == "geometry":
                geom[e["phase"]] = e["geometry"]
            if kind == "prompt_update":
                chats.add(tid)
            if kind in ("text_delta", "text_done"):
                check(tid is not None, "unattributed text")
                t = turns.setdefault(tid, dict(turn_id=tid, observation_seq=e["observation_seq"],
                    frame_id=e.get("frame_id"), actions_sent=len(actions), chat=tid in chats,
                    text="", token_ids=[], deltas=0, text_done=False))
                check(not t["text_done"] and t["observation_seq"] == e["observation_seq"], "text order")
                if kind == "text_delta":
                    check(i == len(actions), "text delta offset")
                    t["text"] += e["text"]
                    t["token_ids"].extend(e["token_ids"])
                    t["deltas"] += 1
                else:
                    t["text_done"] = True
            if kind == "episode_closed":
                stops.append(dict(actions_sent=len(actions), **subset(e, (
                    "reason", "token_id", "turn_id", "observation_seq", "frame_id"))))
    check(handshakes == ["ora-bf16-" + REVISION], "no verified BF16 handshake")
    check(len(actions) == n == len(scores) and 0 in states, "incomplete trajectory")
    check(all(i in states for i in range(n)), "missing policy capture")
    initial_rgb = [sha(p / "frames" / f"0000-initial-{side}.jpg") for side in ("top", "left", "right")]
    check(images.get(0) == initial_rgb, "initial JPEG hash")
    expected_text = [dict(chunk_idx=t["actions_sent"], **subset(t, (
        "turn_id", "observation_seq", "frame_id", "text", "token_ids"))) for t in turns.values() if t["deltas"]]
    check(expected_text == read(p / "text_turns.json"), "text delta / turn mismatch")
    captures = {}
    with (p / "captures.jsonl").open("rb") as f:
        for ln in f:
            c = json.loads(ln)
            i = c["chunk"]
            check(i not in captures and images[i] == c["rgb_sha256"], "capture hash or identity")
            captures[i] = metric(c["metrics"])
    check(captures.keys() == states.keys(), "capture count")
    return dict(actions=actions, states=states, rgbs=images, scores=scores, turns=list(turns.values()),
                token_counts=token_counts, motion=motion,
                stops=stops, geometry=geom, captures=captures, trace_sha256=trace.hexdigest())


def frame_context(rec, k):
    # At the policy decision for frame start(k), k is committed but still in flight.
    # The recorded end of k is a retrospective outcome, not evidence of what it saw.
    return dict(actions_sent=k, last_completed_index=k - 1 if k >= 2 else None,
                capture_metrics=rec["captures"].get(k), prior_chunk_end=rec["scores"].get(k - 1),
                in_flight_chunk_end=rec["scores"].get(k))


def process(rec, k, n):
    """Count events only on actions issued after the trigger at start(k)."""
    scores = rec["scores"]
    block = [scores[i] for i in range(k + 1, n + 1)]
    peaks = {j: max(v[j] for v in block if v.get(j) is not None)
             for j in ("num_placed", "connected_mm", "num_upright_plates_in_rack")
             if any(v.get(j) is not None for v in block)}
    starts = [i for i in range(k + 1, n + 1) if scores.get(i - 1, {}).get("num_grasped") == 0
              and (scores[i].get("num_grasped") or 0) > 0]
    first_grip = next((i for i, x in scores.items() if (x.get("num_grasped") or 0) > 0), None)
    regrips = [i for i in starts if first_grip is not None and i > first_grip]
    # E.g., higher value with too much weight is not progress.
    light = [v["placed_score"] for v in block if v.get("overweight") is False
             and v.get("placed_score") is not None]
    motion = [v for i, v in rec["motion"].items() if i > k]
    return dict(new_chunks=n - k, peak=peaks, grasp_observations=sum("num_grasped" in v for v in block),
                action_tokens=sum(count for i, count in rec["token_counts"].items() if i > k),
                motion_intervals=len(motion), eef_displacement_sum_lr_m=(
                    [round(sum(v[side] for v in motion), 6) for side in (0, 1)] if motion else None),
                low_motion_lt_2mm=sum(max(v) < .002 for v in motion),
                new_grasp_chunks=starts, grasp_after_prior_release=regrips,
                max_placed_score_within_capacity=max(light, default=None),
                overweight_observations=sum("overweight" in v for v in block),
                overweight_count=sum(v.get("overweight") is True for v in block),
                success_chunks=sum(v.get("success") is True for v in block))


def coordinate_use(rec, attempts):
    geo = rec["geometry"]
    # Detect exact coordinate pairs only in model output, never the injected prompt.
    mentions = defaultdict(list)
    for t in rec["turns"]:
        for x, y in re.findall(r"[\[(]\s*(\d{1,4})\s*,\s*(\d{1,4})\s*[\])]", t["text"]):
            mentions[int(x), int(y)].append(t["turn_id"])
    stop_mentions = defaultdict(list)
    for t in attempts:
        for x, y in re.findall(r"[\[(]\s*(\d{1,4})\s*,\s*(\d{1,4})\s*[\])]", t["text"]):
            stop_mentions[int(x), int(y)].append(t["rng_turn"])
    matches = []
    for obj in geo.get("initial", {}).get("objects", []):
        if not obj.get("target_2d"):
            continue
        for field in ("point_2d", "path_2d" if obj.get("path_2d") else "target_2d"):
            value = obj.get(field)
            if value:
                for xy in (value if field == "path_2d" else [value]):
                    matches.append(dict(label=obj["label"], field=field, xy=xy,
                                        stop_rng_turns=sorted(set(stop_mentions.get(tuple(xy), []))),
                                        turn_ids=sorted(set(mentions.get(tuple(xy), [])))))
    return dict(targets=matches, matched=sum(bool(r["turn_ids"]) for r in matches),
                terminal_errors=geo.get("terminal", {}).get("errors", {}))


def episode(arm, suite, task, seed, p):
    f = p / "summary.json"
    r = read(f)
    check((r["arm"], r["suite"], r["task"], r["seed"]) == (arm, suite, task, seed), "identity")
    check(r["hello_verified"] and r["base_revision"] == REVISION and r["stride"] == 16 and
          r["commit"] == r["revisions"]["ora"], "identity or capture configuration")
    check(r["trace_matches_worker"] and (r["status"] == "complete" or (
        r["termination_reason"] == "token_limit" and not r["success"])), "invalid trial")
    check(0 <= r["chunks"] <= r["chunk_budget"] == (768 if suite == "abc_crank" else 1152), "budget")
    check(r.get("policy_seed") == (None if suite == "abc_crank" else 10000 + seed), "policy seed")
    check(r["backend"] == "Transformers BF16 SDPA" and r["sim_clock"] == "lockstep" and
          r["preset"] == "abc-sim" and r["image_quality"] == 85 and r["camera_shapes"] == [[450, 600, 3]] * 3
          and r["decode_options"] == dict(text_temperature=0, text_top_k=10, action_temperature=0.05,
                                           action_top_k=25), "backend or preset")
    rec = read_trace(p, r)
    if task in S3:
        check("initial" in rec["geometry"] and "terminal" in rec["geometry"], "missing geometry")
    log = p / "interventions.jsonl"
    events = [json.loads(line) for line in log.read_bytes().splitlines()] if log.exists() else []
    attempts = [e for e in events if e["event"] == "stop_attempt"]
    triggers = [e for e in events if e["event"] == "intervention"]
    done = [e for e in triggers if e["trigger"] == "done"]
    mid = [e for e in triggers if e["trigger"] == "budget40"]
    check(len(done) <= 2 and all(e["token_id"] == DONE for e in done), "done count or token")
    check(len(mid) <= 1 and (not mid or (arm == "oracle" and mid[0] == triggers[0])), "budget trigger")
    check(arm != "base" or not triggers, "base changed")
    check(arm != "spatial" or (len(triggers) == 1 and triggers[0]["trigger"] == "opening"), "opening")
    check(all(e["token_id"] == e["token_ids"][-1] == DONE for e in attempts), "unexpected stop token")
    def key(e):
        return e["chunk"], e["observation_seq"]

    metric = metric_getter(r["prompt"])
    for e in attempts + triggers:
        check((e["arm"], e["task"], e["seed"]) == (arm, task, seed), "policy event identity")
        check(metric(e["metrics"]) == rec["captures"].get(e["chunk"]), "stale intervention metrics")
    check([key(e) for e in attempts if e["rejected"]] == [key(e) for e in done], "unmatched rejected stop")
    n = r["chunks"]
    details = []
    for e in triggers:
        k = e["chunk"]
        check(e["arm"] == arm and 0 <= k <= n and k in rec["states"], "trigger identity")
        check(e["privileged"] == (arm in ("spatial", "oracle")), "privileged arm")
        if e["trigger"] == "budget40":
            check(k == (2 * r["chunk_budget"] + 4) // 5 and e["metrics"]["success"] is False, "40% timing")
        if arm == "spatial":
            check(k == 0 and e["text"] == rec["geometry"]["initial"]["prompt"], "grounding content")
        details.append(dict(event=e, **frame_context(rec, k), following=process(rec, k, n)))
    model_turns = [t for t in rec["turns"] if not t["chat"]]

    def compact(t):
        return {key: value for key, value in t.items() if key != "token_ids"} if t else None

    voiced = [t for t in model_turns if t["text"].strip()]
    closed = [s for s in rec["stops"] if s["reason"] == "task_done" and s["token_id"] == DONE]
    accepted = [e for e in attempts if not e["rejected"]]
    check([(s["actions_sent"], s["observation_seq"]) for s in closed] == [key(e) for e in accepted],
          "unmatched accepted stop")
    before = None
    if closed:
        stop = closed[-1]
        previous = next((t for t in reversed(voiced) if t["turn_id"] <= stop["turn_id"]), None)
        before = dict(event=stop, text_turn=compact(previous), generated_stop_segment=accepted[-1],
                      same_turn=previous is not None and previous["turn_id"] == stop["turn_id"],
                      same_frame=previous is not None and previous["frame_id"] == stop.get("frame_id"),
                      context=frame_context(rec, stop["actions_sent"]))
    result = dict(arm=arm, suite=suite, task=task, seed=seed, **subset(r, OUTCOME),
        config=subset(r, CONFIG), prompt=r["prompt"], revisions=r["revisions"], elapsed_s=r["elapsed_seconds"],
        base_revision=r["base_revision"], commit=r["commit"], probe_sha256=r["probe_sha256"],
        stop_source=r.get("stop_source"), episode_closed=rec["stops"], before_252173=before,
        stop_attempts=attempts,
        turns_with_delta=sum(t["deltas"] > 0 for t in model_turns),
        non_chat_text_done=sum(t["text_done"] for t in model_turns),
        initial=compact(next((t for t in voiced if t["actions_sent"] == 0), None)),
        last=compact(voiced[-1]) if voiced else None,
        final=metric_getter(r["prompt"])(r["metrics"]), geometry=rec["geometry"],
        process=process(rec, 0, n), interventions=details, first_trigger=triggers[0]["trigger"] if triggers else None,
        coordinates=coordinate_use(rec, attempts), summary=str(f), summary_sha256=sha(f),
        trace_sha256=rec["trace_sha256"], intervention_sha256=sha(log) if log.exists() else None,
        captures_sha256=sha(p / "captures.jsonl"), text_turns_sha256=sha(p / "text_turns.json"))
    if arm == "base":
        result["history"] = history(suite, task, seed, r)
    rec["result"] = result
    return rec


def compare_prefix(base, arm):
    """Use the first intervention only. Subsequent trigger timings are endogenous."""
    a, b = base["result"], arm["result"]
    event = b["interventions"][0]["event"] if b["interventions"] else None
    k = event["chunk"] if event else b["chunks"]
    last_capture = k if event else max(arm["states"])
    stop = (a["before_252173"] or {}).get("event", {})
    done_expected = same_attempt = None
    if event and event["trigger"] == "done":
        done_expected = (k == stop.get("actions_sent")
                         and event["observation_seq"] == stop.get("observation_seq"))
        if a["stop_attempts"] and b["stop_attempts"]:
            same_attempt = all(a["stop_attempts"][0][field] == b["stop_attempts"][0][field]
                               for field in ("text", "token_ids", "rng_turn", "chunk", "observation_seq"))
        else:
            same_attempt = False

    def differences(key, expected):
        return [i for i in expected if i not in base[key] or i not in arm[key]
                or base[key][i] != arm[key][i]]

    def text_before(record):
        # At intervention observation the route itself may be changed. Do not
        # compare the altered/generated turn with the original stop decision.
        return [(t["observation_seq"], t["turn_id"], t["text"], t["token_ids"])
                for t in record["turns"] if not event or t["observation_seq"] < event["observation_seq"]]

    changed = {
        "actions": differences("actions", range(1, k + 1)),
        "states": differences("states", range(last_capture + 1)),
        "rgb": differences("rgbs", range(last_capture + 1)),
        "capture_metrics": differences("captures", range(last_capture + 1)),
        "scores": differences("scores", range(1, k if event else k + 1)),
    }
    prefix_lengths = True if event else (
        b["chunks"] == a["chunks"] and max(base["states"]) == last_capture)
    text_equal = text_before(base) == text_before(arm)
    config_mismatch = [key for key in CONFIG if a["config"].get(key) != b["config"].get(key)]
    if b["arm"] != "spatial" and a["prompt"] != b["prompt"]:
        config_mismatch.append("prompt")
    aligned = (not any(changed.values()) and text_equal and prefix_lengths and
               done_expected is not False and same_attempt is not False and not config_mismatch)
    return dict(verified=aligned, config_mismatch=config_mismatch, through_action=k,
                same_probe_hashes=a["probe_sha256"] == b["probe_sha256"],
                through_capture=last_capture, initial_state_equal=0 not in changed["states"],
                initial_rgb_equal=0 not in changed["rgb"], unequal_or_missing=changed,
                same_text_ids_before_observation=text_equal, done_at_base_stop=done_expected,
                same_first_stop_tokens_and_rng=same_attempt,
                unexposed_length_equal=prefix_lengths if event is None else None)


def pair(base, other):
    a, b = base["result"], other["result"]
    prefix = compare_prefix(base, other)
    events = b["interventions"]
    early = events[0] if events else {}
    e = early.get("event", {})
    post = early.get("following", {})
    k = e.get("chunk")
    seq = e.get("observation_seq")
    result = dict(task=b["task"], seed=b["seed"], arm=b["arm"], privileged=b["arm"] in ("spatial", "oracle"),
        prefix_verified=prefix["verified"], initial_state_equal=prefix["initial_state_equal"],
        initial_rgb_equal=prefix["initial_rgb_equal"], trigger=b["first_trigger"], first_trigger_action=k,
        done_at_base_stop=prefix["done_at_base_stop"], same_first_stop=prefix["same_first_stop_tokens_and_rng"],
        trigger_count=len(events),
        first_injected_tokens=len(e.get("token_ids") or []) if e else None,
        done_interceptions=sum(t["event"]["trigger"] == "done" for t in events),
        injected_tokens=sum(len(t["event"].get("token_ids") or []) for t in events),
        turns_from_trigger_observation=sum(seq is not None and t["observation_seq"] >= seq
                                           for t in other["turns"] if t["deltas"]),
        after_new_chunks=post.get("new_chunks"), after_grasp_observations=post.get("grasp_observations"),
        after_grasp_starts=len(post["new_grasp_chunks"]) if post.get("grasp_observations") else None,
        after_regrasps=len(post["grasp_after_prior_release"]) if post.get("grasp_observations") else None,
        after_max_placed=post.get("peak", {}).get("num_placed"),
        after_max_connected_mm=post.get("peak", {}).get("connected_mm"),
        after_max_score_within_capacity=post.get("max_placed_score_within_capacity"),
        before=bool(a["success"]), after=bool(b["success"]), win=not a["success"] and b["success"],
        loss=a["success"] and not b["success"], delta_wall_s=round(b["elapsed_s"] - a["elapsed_s"], 3))
    for side, rec in (("base", a), ("arm", b)):
        fields = dict(chunks=rec["chunks"], elapsed_s=round(rec["elapsed_s"], 3), stop=rec["stop_source"],
            reason=rec["termination_reason"], turns=rec["reasoning_turns"],
            coordinates_mentioned=rec["coordinates"]["matched"],
            **subset(rec["final"], ("num_placed", "connected_mm", "selected_mm", "target_mm", "chain_ok",
                    "placed_score", "optimum", "selected_weight", "capacity", "overweight")),
            **subset(rec["coordinates"]["terminal_errors"], ("mean_distance_mm", "mean_axis_deg")))
        result.update({side + "_" + key: value for key, value in fields.items()})
    return dict(summary=result, prefix=prefix)


def group(rows):
    anchored = [r for r in rows if r["prefix_verified"]]
    return dict(n=len(rows), base=sum(r["before"] for r in rows), tested=sum(r["after"] for r in rows),
                wins=sum(r["win"] for r in rows), losses=sum(r["loss"] for r in rows),
                aligned=len(anchored), aligned_wins=sum(r["win"] for r in anchored),
                aligned_losses=sum(r["loss"] for r in anchored),
                exposed=sum(bool(r["trigger_count"]) for r in rows),
                net_seconds=round(sum(r["delta_wall_s"] for r in rows), 3))


def four_arm(rows, episodes):
    """Keep the same 20 planned rows. Isolate the extra 40% opportunity."""
    index = {(q["task"], q["seed"], q["arm"]): q for q in rows}
    controls = {(r["task"], r["seed"]): r["success"] for r in episodes if r["arm"] == "base"}
    rows4 = []
    for task in S2:
        for seed in range(5):
            r = {"task": task, "seed": seed, "base": controls.get((task, seed))}
            eligible = []
            for arm in ("force", "neutral", "oracle"):
                x = index.get((task, seed, arm))
                if not x:
                    continue
                r[arm] = x["after"]
                for k in ("trigger", "first_trigger_action", "first_injected_tokens", "trigger_count", "after_new_chunks"):
                    r[arm + "_" + k] = x[k]
                if x["trigger"] == "done" and x["prefix_verified"]:
                    eligible.append(arm)
            r["complete"] = all(arm in r for arm in ("force", "neutral", "oracle"))
            r["three_matched_first_stops"] = len(eligible) == 3
            r["neutral_oracle_matched_first_stop"] = all(arm in eligible for arm in ("neutral", "oracle"))
            if r["neutral_oracle_matched_first_stop"]:
                r["oracle_minus_neutral_first_tokens"] = r["oracle_first_injected_tokens"] - r["neutral_first_injected_tokens"]
                r["oracle_minus_neutral_success"] = int(r["oracle"]) - int(r["neutral"])
            rows4.append(r)
    clean = [r for r in rows4 if r["neutral_oracle_matched_first_stop"]]
    contrast = dict(n=len(clean), oracle=sum(r["oracle"] for r in clean),
                    neutral=sum(r["neutral"] for r in clean),
                    wins=sum(r["oracle_minus_neutral_success"] == 1 for r in clean),
                    losses=sum(r["oracle_minus_neutral_success"] == -1 for r in clean),
                    first_token_gaps=[r["oracle_minus_neutral_first_tokens"] for r in clean])
    return rows4, contrast


def note(rec, annotations):
    r = rec["result"]
    stop = r["before_252173"]
    capture = stop["context"]["capture_metrics"] if stop else None
    process_code = ("token_limit" if r["termination_reason"] == "token_limit" else
                    "explicit_252173_unmet" if capture and capture.get("success") is False else
                    "explicit_252173_met" if capture and capture.get("success") is True else
                    "explicit_252173_unknown" if stop else "other_" + r["termination_reason"])
    aid = f'{r["task"]}/{r["seed"]}'
    label = dict(id=aid, trace_sha256=r["trace_sha256"], category="unknown", evidence=[],
                 rationale="", stop_evidence=process_code, initial_turn=(r["initial"] or {}).get("turn_id"),
                 last_turn=(r["last"] or {}).get("turn_id"), first_hit_seen=bool(r["process"]["success_chunks"]),
                 stop_frame=capture, stop_rng_turn=stop["generated_stop_segment"]["rng_turn"] if stop else None,
                 stop_segment=stop["generated_stop_segment"]["text"] if stop else None,
                 final=r["final"])
    if aid in annotations:
        x = annotations[aid]
        check(x["trace_sha256"] == label["trace_sha256"], "label trace changed")
        check(x["category"] in CODING, "unknown category")
        if x["category"] != "unknown":
            check(x["evidence"] and x["rationale"].strip(), "missing coding evidence")
        for citation in x["evidence"]:
            source = "rng_turn" if "rng_turn" in citation else "turn_id"
            texts = r["stop_attempts"] if source == "rng_turn" else rec["turns"]
            check(citation["quote"].strip() and any(
                t[source] == citation[source] and citation["quote"] in t["text"]
                for t in texts if not t.get("chat")), "quotation not found")
        label.update(subset(x, ("category", "evidence", "rationale")))
    return label


def write_markdown(out, data):
    def show(t):
        if not t:
            return "未见可归属的正文。"
        return (f'轮次 {t["turn_id"]} · 观测 {t["observation_seq"]} · 已发 {t["actions_sent"]} 块\n\n'
                + "\n".join("    " + line for line in t["text"].splitlines()))

    lines = ["# Ora 基线在线文字与停止核验", "",
             f'已核验 {len(data["episodes"])}/25 局，失败 {data["failures"]} 局。历史四项结果字段中有差异的局数为 {data["history_changed"]}，历史缺失 {data["history_missing"]} 局。',
             "", "完整推理段来自模型的 text_delta。后端在 252173 结束的生成段单独解码，不拼入前一轮。文字的正确性与实际控制机制需要独立核对。",
             "", "每项比例以全部失败局为分母。类别未定的局保留在分母中。", "",
             "| 类别 | 局数 | 占比 | 人工核验条件 |", "|---|---:|---:|---|"]
    for code, meaning in CODING.items():
        count = data["counts"][code]
        frac = data["fraction_of_failures"][code]
        lines.append(f'| {code} | {count} | {frac:.1%} | {meaning} |' if frac is not None
                     else f'| {code} | 0 | — | {meaning} |')
    lines += ["", "252173 的同轮文字与最近的较早轮次分别标明。流水线在第 k 块开始时取图，前一块末评分与第 k 块完成后的评分分列。后者包含已经在途的动作。"]
    for r in data["episodes"]:
        h = r["history"]
        status = "成功" if r["success"] else "失败"
        prior = h.get("original", {})
        lines += ["", f'## {r["task"]} · 种子 {r["seed"]} · {status}', "",
                  f'当前 {r["chunks"]} 块，{r["reasoning_turns"]} 个完成的推理轮，停止来源 {r["stop_source"]}。',
                  "", "历史记录", "", "    " + dump(prior), "",
                  "四项字段差异 " + dump(h.get("changed")), "", "### 首个动作前的首段正文", "",
                  show(r["initial"]), "", "### 最后一段正文", "", show(r["last"])]
        pre = r["before_252173"]
        if pre:
            text = "同轮" if pre["same_turn"] else "仅有更早的文字或无文字"
            raw = pre["generated_stop_segment"]
            segment = ("\n".join("    " + line for line in raw["text"].splitlines())
                       if raw["text"].strip() else "直接停止，此次生成无正文。")
            lines += ["", "### 252173 所在生成段", "", segment, "",
                      "当帧仿真指标", "", "    " + dump(metric_getter(r["prompt"])(raw["metrics"])),
                      "", "最近一次对外发送的文字 · " + text, "", show(pre["text_turn"]), "",
                      "前一块末及在途块末的子指标", "", "    " + dump(pre["context"])]
        else:
            lines += ["", "未记录到显式 252173。"]
        lines += ["", "终局子指标", "", "    " + dump(r["final"])]
        if "coding" in r:
            x = r["coding"]
            lines += ["", f'失败归因 {x["category"]}。{x["rationale"]}']
    with (out / "stage1_cot_audit.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run(out, labels=None):
    """Write a new auditable snapshot, retaining missing and invalid runs separately."""
    check(Path.cwd() == RT and ROOT.is_dir() and ROOT.resolve() == ROOT, "unexpected runtime")
    os.umask(0o077)
    out = Path(out).resolve()
    check(out.is_relative_to(ROOT) and out != ROOT, "outside probe output tree")
    reviewed = read(Path(labels))["rows"] if labels else []
    annotations = {r["id"]: r for r in reviewed}
    check(len(annotations) == len(reviewed), "duplicate annotation")
    out.mkdir(parents=True, exist_ok=False)
    planned, good = Counter(), Counter()
    episodes, pairs, coding, missing, invalid = [], [], [], [], []
    with (out / "turns.jsonl").open("x", encoding="utf-8") as stream:
        for task in (*S1, OFFSET):
            suite = "abc_crank" if task == DISH else "v1"
            arms = ["base"]
            if task in S2:
                arms.extend(["force", "neutral", "oracle"])
            if task in S3:
                arms.append("spatial")
            for seed in range(5):
                base = None
                for arm in arms:
                    planned[arm] += 1
                    p = ROOT / arm / suite / task / f"seed-{seed:03d}"
                    if not (p / "summary.json").is_file():
                        missing.append(dict(path=str(p), created=p.exists()))
                        continue
                    try:
                        rec = episode(arm, suite, task, seed, p)
                    except (ValueError, KeyError, TypeError, OSError, IndexError) as err:
                        invalid.append(dict(path=str(p), error=repr(err)))
                        continue
                    r = rec["result"]
                    if arm == "base":
                        base = rec
                        if task in S1 and not r["success"]:
                            r["coding"] = note(rec, annotations)
                            coding.append(r["coding"])
                    elif base:
                        pairs.append(pair(base, rec))
                    for t in rec["turns"]:
                        stream.write(dump(dict(arm=arm, suite=suite, task=task, seed=seed, **t)) + "\n")
                    episodes.append(r)
                    good[arm] += 1
    check(set(annotations) <= {r["id"] for r in coding}, "unused annotations")
    first = [r for r in episodes if r["task"] in S1 and r["arm"] == "base"]
    codes = Counter(r["category"] for r in coding)
    data = dict(episodes=first, failures=len(coding), rubric=CODING,
        counts={code: codes[code] for code in CODING},
        fraction_of_failures={code: codes[code] / len(coding) if coding else None for code in CODING},
        process_counts=Counter(r["stop_evidence"] for r in coding),
        history_changed=sum(bool(r["history"].get("changed")) for r in first),
        history_missing=sum(bool(r["history"].get("missing")) for r in first))
    save(out / "stage1_cot_audit.json", data)
    write_markdown(out, data)
    save(out / "coding_template.json", dict(rubric=CODING, rows=coding,
         evidence_format="Enter exact quote and turn_id from turns.jsonl or rng_turn from stop_attempts. "
                         "Use rationale to specify the contradictory/corroborating task evidence."))
    save(out / "pairs.json", dict(episodes=episodes, pairs=pairs))
    rows = [p["summary"] for p in pairs]
    wide, contrast = four_arm(rows, episodes)
    for name, table in (
        ("stage2_pairs", [q for q in rows if q["arm"] != "spatial"]),
        ("stage3_pairs", [q for q in rows if q["arm"] == "spatial"]),
        ("stage2_four_arm", wide),
    ):
        cols = list(dict.fromkeys(k for row in table for k in row)) or ["task", "seed", "arm"]
        with (out / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(table)
    by_arm = {}
    for arm in ("force", "neutral", "oracle", "spatial"):
        rr = [r for r in rows if r["arm"] == arm]
        by_arm[arm] = dict(all=group(rr),
            by_task={t: group([r for r in rr if r["task"] == t]) for t in (S3 if arm == "spatial" else S2)},
            first_trigger={kind: group([r for r in rr if (r["trigger"] or "none") == kind])
                           for kind in ("done", "budget40", "opening", "none")})
    overview = dict(time=time.strftime("%F %T %z"), audit_sha256=sha(Path(__file__)),
        labels_sha256=sha(Path(labels)) if labels else None, planned=planned, verified=good,
        stage1=len(first), stage1_manual_unknown=codes["unknown"],
        stage1_history_changed=data["history_changed"], stage1_history_missing=data["history_missing"],
        verified_episodes=len(episodes), pairs=len(rows), all_episodes_read=(planned == good),
        counts=by_arm, oracle_vs_neutral_matched_first_stop=contrast, missing=missing, invalid=invalid,
        text_count_mismatch=[r["summary"] for r in episodes if r["reasoning_turns"] != r["non_chat_text_done"]],
        prefix_unverified=[[r["arm"], r["task"], r["seed"]] for r in rows if not r["prefix_verified"]],
        interpretation=[
            "Each row pairs one treatment to a fresh control with the same task and seed. "
            "Do not count the same control as independent observations. Include untreated seeds.",
            "Oracle and spatial are privileged. The extra 40% opportunity is exclusive to oracle. "
            "Group separately before interpreting a difference as information content.",
            "Through the first trigger, compare actions and token IDs, start frames, logged q14/state20 "
            "and selected block metrics. Only earlier observations are compared for streamed text. "
            "This does not prove equality of unlogged simulator state or the model's recurrent state.",
            "The action at start(k) is in flight. Prefix metrics end at k-1. Post actions start at k+1. "
            "Each intervention's following window extends to episode end, windows may overlap.",
            "Grasp events use zero-to-positive num_grasped after a previous grasp and release. "
            "They do not identify the object, failed attempts or intent.",
            "Coordinate mentions are verbatim numeric pairs in streamed text, not compliance. "
            "The stop segment is counted separately. For bars geometry follows one feasible subset and order. "
            "Other valid solutions can score well yet disagree with these distances.",
            "Only official terminal success counts. No claim about causal mechanisms from text alone."
        ])
    save(out / "overview.json", overview)
    with (out / "audit.sha256").open("x", encoding="utf-8") as f:
        for p in sorted(out.iterdir()):
            if p.name != "audit.sha256":
                f.write(f"{sha(p)}  {p.name}\n")
    print("AUDIT", out, len(episodes), "episodes", len(rows), "pairs", len(invalid),
          "issues", len(overview["prefix_unverified"]), "prefix discrepancies", flush=True)
    return overview


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    snapshot = run(args.out, args.labels)
    if snapshot["invalid"]:
        raise SystemExit("Invalid rows excluded. See overview.json.")
