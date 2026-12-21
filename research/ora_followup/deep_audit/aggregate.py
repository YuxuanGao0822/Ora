"""Amax-only, post hoc paired tables. No policy, simulator or GPU imports.

Read committed trials only. One task/seed is resident at a time. Never use
this module to pick the interface or change the queue. The decision lives
in interface.json. The scheduler separately verifies the evidence hashes.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
from statistics import fmean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design as d
from design import audit, ROT, MIR, OFFSET, ROD, BAG


def lines(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def avg(xs):
    a = [x for x in xs if x is not None]
    return fmean(a) if a else None


def dist(xs):
    a = sorted(float(v) for v in xs if v is not None)
    if not a:
        return None

    def q(p):
        pos = p * (len(a) - 1)
        lo = int(pos)
        return a[lo] + (a[math.ceil(pos)] - a[lo]) * (pos - lo)

    return dict(n=len(a), mean=fmean(a), median=q(.5), q1=q(.25), q3=q(.75), iqr=q(.75)-q(.25))


def exact(w, l):
    """Two-sided exact McNemar conditional on the number of discordant pairs."""
    n = w + l
    return min(1., 2 * sum(math.comb(n, i) for i in range(min(w, l)+1)) / (1 << n))


def split(k):
    return "exploratory" if k < 5 else "held_out"


def public(j):
    a, t, i = j
    return dict(arm=a, task=t, seed=i, split=split(i), privileged=a in d.PRIV | {"spatial", "oracle"})


def scan(p, r):
    """Hashes over actual policy output, not post-controller station commands."""
    captures, actions, scores, turns, geo = {}, {}, {}, [], {}
    metric = audit.metric_getter(r["prompt"])
    final = r["metrics"]
    for x in lines(p / "episode_trace.jsonl"):
        typ, k = x["turn_type"], x.get("chunk_idx")
        if typ == "capture" and x["phase"] in ("initial", "start"):
            captures[k] = audit.signed([x["q14"], x["state20"], x["rgb_sha256"]])
        elif typ == "geometry":
            geo[x["phase"]] = x["geometry"]
        elif typ == "action":
            actions[k] = audit.signed([x["action_tokens"], x["actions"]])
        elif typ == "chunk_end":
            final = x["env_submetrics_dict"]
            scores[k] = metric(final)
        elif typ in ("text_delta", "text_done", "prompt_update"):
            turns.append((x["observation_seq"], x["turn_id"], typ, x.get("text"), x.get("token_ids")))
    if not actions:
        final = next(lines(p / "captures.jsonl"))["metrics"]
    audit.check(len(actions) == len(scores) == r["chunks"] and 0 in captures, "missing trace boundary")
    chat = {x[1] for x in turns if x[2] == "prompt_update"}
    text = [z for z in d.read(p / "text_turns.json") if z["turn_id"] not in chat]
    events = list(lines(p / "interventions.jsonl")) if (p / "interventions.jsonl").is_file() else []
    return dict(actions=actions, captures=captures, scores=scores, turns=turns, text=text,
                geo=geo, final=final, attempts=[e for e in events if e["event"] == "stop_attempt"],
                events=[e for e in events if e["event"] == "intervention"])


def control(p, row):
    corrections, yaws, margins, residuals = [], [], [], []
    edits, clips, gate, triggers, approaches, rejected, extra = [], 0, 0, 0, 0, 0, 0
    proxy = actual = 0
    for x in lines(p / "plans.jsonl"):
        k, info = x["chunk"], x["diagnostics"]
        if x["changed"]:
            edits.append(k)
        rejected += int(bool(info.get("rejected_ik")))
        extra += info.get("extra_chunks", 0)
        for a in info["arms"].values():
            triggers += int(a["trigger"])
            if not a["changed"]:
                continue
            approaches += int(a["phase"] == "pregrasp")
            clips += int(a["joint_limit_clipped"])
            gate += a["gate_steps"]
            for step, ik in zip(a["rows"], a["ik"], strict=True):
                corrections.append(math.hypot(*step["applied_delta_xy_mm"]))
                yaws.append(abs(step["applied_delta_yaw_deg"]))
                margins.append(ik["j6_margin_deg"])
                residuals.append(ik["angle_deg"])
                proxy += int(step["wrist_proxy_clipped"])
                actual += int(step["ik_wrist_stop_with_error"])
    loss, previous = [], {}
    longest = held_gate = placed = open_allowed = aligned = 0
    # Count arm/chunks, not releases. An authorised command need not release
    # the object. Require continuous gating on the same arm and same object.
    for x in lines(p / "outcomes.jsonl"):
        streaks = {}
        for side, a in x["arms"].items():
            if a["dropped_during_align"] is not None:
                loss.append(a["dropped_during_align"])
            if not a["changed"] or a["phase"] != "placement":
                continue
            placed += 1
            open_allowed += int(a["release_allowed"])
            aligned += int(a["measured_after"]["aligned"])
            if a["gate_steps"] and a["held_after"] and not a["release_allowed"]:
                key = (side, a["body"])
                held_gate += 1
                streaks[key] = previous.get(key, 0) + 1
                longest = max(longest, streaks[key])
        previous = streaks
    row.update(modified=bool(edits), first_changed=edits[0] if edits else None, changes=len(edits),
               trigger_arms=triggers, pregrasp_edits=approaches, gate_steps=gate, extra_chunks=extra,
               rejected_ik=rejected, clipped_arm_chunks=clips, joint_limit_clipped=bool(clips),
               proxy_clipped_rows=proxy, ik_wrist_stop_rows=actual,
               changed_rows=len(corrections), mean_xy_mm=avg(corrections), mean_abs_yaw_deg=avg(yaws),
               max_xy_mm=max(corrections, default=None), max_abs_yaw_deg=max(yaws, default=None),
               min_j6_margin_deg=min(margins, default=None), worst_ik_deg=max(residuals, default=None),
               drop_proxy=sum(loss), drop_opportunities=len(loss),
               placement_edits=placed, opening_allowed_arm_chunks=open_allowed,
               aligned_after_arm_chunks=aligned, held_gate_arm_chunks=held_gate, longest_held_gate=longest)


def geometry(key, row, s, stimulus):
    initial = s["geo"]["initial"]
    last = s["geo"]["terminal"]
    is_grid = key["task"] != ROD
    m = s["final"]
    objects = []
    mentions = defaultdict(list)
    for z in s["text"]:
        for a, b in re.findall(r"[\[(]\s*(\d{1,4})\s*,\s*(\d{1,4})\s*[\])]", z["text"]):
            mentions[int(a), int(b)].append(z["turn_id"])
    for i, (obj, end) in enumerate(zip(initial["objects"], last["objects"], strict=True)):
        if obj["target_xyz"] is None:
            continue
        audit.check(obj["body"] == end["body"] and obj["target_xyz"] == end["target_xyz"], "body mismatch")
        goal, xy = obj["target_xyz"][:2], end["xyz"][:2]
        slots = obj.get("path_2d") or [obj["target_2d"]]
        e = dict(**key, body=obj["body"], label=obj["label"], final_xy=xy, target_xy=goal,
                 center_mm=1000*math.dist(xy, goal), axis_deg=end.get("axis_deg"), target_slots=slots,
                 target_mentions=sum(tuple(v) in mentions for v in slots),
                 source_mentioned=tuple(obj["point_2d"]) in mentions)
        if is_grid:
            oh = m["placement_overhang_m"][i]
            e.update(center_hit=max(abs(q-z) for q, z in zip(xy, goal)) <= .025 + 1e-12,
                     placed=bool(oh <= 1e-9 and m["placement_credit"][i] > 0), overhang_mm=1000*oh)
        if key["arm"] == "shifted":
            alt = stimulus["shifted_xy"][i]
            e.update(shifted_xy=alt, shifted_2d=stimulus["shifted_2d"][i], free=stimulus["on_free_cell"][i],
                     shift_mm=1000*math.dist(alt, goal), shifted_mentions=tuple(stimulus["shifted_2d"][i]) in mentions,
                     shifted_center_mm=1000*math.dist(alt, xy),
                     shifted_hit=max(abs(q-z) for q, z in zip(xy, alt)) <= .025)
        objects.append(e)
    row.update(rotation_degrees=initial.get("rotation_degrees"), chosen_mm=initial.get("chosen_mm"),
               center_mm=avg(x["center_mm"] for x in objects), max_center_mm=max(x["center_mm"] for x in objects),
               target_mentions=sum(x["target_mentions"] for x in objects),
               target_slots=sum(len(x["target_slots"]) for x in objects),
               source_mentions=sum(x["source_mentioned"] for x in objects))
    row["target_mention_rate"] = row["target_mentions"] / row["target_slots"]
    if is_grid:
        audit.check(sum(x["placed"] for x in objects) == m["num_placed"], "official placement mismatch")
        row.update(center_hits=sum(x["center_hit"] for x in objects),
                   center_hit_rate=avg(x["center_hit"] for x in objects),
                   max_overhang_mm=max(x["overhang_mm"] for x in objects))
    else:
        row.update(axis_deg=avg(x["axis_deg"] for x in objects), max_axis_deg=max(x["axis_deg"] for x in objects))
    if key["arm"] == "shifted":
        row.update(shifted_hits=sum(x["shifted_hit"] for x in objects), free_cells=sum(x["free"] for x in objects),
                   shifted_center_mm=avg(x["shifted_center_mm"] for x in objects),
                   shifted_mention_rate=avg(x["shifted_mentions"] for x in objects))
    return objects


def follow(key, row, s):
    """Separate visible generated reasoning and server-only stops. One in-flight chunk at trigger."""
    events = [e for e in s["events"] if e["trigger"] in ("budget40", "done")]
    out = []
    for idx, e in enumerate(events):
        k = e["chunk"]
        nxt = events[idx+1] if idx+1 < len(events) else None
        hi = nxt["chunk"] if nxt else row["chunks"]
        seq = e["observation_seq"]
        proc = audit.process(dict(scores=s["scores"], motion={}, token_counts={}), k, row["chunks"])
        texts = [z for z in s["text"] if z["observation_seq"] >= seq
                 and (not nxt or z["observation_seq"] < nxt["observation_seq"]) and z["text"].strip()]
        # No later actions rules out a new post-reset action grasp. If some
        # later actions lack grasp scores, leave an unobserved absence unknown.
        hit = proc["grasp_observations"] == row["chunks"] - k
        starts = proc["new_grasp_chunks"]
        regrips = proc["grasp_after_prior_release"]
        # Prefix lengths are paired at the first trigger only. Following
        # metrics extend to the episode end. Local text ends at the next reset.
        out.append(dict(**key, index=idx+1, trigger=e["trigger"], channel=e.get("channel"),
                        chunk=k, observation_seq=seq, remaining=row["budget"]-k, local_chunks=hi-k,
                        new_chunks=row["chunks"]-k, following_grasp_scores=proc["grasp_observations"],
                        new_grasp_chunks=starts if hit or starts else None, regrasp_chunks=regrips if hit or regrips else None,
                        new_grasp=bool(starts) if hit or starts else None, regrasp=bool(regrips) if hit or regrips else None,
                        following_success=bool(proc["success_chunks"]), peak=proc["peak"],
                        best_feasible_score=proc["max_placed_score_within_capacity"],
                        local_turns=len(texts), first_text=texts[0]["text"] if texts else None,
                        old_session_released=e.get("old_session_released"), diagnosis=e.get("text")))
    row.update(trigger_count=len(events), exposed=bool(events))
    if out:
        first = out[0]
        row.update(first_trigger=first["trigger"], first_trigger_chunk=first["chunk"],
                   no_new_action=not first["new_chunks"],
                   after_regrasp=first["regrasp"], after_grasp=first["new_grasp"],
                   after_success=first["following_success"], after_chunks=first["new_chunks"],
                   after_turns=sum(x["local_turns"] for x in out), after_text=any(x["local_turns"] for x in out))
    return out


def episode(j, p):
    a, t, k = j
    r = d.read(p / "summary.json")
    audit.check((t, k, d.suite(t), d.REVISION) == (r["task"], r["seed"], r["suite"], r["base_revision"]),
                "episode identity or checkpoint")
    audit.check(a == r["arm"] or a == "macro" and r["arm"] in ("spatial", "prefill")
                or a == "stage2_base" and r["arm"] == "base", "unexpected alias")
    s = scan(p, r)
    m = s["final"]
    key = public(j)
    row = dict(**key, source_arm=r["arm"], source=str(p), commit=r["commit"],
               legacy=p.is_relative_to(audit.ROOT), alias=a == "macro" and a != r["arm"],
               success=bool(r["success"]), chunks=r["chunks"], budget=r["chunk_budget"],
               termination=r["termination_reason"], turns=r["reasoning_turns"], stop_source=r["stop_source"],
               elapsed_s=r["elapsed_seconds"], ever_success=r.get("ever_success"),
               generated_turns=len(s["text"]), stop_attempts=len(s["attempts"]), reset_trigger=r.get("reset_trigger"),
               done=any(e["token_id"] == audit.DONE and not e["rejected"] for e in s["attempts"]),
               **audit.subset(m, ("raw_progress", "num_placed", "connected_mm", "target_mm", "selected_mm",
                                  "chain_ok", "endpoints_aligned", "released", "goal_satisfied_now",
                                  "selected_weight", "selected_score", "placed_score", "optimum", "num_plates_in_rack",
                                  "num_upright_plates_in_rack", "num_mugs_hanging", "ball_lost_after_hold")))
    if t == ROD:
        row.update(constraint_met=m["selected_mm"] == m["target_mm"], connected_fraction=m["connected_mm"]/m["target_mm"])
    elif t == BAG:
        weight = audit.metric_getter(r["prompt"])(m)
        row.update(capacity=weight["capacity"], overweight=weight["overweight"],
                   constraint_met=not weight["overweight"] and m["selected_score"] == m["optimum"],
                   credit_met=not weight["overweight"] and m["placed_score"] == m["optimum"])
    if (p / "opening_input.json").exists():
        h = d.read(p / "opening_input.json")
        delta = (h.get("length_match") or {}).get("user_token_delta")
        row.update(user_tokens=h.get("user_tokens"), prompt_tokens=h["engine_prompt_tokens"],
                   assistant_tokens=len(h["assistant_token_ids"]), user_token_delta=delta)
    opening = next((e for e in s["events"] if e["trigger"] == "opening"), None)
    row["channel"] = opening["channel"] if opening else None
    if opening:
        row["injection_tokens"] = len(opening["token_ids"])
    stimulus = d.read(p.parents[3] / "active.json")["stimulus"] if a in ("shifted","discrete") else {}
    if a == "discrete":
        row["given_plan"] = stimulus
    objects = geometry(key, row, s, stimulus) if t in d.V1 else []
    resets = follow(key, row, s) if a in ("reset", "reset_diag", "oracle") else []
    if a in d.CONTROL:
        control(p, row)
    s.update(row=row, objects=objects, resets=resets, outcome=audit.subset(r, audit.OUTCOME),
             config={f:r.get(f) for f in (*audit.CONFIG, "prompt", "base_revision", "stride")})
    if a == "base":
        h = audit.history(r["suite"], t, k, r)
        s["history"] = dict(**key, **h, current=s["outcome"],
                            matched=None if h.get("missing") else not h["changed"],
                            config_equal=None if h.get("missing") else not h["config_changed"])
    return s


def same_start(x, y):
    return (x["config"] == y["config"] and x["captures"][0] == y["captures"][0]
            and x["geo"].get("initial") == y["geo"].get("initial"))


def prefix(x, y):
    """A changed executable chunk h still has paired raw action h. A fresh
    policy on start(k) may already change raw action k+1. FOH can affect the
    preceding end score in both cases. Never test the altered score as baseline.
    """
    row = y["row"]
    event = y["resets"][0] if y["resets"] else {}
    h = row.get("first_changed")
    whole = not event and h is None
    a = c = q = row["chunks"]
    seq = event.get("observation_seq")
    if event:
        a = c = event["chunk"]
        q = c - 1
    elif h is not None:
        a, c, q = h, h-1, h-2
    else:
        c = max(y["captures"])

    def first(field, lo, hi):
        return next((i for i in range(lo, hi+1)
                     if i not in x[field] or x[field][i] != y[field].get(i)), None)

    def text(s):
        return [t for t in s["turns"] if seq is None or t[0] < seq]

    # A controller change first affects observations after the plan of h.
    # Determine the last relevant model turn by its recorded action count.
    if h is not None:
        def text(s):
            return [z for z in s["text"] if z["chunk_idx"] < h]
    out = dict(arm=row["arm"], reference=x["row"]["arm"], task=row["task"], seed=row["seed"],
               split=row["split"], privileged=row["privileged"], whole=whole,
               through_action=a, through_capture=c, through_score=max(0,q),
               same_start=same_start(x,y), first_action_difference=first("actions",1,a),
               first_capture_difference=first("captures",0,c), first_score_difference=first("scores",1,q),
               text_equal=text(x) == text(y), outcome_equal=x["outcome"] == y["outcome"] if whole else None)
    if event.get("trigger") == "done":
        f = ("chunk","observation_seq","rng_turn","token_ids","token_id")
        out["same_stop"] = bool(x["attempts"] and y["attempts"] and
                                audit.subset(x["attempts"][0], f) == audit.subset(y["attempts"][0], f))
    out["verified"] = (out["same_start"] and out["text_equal"] and out.get("same_stop") is not False
                       and out["outcome_equal"] is not False and all(out[n] is None for n in
                       ("first_action_difference","first_capture_difference","first_score_difference")))
    return out


def shift_response(x, y):
    """Project the actual final displacement onto the prescribed direction.

    A signed value of one corresponds to one cell. Off-board targets and
    targets coinciding with clues remain visible and have a separate stratum.
    """
    for a, b in zip(x["objects"], y["objects"], strict=True):
        audit.check(a["body"] == b["body"], "shifted object identity")
        u = [i-j for i,j in zip(b["shifted_xy"], b["target_xy"])]
        disp = [i-j for i,j in zip(b["final_xy"], a["final_xy"])]
        b.update(reference_xy=a["final_xy"], reference_hit=a["center_hit"],
                 projected_pitches=sum(i*j for i,j in zip(u,disp)) / sum(i*i for i in u),
                 lateral_pitches=abs(u[0]*disp[1] - u[1]*disp[0]) / sum(i*i for i in u),
                 reference_shifted_mm=1000*math.dist(a["final_xy"], b["shifted_xy"]))
    obs = y["objects"]
    y["row"].update(projected_pitches=avg(o["projected_pitches"] for o in obs),
                    lateral_pitches=avg(o["lateral_pitches"] for o in obs),
                    free_projected_pitches=avg(o["projected_pitches"] for o in obs if o["free"]),
                    free_shift_hit_rate=avg(o["shifted_hit"] for o in obs if o["free"]),
                    delta_to_shift_mm=avg(o["shifted_center_mm"] - o["reference_shifted_mm"] for o in obs))


PREFIX_REFERENCE = {"zero":"base", "micro":"base", "combined":"macro", "pregrasp":"macro",
                    "reset":"base", "reset_diag":"base", "oracle":"stage2_base"}
PANELS = {
    "1": (d.V1 + d.ABC, 10, ("base",), ()),
    "2A_channel": ((ROT,), 5, ("base","spatial","prefill"),
                   (("base","spatial"),("base","prefill"),("spatial","prefill"))),
    "2A_control": ((MIR,OFFSET), 5, ("base","spatial","semantic","shifted"),
                   (("base","spatial"),("spatial","semantic"),("spatial","shifted"))),
    "2B_zero": (d.V1, 1, ("base","zero"), (("base","zero"),)),
    "2B": (d.V1, 10, ("base","macro","micro","combined"),
           (("base","macro"),("base","micro"),("macro","combined"),("micro","combined"),("base","combined"))),
    "2B_pregrasp": ((ROD,), 5, ("combined","pregrasp"), (("combined","pregrasp"),)),
    "3A": (d.RESET, 10, ("base","reset","reset_diag"),
           (("base","reset"),("base","reset_diag"),("reset","reset_diag"))),
    "3A_reference": (d.RESET, 5, ("stage2_base","oracle"), (("stage2_base","oracle"),)),
    "3A_legacy": (d.RESET, 5, ("base","stage2_base","oracle","reset_diag"),
                  (("stage2_base","base"),("oracle","reset_diag"))),
    "3B": ((BAG, ROD), 10, ("base","discrete"), (("base","discrete"),)),
}
FIELDS = (
    "chunks","turns","elapsed_s","raw_progress","ever_success","done","generated_turns",
    "target_mentions","target_mention_rate","center_hits","center_hit_rate","center_mm","max_center_mm",
    "max_overhang_mm","num_placed","axis_deg","max_axis_deg","connected_mm","connected_fraction",
    "selected_mm","chain_ok","endpoints_aligned","selected_weight","selected_score","placed_score","overweight",
    "constraint_met","credit_met","goal_satisfied_now","num_plates_in_rack","num_upright_plates_in_rack",
    "num_mugs_hanging","ball_lost_after_hold","modified","changes","trigger_arms","pregrasp_edits",
    "gate_steps","rejected_ik","clipped_arm_chunks","joint_limit_clipped","proxy_clipped_rows",
    "placement_edits","opening_allowed_arm_chunks","aligned_after_arm_chunks","held_gate_arm_chunks","longest_held_gate",
    "ik_wrist_stop_rows","mean_xy_mm","mean_abs_yaw_deg",
    "max_xy_mm","max_abs_yaw_deg","min_j6_margin_deg","worst_ik_deg","drop_proxy","drop_opportunities",
    "trigger_count","exposed","after_regrasp","after_grasp","after_success","after_chunks","after_turns",
    "after_text","no_new_action","user_token_delta","injection_tokens","projected_pitches","free_projected_pitches",
    "lateral_pitches","free_shift_hit_rate","delta_to_shift_mm","shifted_center_mm","shifted_mention_rate",
    "shifted_hits","free_cells",
)
INTERACT = ("success", "raw_progress", "num_placed", "center_mm", "center_hit_rate", "max_overhang_mm",
            "axis_deg", "connected_mm", "constraint_met")


def add_panel(data, pool, t, k, skipped):
    for name, (tasks, n, arms, comparisons) in PANELS.items():
        if t not in tasks or k >= n:
            continue
        key = dict(panel=name, task=t, seed=k, split=split(k))
        absent = [a for a in arms if a not in pool]
        status = "ok"
        if any((a,t,k) in skipped for a in arms):
            status = "inapplicable"
        elif absent:
            status = "incomplete"
        elif not all(same_start(pool[arms[0]], pool[a]) for a in arms[1:]):
            status = "unmatched"
        data["coverage"].append(dict(**key, status=status, missing_arms=absent))
        if status != "ok":
            continue
        trial = {a:pool[a]["row"] for a in arms}
        key["base_success"] = (trial["stage2_base"]["success"] if name == "3A_reference"
                               else pool.get("base",{}).get("row",{}).get("success"))
        for a, row in trial.items():
            data["_included"].append(dict(row, **key))
        for u,v in comparisons:
            x, y = trial[u], trial[v]
            b, w = x["success"], y["success"]
            pair = dict(**key, before_arm=u, after_arm=v, before_privileged=x["privileged"],
                        after_privileged=y["privileged"], before=b, after=w, win=not b and w, loss=b and not w,
                        prefix_issue=any(r.get("prefix_verified") is False for r in (x,y)))
            if u in ("oracle","reset") and v == "reset_diag":
                pair["same_trigger"] = (x.get("first_trigger") is not None and
                   (x["first_trigger"],x["first_trigger_chunk"]) == (y.get("first_trigger"),y.get("first_trigger_chunk")))
            for f in FIELDS:
                if x.get(f) is not None and y.get(f) is not None:
                    pair["delta_"+f] = y[f] - x[f]
            data["pairs"].append(pair)
        if name == "2B":
            z = dict(**key, privileged=True, prefix_issue=any(x.get("prefix_verified") is False for x in trial.values()))
            for f in INTERACT:
                if all(x.get(f) is not None for x in trial.values()):
                    z[f] = (trial["combined"][f]-trial["macro"][f]) - (trial["micro"][f]-trial["base"][f])
            data["interactions"].append(z)


def groups(rows, *, strata=False):
    # Pooled task rows have equal trial weight; no pseudo-replicates from
    # objects, changes, aliases, or repeated reset opportunities.
    for row in rows:
        task = row["task"]
        tasks = [task, "ALL"]
        if task in (ROT, MIR, OFFSET):
            tasks.append("GRID")
        if task in d.ABC:
            tasks.append("ABC")
        if task in d.V1:
            tasks.append("V1")
        levels = ["all"]
        if strata and row["panel"] in ("3A", "3A_reference", "3A_legacy"):
            levels.append("base_success" if row["base_success"] else "base_failure")
        for label in (row["split"], "all"):
            for t in tasks:
                for level in levels:
                    yield (row["panel"], t, label, level), row


def header(group):
    panel, task, label, level = group
    return dict(panel=panel, task=task, split=label, stratum=level)


def summarize(data):
    coverage, arms, pairs, interactions = defaultdict(Counter), defaultdict(list), defaultdict(list), defaultdict(list)
    for g, row in groups(data["coverage"]):
        coverage[g][row["status"]] += 1
    for g, c in coverage.items():
        data["coverage_totals"].append(dict(**header(g), planned=sum(c.values()),
            eligible_or_pending=sum(c.values())-c["inapplicable"], n=c["ok"], unmatched=c["unmatched"],
            incomplete=c["incomplete"], inapplicable=c["inapplicable"]))
    for g, row in groups(data.pop("_included"), strata=True):
        arms[g,row["arm"]].append(row)
    for g, row in groups(data["pairs"], strata=True):
        pairs[g,row["before_arm"],row["after_arm"]].append(row)
    for g, row in groups(data["interactions"]):
        interactions[g].append(row)

    def stats(key, rows, fields, table, prefix=""):
        for f in fields:
            # Do not combine the diagnostic fixed rod order and the true
            # assigned grid cells, or discrete constraints of different kinds.
            if key["task"] in ("ALL","V1","ABC") and f not in (
                "success","chunks","turns","elapsed_s","done","ever_success","modified","after_text",
                "after_grasp","after_regrasp","after_success","after_chunks","trigger_count","exposed"):
                continue
            val = dist(x.get(prefix+f) for x in rows)
            if val:
                data[table].append(dict(**key, metric=f, **val))

    for (g, a), rows in arms.items():
        key = dict(**header(g), arm=a, privileged=rows[0]["privileged"])
        out = dict(**key, n=len(rows), seeds=[(r["task"], r["seed"]) for r in rows],
                   success=sum(x["success"] for x in rows), rate=avg(x["success"] for x in rows),
                   prefix_issues=sum(x.get("prefix_verified") is False for x in rows))
        for f in ("done","ever_success","modified","joint_limit_clipped","exposed","after_text",
                  "after_grasp","after_regrasp","after_success","no_new_action","constraint_met","credit_met"):
            vals = [r[f] for r in rows if r.get(f) is not None]
            if vals:
                out[f+"_n"], out[f+"_yes"] = len(vals), sum(vals)
        if a in d.CONTROL:
            out["changed_rows"] = n = sum(r["changed_rows"] for r in rows)
            if n:
                for f in ("mean_xy_mm","mean_abs_yaw_deg"):
                    out["weighted_"+f] = sum((r[f] or 0)*r["changed_rows"] for r in rows)/n
        data["arms"].append(out)
        stats(key, rows, FIELDS, "arm_metrics")
    for (g,u,v), rows in pairs.items():
        key = dict(**header(g), before_arm=u, after_arm=v, before_privileged=rows[0]["before_privileged"],
                   after_privileged=rows[0]["after_privileged"])
        w, l = sum(r["win"] for r in rows), sum(r["loss"] for r in rows)
        paired = [r for r in rows if not r["prefix_issue"] and r.get("same_trigger") is not False]
        data["contrasts"].append(dict(**key, n=len(rows), before=sum(r["before"] for r in rows),
            after=sum(r["after"] for r in rows), wins=w, losses=l,
            both=sum(r["before"] and r["after"] for r in rows),
            neither=sum(not r["before"] and not r["after"] for r in rows),
            change_pp=100*(w-l)/len(rows), exact_p=exact(w,l),
            prefix_issues=sum(r["prefix_issue"] for r in rows),
            differing_triggers=sum(r.get("same_trigger") is False for r in rows),
            aligned_n=len(paired), aligned_wins=sum(r["win"] for r in paired),
            aligned_losses=sum(r["loss"] for r in paired)))
        stats(key, rows, FIELDS, "paired_metrics", "delta_")
    for g, rows in interactions.items():
        stats(dict(**header(g), privileged=True), rows, INTERACT, "interaction_totals")
    history = defaultdict(list)
    for g, row in groups([dict(r, panel="1" if r["task"] != BAG else "supplement") for r in data["history"]]):
        history[g].append(row)
    for g, rows in history.items():
        known = [r for r in rows if r["matched"] is not None]
        data["history_totals"].append(dict(**header(g), n=len(rows), with_history=len(known),
            matched=sum(r["matched"] for r in known), same_config=sum(r["config_equal"] for r in known),
            **{"same_"+f:sum(f not in r["changed"] for r in known) for f in audit.OUTCOME}))


NOTES = {
    "scope": "Exploratory seeds 0-4, held_out 5-9 for this audit, all pooled. Some historical outcomes existed. "
             "P1 excludes the knapsack supplement. Paired panels require every arm, a common starting observation, "
             "task, protocol and scene. Availability is in coverage. Only completed signed trials enter analysis.",
    "reuse": "The source field identifies the actual trial. Macro may reuse a prefill or spatial user trial. "
             "The additional legacy controls are tagged separately. Never sum sample sizes across panels or splits.",
    "statistics": "One vote per episode within arm. Quartiles use linear interpolation at (n-1)p. "
                  "Exact two-sided conditional McNemar p=1 if no discordance. Unadjusted for multiple tests. "
                  "Pooled and baseline-conditioned comparisons are descriptive. Seeds and tasks can share structure. "
                  "Only the per-task unconditional comparisons are candidates for within-task inference.",
    "contrast": "After minus before. Interaction = (combined - macro) - (micro - base). "
                "Controller alignment switches from nearest to assigned target, so the interaction also includes that change. "
                "Prefix and trigger flags inform sensitivity, never outcome filtering.",
    "history": "Matched requires success, chunks, termination_reason and reasoning_turns only. "
               "Configuration is checked separately. Missing historical results are unknown.",
    "spatial": "Terminal world XY center within 25 mm on each axis is a diagnostic hit. Official num_placed "
               "requires full footprint, release, support and pose eligibility. The maximum overhang is across "
               "all three assigned cells. Rod center and 3D axis errors reference one feasible solution, not all solutions.",
    "mentions": "Exact number pairs in visible model text, excluding chat, injected text and a suppressed stop "
                "segment. Count each source and each target slot at most once, including shared path endpoints. "
                "Mentions alone do not establish correct color binding, planning or action following.",
    "shift": "Projection of final shifted minus correct-arm XY onto the intended translation, in pitches, "
             "including unmoved items. Free-cell estimates exclude off-board and clue-occupied targets. "
             "The semantic token filler and incorrect but sometimes infeasible targets remain possible confounds.",
    "control": "XY and absolute yaw offsets are from the native policy per executable row on changed arm-chunks. "
               "No-op trials have no conditional amplitude. weighted means pool executed rows. "
               "Clipping includes wrist proxy and actual IK flags, not proof of a binding physical limit. "
               "Drop proxy is loss of measured grip before authorized release at chunk end.",
    "reset": "All current trials retain their total action budget. Opening a new session also resets RNG turn, "
             "repeat guard, adaptive temperature and position, so it does not identify a KV-only or GDN-only effect. "
             "Legacy oracle differs in channel, trigger and context. First trigger is used for episode summaries. "
             "Regrasp requires a zero-to-positive num_grasped transition after a prior grasp on a later action, "
             "not necessarily of the same object. Local text stops at the next intervention. Following scores "
             "run through the end. No subsequent action means no action regrasp. Incomplete grasp evidence is "
             "unknown. after_text counts visible text, not its quality. 3A_reference is the original Stage 2 "
             "panel. 3A_legacy is the subset also eligible and observed under the new reset design.",
    "prefix": "For a first edited action h, compare raw actions through h, capture h-1 and score h-2. "
              "At start(k) for a reset, compare raw actions and captures through k, scores through k-1 and "
              "text before the triggering observation. Done requires the same sampled token sequence and RNG turn. "
              "Pregrasp and combined each compare against macro. Aligned subsets are sensitivity checks.",
    "discrete": "constraint_met means equal selected and target length for rods, or selected score optimal "
                "and within capacity for knapsack. Alternate sets can satisfy these tests. Neither replaces official success.",
}
TABLES = ("episodes","objects","history","history_totals","resets","prefixes","coverage","coverage_totals",
          "arms","arm_metrics","pairs","contrasts","paired_metrics","interactions","interaction_totals",
          "pending","skipped","invalid")


def csv_file(p, rows):
    cols = list(dict.fromkeys(k for row in rows for k in row)) or ["task","seed","arm"]
    with p.open("x", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=cols)
        out.writeheader()
        for row in rows:
            out.writerow({k:audit.dump(v) if isinstance(v, (list, dict, tuple)) else v for k,v in row.items()})


def aggregate(dest: Path):
    """Write an immutable partial or final snapshot. Use a new destination per call."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    data = {name:[] for name in (*TABLES, "_included")}
    data.update(notes=NOTES, revision=d.REVISION, interface=d.read(d.LOCK) if d.LOCK.is_file() else None)
    wanted = defaultdict(list)
    prior = [("base",BAG,k) for k in range(5)]
    legacy = [("spatial",t,k) for t in (ROT,MIR,OFFSET) for k in range(5)]
    legacy += [("oracle",t,k) for t in d.RESET for k in range(5)]
    legacy += [("stage2_base",t,k) for t in d.RESET for k in range(5)]
    for j in [*d.ALL, *prior, *legacy]:
        wanted[j[1],j[2]].append(j)
    skipped = set()
    for (t,k), jobs in wanted.items():
        pool = {}
        for j in jobs:
            a = j[0]
            skip = d.META / (d.key(j)+".skip")
            if j not in prior and j not in legacy and not d.mark(j).is_file():
                if skip.is_file():
                    skipped.add(j)
                    data["skipped"].append(dict(**public(j), reason=d.read(skip).get("reason")))
                else:
                    data["pending"].append(public(j))
                continue
            try:
                p = d.old("base",t,k) if a == "stage2_base" else d.old(*j) if j in legacy else d.path(j)
                s = episode(j,p)
            except (ValueError, KeyError, TypeError, IndexError, OSError, StopIteration) as e:
                data["invalid"].append(dict(**public(j), reason=f"{type(e).__name__}: {e}"))
                continue
            pool[a] = s
            data["episodes"].append(s["row"])
            data["objects"].extend(s["objects"])
            data["resets"].extend(s["resets"])
            if "history" in s:
                data["history"].append(s["history"])
        for a,b in PREFIX_REFERENCE.items():
            if b in pool and a in pool:
                out = prefix(pool[b], pool[a])
                data["prefixes"].append(out)
                pool[a]["row"]["prefix_verified"] = out["verified"]
        if "spatial" in pool and "shifted" in pool and same_start(pool["spatial"], pool["shifted"]):
            shift_response(pool["spatial"], pool["shifted"])
        add_panel(data, pool, t, k, skipped)
    summarize(data)
    unique = {r["source"]:r for r in data["episodes"] if not r["legacy"] and not r["alias"]}
    data["counts"] = dict(unique_new=len(unique), aliases=sum(r["alias"] for r in data["episodes"]),
                          unique_legacy=len({r["source"] for r in data["episodes"] if r["legacy"]}),
                          sum_new_elapsed_s=sum(x["elapsed_s"] for x in unique.values()),
                          pending=len(data["pending"]), inapplicable=len(skipped), invalid=len(data["invalid"]),
                          unmatched=sum(x["status"] == "unmatched" for x in data["coverage"]))
    data["complete"] = not any(data["counts"][k] for k in ("pending","invalid","unmatched"))
    for name in TABLES:
        csv_file(dest / f"deep_{name}.csv", data[name])
    audit.save(dest / "deep_aggregate.json", data)
    return data
