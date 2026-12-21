"""Complement (never replace) strict antipodal phases for plates and cups.

Retrospective, diagnostic associations. A connected operation requires contact
with the same physical object by the same hand. Evidence for transport adds
tool-relative motion and evidence for load bearing adds lack of external
support. Neither condition is a force measurement. The gripper command,
measured opening, last finger touch and robot clearance have separate clocks.
Times of native scores are observation times at chunk boundaries.
"""
from __future__ import annotations

from array import array
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from phases import DISH, MUG, SIDES, _frames, _load, _snapshot, _stamp


# Fixed exploratory detector, in s, m and canonical closure fractions.
GAP = .080
WINDOW = .120
CMD_OPEN = .040
MEASURED_OPEN = .020


def _native(m, name, row):
    if name in m.get("plate_names", ()):
        i = m["plate_names"].index(name)
        return dict(**_stamp(row), in_rack=m["plate_in_rack_mask"][i],
                    upright_in_rack=m["plate_upright_in_rack_mask"][i],
                    upright=m["plate_upright_mask"][i], rack=m["plate_rack_contact_mask"][i],
                    robot=m["plate_gripper_contact_mask"][i])
    if name in m.get("mug_names", ()):
        i = m["mug_names"].index(name)
        force = m["mug_peg_support_n"][i]
        mask = m["mug_threaded_pegs"][i]
        return dict(**_stamp(row), threaded=m["mug_threaded"][i], released=m["mug_released"][i],
                    threaded_pegs=[k for k, ok in enumerate(mask) if ok],
                    max_support_n=max(force, default=0.),
                    threaded_support_n=max((f for f, ok in zip(force, mask, strict=True) if ok), default=0.),
                    stable=bool(m["mug_stable"][i] and m["rack_stable"]),
                    dwell_s=m["mug_settling_seconds"][i], robot=m["mug_touching_robot"][i],
                    qualified=name in m["mugs_hanging"])
    raise ValueError(f"Cannot associate {name} with native plate or mug scores")


def _read(file, summary):
    # Compact numeric columns keep RAM bounded even on ~40k-row episodes.
    # Revisit only selected lines for the complete 6DoF point snapshots.
    stamps, arms, objs, native = array("d"), defaultdict(lambda: array("d")), {}, defaultdict(list)
    for r in _frames(file, summary["chunks"]):
        if not stamps:
            meta = r["meta"]
            if (meta["task"], meta["seed"]) != (summary["task"], summary["seed"]):
                raise ValueError("Contact trace identity mismatch")
            key = "plate_names" if summary["task"] == DISH else "mug_names"
            objs = {n: array("d") for n in r["metrics"][key]}
            if not objs or not objs.keys() <= r["objects"].keys():
                raise ValueError("Body names must match the native scoring masks")
            prefix = "plate" if summary["task"] == DISH else "mug"
            m = r["metrics"]
            count = m.get("num_active_mugs") if prefix == "mug" else m.get("plate_count")
            active = {}
            for i, name in enumerate(m[key]):
                mask = m.get(prefix+"_active_mask")
                if isinstance(mask, list) and len(mask) == len(objs):
                    active[name] = (bool(mask[i]), "native_mask")
                elif count == len(objs):
                    active[name] = (True, "native_count_matches_names")
                else:
                    active[name] = (None, "listed_by_evaluator_only")
        stamps.extend((r["sim_s"], r["line"], r["tick"], r["chunk"], r["phase"] == "chunk_end"))
        for j, side in enumerate(SIDES):
            a = r["arms"][side]
            arms[side].extend((*a["xyz"], *a["R"][0], *a["R"][1], *a["R"][2],
                               a["cmd_grip"], a["grip"], r["opening"][j]))
        for name, seq in objs.items():
            o = r["objects"][name]
            s = o["support"]
            seq.extend((*o["xyz"], *o["R"][0], *o["R"][1], *o["R"][2],
                        s["table"], s["rack"], s["robot"], bool(s["objects"]), bool(o.get("upright")),
                        math.hypot(*o["v_xyz"]), math.hypot(*o["omega_xyz"]),
                        *o["contact"]["left"], o["grasps"]["left"],
                        *o["contact"]["right"], o["grasps"]["right"]))
            if r["metrics"]:
                native[name].append(_native(r["metrics"], name, r))
    t, line, tick, chunk, score = np.frombuffer(stamps).reshape(-1, 5).T
    dt = np.diff(t, append=t[-1])
    if np.min(dt) < -1e-8 or np.max(dt) > meta["dt_s"]*meta["tick_stride"] + 1e-7:
        raise ValueError("Non-monotone or incomplete contact clock")
    aa, oo = {}, {}
    for side, seq in arms.items():
        x = np.frombuffer(seq).reshape(len(t), 15)
        aa[side] = NS(p=x[:, :3], R=x[:, 3:12].reshape(-1, 3, 3),
                      cmd=x[:, 12], grip=x[:, 13], opening=x[:, 14].astype(bool))
    for name, seq in objs.items():
        x = np.frombuffer(seq).reshape(len(t), 25)
        table, rack, robot, other, upright = x[:, 12:17].astype(bool).T
        oo[name] = NS(p=x[:, :3], R=x[:, 3:12].reshape(-1, 3, 3), table=table, rack=rack,
                      robot=robot, other=other, upright=upright, v=x[:, 17], omega=x[:, 18],
                      fingers=x[:, 19:].reshape(-1, 2, 3).astype(bool))
    return NS(t=t, dt=dt, line=line, tick=tick, chunk=chunk, score=score.astype(bool),
              objects=oo, arms=aa, native=native, table_z=meta["table_z_m"], active=active, count=count)


def _at(d, i):
    if i is None or i >= len(d.t):
        return None
    return dict(line=int(d.line[i]), tick=int(d.tick[i]), chunk=int(d.chunk[i]), sim_s=float(d.t[i]))


def _first(mask, begin, end):
    ix = np.flatnonzero(mask[begin:end])
    return begin+int(ix[0]) if len(ix) else None


def _sustained(d, mask, begin, end, length):
    """Start of first observed continuous interval, without extrapolating past end."""
    if end <= begin:
        return None
    changes = np.flatnonzero(np.diff(mask[begin:end], prepend=False, append=False)) + begin
    for lo, hi in changes.reshape(-1, 2):
        if d.t[min(end-1, hi)]-d.t[lo] >= length-1e-8:
            return int(lo)
    return None


def _spans(d, a, any_touch, rel):
    """Half-open contact runs. Never bridge a release and reacquisition."""
    hits = np.flatnonzero(any_touch)
    if not len(hits):
        return
    start, gaps = int(hits[0]), []
    for k in np.flatnonzero(np.diff(hits) > 1):
        prev, nxt = int(hits[k]), int(hits[k+1])
        gap = d.t[nxt]-d.t[prev+1]
        window = slice(prev, nxt+1)
        if (gap <= GAP+1e-8 and np.linalg.norm(rel[prev]-rel[nxt]) <= .010
                and a.cmd[prev]-a.cmd[window].min() < CMD_OPEN
                and a.grip[prev]-a.grip[window].min() < MEASURED_OPEN):
            gaps.append(float(gap))
        else:
            yield start, prev+1, gaps
            start, gaps = nxt, []
    yield start, int(hits[-1])+1, gaps


def _co_motion(d, a, o, hand, lo, end, rel, orient):
    """Sliding finite displacements including wrist rotation, time weighted.

    Work in the tool frame: a tilted plate held by its edge can move far
    relative to the TCP in world XY without slipping in the hand.
    """
    contact = o.fingers[:, hand, :2].any(axis=1)
    opposite = o.fingers[:, 1-hand, :2].any(axis=1)
    idx = np.flatnonzero(contact[lo:end]) + lo
    finish = np.searchsorted(d.t, d.t[idx]+WINDOW-1e-8)
    valid = finish < end
    if not valid.any():
        return None, None
    i, j = idx[valid], finish[valid]
    dt = d.t[j]-d.t[i]

    def seconds(mask):
        integral = np.r_[0., np.cumsum(d.dt[lo:end]*mask[lo:end])]
        return integral[j-lo]-integral[i-lo]

    def displacement(p):
        return np.linalg.norm(p[j]-p[i], axis=1)

    # The same hand must be engaging the object. Object motion alone also
    # occurs in a free fall. Static contact and lateral pushing are weaker.
    motion = displacement(o.p)
    drift = displacement(rel)
    rot = np.degrees(np.arccos(np.clip((np.sum(orient[j]*orient[i], axis=(1, 2))-1.)/2, -1., 1.)))
    engaged = seconds(contact)/dt
    free = seconds(contact & ~o.table & ~o.rack & ~o.other & ~opposite)
    follow = ((motion >= .010) & (drift <= np.maximum(.006, motion*.35)) & (rot <= 20.)
              & (engaged >= .60) & (a.cmd[i] >= .10) & (a.grip[i] >= .05))
    unsupported = follow & (free >= .080-1e-8)

    def witness(mask):
        choices = np.flatnonzero(mask)
        if not len(choices):
            return None
        k = choices[0]
        return dict(start=_at(d, i[k]), end=_at(d, j[k]), object_mm=float(1000*motion[k]),
                    relative_mm=float(1000*drift[k]), relative_deg=float(rot[k]),
                    unsupported_contact_ms=float(1000*free[k]), contact_fraction=float(engaged[k]))

    return witness(follow), witness(unsupported)


def _opening(d, a, lo, end):
    """Command and measured jaw opening are separate and may straddle detachment.

    Look for the last substantial stroke, not the last tiny oscillation of a
    nominally closed gripper. Never shift a late command to before loss.
    """
    t = d.t
    loss = t[min(end, len(t)-1)]
    left = max(lo, int(np.searchsorted(t, loss-.65)))
    right = int(np.searchsorted(t, loss+.25, side="right"))
    cmd = a.cmd
    candidates = []
    for i in np.flatnonzero(a.opening[left:right]) + left:
        if i == 0 or a.opening[i-1]:
            continue
        j = min(right, int(np.searchsorted(t, t[i]+.35, side="right")))
        delta = cmd[i-1]-cmd[i:j].min()
        # Ignore closing/opening dithers that have reversed by the last touch.
        if delta >= CMD_OPEN and (t[i] >= loss-.010 or cmd[i-1]-cmd[min(end, len(t)-1)] >= .5*CMD_OPEN):
            candidates.append((int(i), float(delta)))
    timely = [x for x in candidates if x[0] <= end]
    if timely:
        # Keep the onset of the last stroke, merging sampled plateaus in it.
        i, delta = timely[-1]
        for earlier, _ in reversed(timely[:-1]):
            if np.max(np.maximum.accumulate(-cmd[earlier:i])+cmd[earlier:i]) > .015:
                break
            i = earlier
        delta = float(cmd[i-1]-cmd[i:right].min())
    elif candidates:
        i, delta = candidates[0]
    else:
        i, delta = None, None
    # A measured opening can occur without a command (e.g. contact loading).
    # Log the first measurement beyond threshold, not an interpolated onset.
    start = max(lo, i-1) if i is not None else left
    grip = a.grip[start:right]
    hit = np.flatnonzero(np.maximum.accumulate(grip)-grip >= MEASURED_OPEN)
    measured = start+int(hit[0]) if len(hit) else None
    return i, measured, delta


def _scores(d, name, start, end, loss, task):
    """Native observations in this run and follow-up, never inferred from a peg name."""
    scores = [m for m in d.native[name] if d.t[start] <= m["sim_s"] <= d.t[end-1]]
    result = dict(n=len(scores))
    if not scores:
        return result
    result.update(first=scores[0], last=scores[-1])
    if loss is not None:
        result["first_after_finger_loss"] = next((m for m in scores if m["sim_s"] >= d.t[loss]), None)
    for m in scores:
        if task == DISH:
            flags = dict(in_rack=m["in_rack"], upright_in_rack=m["upright_in_rack"],
                         lost_upright="upright_in_rack" in result and not m["upright"],
                         left_rack="in_rack" in result and not m["in_rack"])
        else:
            clear = m["threaded"] and m["released"]
            flags = dict(threaded=m["threaded"], threaded_free=clear,
                         supported_free=clear and m["threaded_support_n"] > 0.,
                         support_without_thread=m["max_support_n"] > 0. and not m["threaded"],
                         qualified=m["qualified"], lost_thread="threaded" in result and not m["threaded"],
                         lost_free_thread="threaded_free" in result and not m["threaded"],
                         lost_qualification="qualified" in result and not m["qualified"])
            result["max_dwell_s"] = max(result.get("max_dwell_s", 0.), m["dwell_s"])
        for flag, yes in flags.items():
            if yes and flag not in result:
                result[flag] = m
    return result


def _temporal(d, o, task, lo, end, horizon, command, loss, clear, scores):
    """Keep chronology even when the native predicate only changes later."""
    t = d.t
    after = command if command is not None and command <= end else end
    rack = _first(o.rack, lo, horizon)
    other = _first(o.other, after, horizon)
    recontact = None if clear is None else _first(o.robot, clear, horizon)
    peak = lo+int(np.argmax(o.p[lo:end, 2]))
    falling = _sustained(d, o.p[:, 2] <= o.p[peak, 2]-.030, max(peak, after), horizon, .040)
    marks = dict(first_rack_contact=rack, first_other_contact_after_open=other,
                 peak_height=peak, robot_recontact=recontact, below_peak_30mm=falling)
    if task == DISH:
        upright = _sustained(d, o.upright, lo, end, .040)
        first_scored = scores.get("upright_in_rack")
        since = (int(np.searchsorted(t, first_scored["sim_s"])) if first_scored else upright)
        fall = None if since is None else _sustained(d, ~o.upright, since, horizon, .040)
        marks.update(upright_during_contact=upright, tilt_loss=fall)
    else:
        # A dwell reset can occur even while the handle remains threaded.
        # Only a change in the native threaded mask marks lost threading.
        m = scores.get("lost_free_thread") or scores.get("lost_thread")
        fall = int(np.searchsorted(t, m["sim_s"])) if m else None
        marks.update(thread_loss_score=fall)
    if fall is not None:
        touches = np.flatnonzero(o.robot[lo:fall+1] & ~np.r_[False, o.robot[lo:fall]])
        if len(touches) and clear is not None and lo+touches[-1] > clear:
            marks["last_robot_recontact_before_loss"] = lo+int(touches[-1])
    result = {key: _at(d, ix) for key, ix in marks.items()}
    for key, ix in marks.items():
        if ix is None:
            continue
        info = result[key]
        info.update(height_mm=float(1000*(o.p[ix, 2]-d.table_z)), robot=bool(o.robot[ix]),
                    rack=bool(o.rack[ix]), table=bool(o.table[ix]), other=bool(o.other[ix]))
        if command is not None:
            info["from_cmd_ms"] = float(1000*(t[ix]-t[command]))
        if loss is not None:
            info["from_finger_loss_ms"] = float(1000*(t[ix]-t[loss]))
        if task == DISH:
            info["normal_abs_z"] = float(abs(o.R[ix, 2, 2]))
    if "last_robot_recontact_before_loss" in marks:
        result["recontact_to_loss_ms"] = float(1000*(t[fall]-t[marks["last_robot_recontact_before_loss"]]))
    return result


def _operations(d, name, hand):
    """Compute run-level features once per object-hand pair."""
    side = SIDES[hand]
    a, o = d.arms[side], d.objects[name]
    touch = o.fingers[:, hand, :2].any(axis=1)
    if not touch.any():
        return
    bilateral = o.fingers[:, hand, :2].all(axis=1)
    pinch = o.fingers[:, hand, 2]
    other = o.fingers[:, 1-hand, :2].any(axis=1)
    world_to_tool = a.R.transpose(0, 2, 1)
    rel = np.einsum("nij,nj->ni", world_to_tool, o.p-a.p)
    orient = world_to_tool @ o.R
    t = d.t
    for lo, end, gaps in _spans(d, a, touch, rel):
        sl = slice(lo, end)
        l = max(0, int(np.searchsorted(t, t[lo]-.35)))
        coupled, unsupported = _co_motion(d, a, o, hand, lo, end, rel, orient)
        upward = float(o.p[sl, 2].max()-o.p[lo, 2])
        reach = float(np.linalg.norm(o.p[sl]-o.p[lo], axis=1).max())
        stable = _sustained(d, bilateral, lo, end, .040)
        kind = "carried" if unsupported and upward >= .010 else "coupled" if coupled else "contact_only"
        grip = int(np.searchsorted(t, coupled["start"]["sim_s"])) if coupled else None
        # A pinch or touch without transport remains in the evidence. It is not
        # a fourth independent placement attempt after an earlier release.
        anchor = grip if grip is not None else lo
        on_time = lambda mask: float(1000*d.dt[sl][mask[sl]].sum())
        runs = np.diff(pinch[sl], prepend=False, append=False).nonzero()[0].reshape(-1, 2)+lo
        lengths = [float(t[min(hi, len(t)-1)]-t[begin]) for begin, hi in runs]
        cmd, measured, drop = _opening(d, a, lo, end)
        last = end-1
        details = dict(
            body=name, side=side, kind=kind, contact_start=_at(d, lo), contact_last=_at(d, last),
            active=d.active[name][0], active_source=d.active[name][1], native_count=d.count,
            listed_count=len(d.objects), initial_xyz=o.p[0].tolist(),
            duration_ms=float(1000*d.dt[sl].sum()), contact_ms=on_time(touch),
            bilateral_ms=on_time(bilateral), strict_ms=on_time(pinch), simultaneous_other_hand_ms=on_time(other),
            strict_intervals=len(lengths), strict_40ms_intervals=sum(x >= .04-1e-8 for x in lengths),
            longest_strict_ms=1000*max(lengths, default=0.), first_bilateral_40ms=_at(d, stable),
            bridged_gaps=len(gaps), longest_gap_ms=1000*max(gaps, default=0.),
            lift_mm=upward*1000, max_displacement_mm=reach*1000, first_coupled_window=coupled,
            first_unsupported_window=unsupported, relative_drift_mm=float(1000*np.linalg.norm(rel[last]-rel[anchor])),
            peak_cmd_grip=float(a.cmd[sl].max()), peak_measured_grip=float(a.grip[sl].max()),
            cmd_closing_delta=float(a.cmd[sl].max()-a.cmd[l:lo+1].min()),
            cmd_open_delta=drop, command_open=_at(d, cmd), measured_open=_at(d, measured),
            finger_loss=_at(d, end))
        yield NS(lo=lo, end=end, command=cmd, measured=measured, grasp=grip, event=details)


def _finish(d, runs, run, task):
    e = run.event
    name, side = e["body"], e["side"]
    o = d.objects[name]
    t = d.t
    lo, end, cmd, measured = run.lo, run.end, run.command, run.measured
    # Censor follow-up at the next transported pickup of this body. Brief
    # touches during that follow-up remain visible as competing explanations.
    horizon = min((x.lo for x in runs if x.event["body"] == name and x.lo >= end and x.grasp is not None),
                  default=len(t))
    e["censored_by_pickup"] = horizon < len(t)
    if e["kind"] == "contact_only":
        # Avoid associating an unrelated later placement with incidental contact.
        cap = int(np.searchsorted(t, t[end-1]+.35, side="right"))
        e["censored_by_pickup"] &= cap >= horizon
        e["short_follow"] = cap < horizon
        horizon = min(horizon, cap)
    loss = end if end < len(t) else None
    clear = _sustained(d, ~o.robot, end, horizon, .050)
    e["robot_clear"] = _at(d, clear)
    e["follow_until"] = _at(d, horizon-1)
    ok = cmd is not None and cmd <= end and run.grasp is not None and cmd > run.grasp
    pre = cmd-1 if ok else None
    post = _first(d.score & (t > t[cmd]), cmd, horizon) if ok else None
    settled = _sustained(d, (~o.robot) & (o.v <= .010) & (o.omega <= .15), end, horizon, .150)
    e["settled_source"] = ("quiet_window" if settled is not None else
                           "short_follow" if e.get("short_follow") else
                           "before_next_pickup" if horizon < len(t) else "terminal")
    if settled is None:
        settled = horizon-1
    e["finger_loss_from_cmd_ms"] = float(1000*(t[loss]-t[cmd])) if loss is not None and cmd is not None else None
    if loss is None:
        release = "still_touching_at_end"
    elif clear is None:
        release = "finger_loss_robot_clearance_unconfirmed"
    elif cmd is None:
        release = "separated_without_matched_command"
    elif cmd > loss:
        release = "command_after_finger_loss"
    elif measured is None or measured >= horizon:
        release = "command_then_loss_measured_opening_unconfirmed"
    else:
        release = "command_and_measured_opening_with_separation"
    e.update(release=release, opening_confirmed=bool(ok and measured is not None and measured < horizon),
             category="unknown", signals=[])
    native = _scores(d, name, lo, horizon, loss, task)
    transitions = _temporal(d, o, task, lo, end, horizon, cmd, loss, clear, native)
    e.update(native=native, transition=transitions)
    if e["kind"] == "contact_only":
        e["category"] = "touch_without_transport_evidence"
    elif task == DISH:
        if pre is not None and not o.upright[pre]:
            e["category"] = "not_upright_before_open"
        elif transitions.get("last_robot_recontact_before_loss"):
            e["category"] = "tilt_after_robot_recontact"
        elif transitions["tilt_loss"] and pre is not None and transitions["tilt_loss"]["sim_s"] >= t[cmd]:
            e["category"] = "tilt_after_open"
        elif native.get("upright_in_rack"):
            e["category"] = "scored_upright_in_rack"
        if transitions["first_rack_contact"] and abs(transitions["first_rack_contact"].get("from_cmd_ms", 1e9)) <= 150:
            e["signals"].append("rack_contact_within_150ms_of_open")
        if not transitions["upright_during_contact"]:
            e["signals"].append("no_observed_40ms_upright")
    elif task == MUG and native["n"]:
        if native.get("lost_free_thread"):
            e["category"] = "thread_lost_after_release"
        elif native.get("lost_qualification"):
            e["category"] = "lost_qualification"
        elif native.get("qualified"):
            e["category"] = "qualified_hang"
        elif native.get("threaded_free"):
            e["category"] = "released_thread_without_qualification"
        elif native.get("threaded"):
            e["category"] = "threaded_without_observed_free_thread"
        else:
            e["category"] = "no_observed_thread"
        if native.get("support_without_thread"):
            e["signals"].append("support_is_not_threading")
    if loss is not None and not ok:
        e["signals"].append("loss_without_preceding_matched_open")
    if e["simultaneous_other_hand_ms"] > 0:
        e["signals"].append("opposite_hand_contact")
    return dict(t_grasp=run.grasp, t_pre_release=pre, t_post_release_1=post, t_settled=settled,
                terminal=len(t)-1)


def contact_runs(p: Path) -> list[dict]:
    """Return supplementary per-hand operations. Denominator is still episodes.

    Do not pool with strict phases. contact_only includes incidental touches.
    t_grasp is the beginning of observed coupled transport, *not* pinch onset.
    t_pre_release is a command marker and does not imply physical separation.
    A score boundary is not an exact physical transition time.
    """
    p = Path(p)
    summary = _load(p/"summary.json")
    if summary["task"] not in (DISH, MUG):
        return []
    file = p/"physics_trace.jsonl.gz"
    d = _read(file, summary)
    runs = [r for name in d.objects for hand in range(2) for r in _operations(d, name, hand)]
    runs.sort(key=lambda r: r.lo)
    needed = defaultdict(list)
    for run in runs:
        for phase, i in _finish(d, runs, run, summary["task"]).items():
            run.event[phase] = None
            if i is not None:
                needed[int(d.line[i])].append((phase, i, run.event))
    # Only decode the selected raw rows on pass two. Keep the same snapshot
    # fields and units as the independent strict antipodal analysis.
    with gzip.open(file, "rb") as stream:
        for lineno, line in enumerate(stream, 1):
            if lineno not in needed:
                continue
            r = json.loads(line)
            for phase, i, event in needed.pop(lineno):
                r.update(line=lineno, chunk=int(d.chunk[i]), table_z=d.table_z)
                event[phase] = _snapshot(r, event["body"], event["side"])
    if needed:
        raise ValueError("Contact evidence changed between passes")
    return [r.event for r in runs]
