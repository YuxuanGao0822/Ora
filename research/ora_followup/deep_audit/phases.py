"""Streaming, per-episode physical attribution. No simulator or model imports.

Use phases(episode_dir) after the recorder closes. Categories describe observed
transitions, not latent causes. In particular a joint margin is not proof of IK
infeasibility, a rod reference plan need not be unique, and 'no stable grasp'
can include untouched distractors and legitimate non-pinch manipulation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import re


TRAY = "ball_tray_balancing"
DISH = "load_plates_into_dish_rack"
MUG = "hang_mug_on_mug_rack"
ROD = "reasoning_pnp_c_build_target_length"
GRID = {"reasoning_pnp_a_rotate_90", "reasoning_pnp_a_mirror_image", "reasoning_pnp_a_copy_offset"}
SIDES = ("left", "right")

# One uninterrupted antipodal contact run per arm and object. Do not join
# across finger contact loss. Report short pulses separately for sensitivity.
HOLD = .040
QUIET = .150
OPEN_LOOKBACK = .40
OPEN_DROP = .01


def _load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def _frames(file, n):
    """Join a block's rows to its *ending* score. Do not extrapolate from plans.

    A plan can precede execution, and the disconnect snapshot can be one step
    later than the last score. Consume through EOF also to verify the gzip CRC.
    """
    chunk = count = 0
    header = tail = None
    with gzip.open(file, "rb") as stream:
        for count, line in enumerate(stream, 1):
            row = json.loads(line)
            phase = row["phase"]
            if count == 1:
                if phase != "initial":
                    raise ValueError("No initial physics snapshot")
                header = row["meta"]
            if phase == "terminal":
                tail = row["meta"]["total_rows"]
                continue
            if phase == "plan":
                continue
            if phase == "chunk_end":
                chunk += 1
                if row["meta"]["chunk"] != chunk or row["metrics"] is None:
                    raise ValueError("Incomplete physical score boundary")
            elif phase != "initial" and chunk == n:
                continue
            row["chunk"] = chunk if phase in ("initial", "chunk_end") else chunk+1
            row["line"] = count
            yield row
    if header is None or chunk != n or tail != count:
        raise ValueError(f"Physics trace integrity failure: {chunk}/{n} chunks, {tail}/{count} rows")


def _stamp(row):
    return {k: row[k] for k in ("line", "tick", "sim_s", "chunk")}


def _angle(cos):
    return math.degrees(math.acos(max(-1., min(1., cos))))


def _degrees(rad):
    return None if rad is None else math.degrees(rad)


def _snapshot(row, name, side=None):
    o = row["objects"][name]
    p, e = o["xyz"], o["err_xyz"]
    over = o.get("overhang_m")
    result = dict(**_stamp(row), xyz=p, quat_wxyz=o["quat_wxyz"], yaw_deg=math.degrees(o["yaw"]),
                  xy_mm=1000*math.hypot(*e[:2]) if e else None, overhang_mm=None if over is None else 1000*over,
                  yaw_err_deg=_degrees(o.get("err_yaw")), axis_err_deg=o.get("axis_err_deg"),
                  upright_err_deg=o.get("upright_err_deg"), upright=o.get("upright"),
                  height_mm=1000*(p[2]-row["table_z"]), bottom_gap_mm=(
                      None if "bottom_gap_m" not in o else 1000*o["bottom_gap_m"]),
                  v_mm_s=1000*math.hypot(*o["v_xyz"]), omega_rad_s=math.hypot(*o["omega_xyz"]),
                  support=o["support"], held=[s for s in SIDES if o["grasps"][s]])
    if "vertical_cos" in o:
        result["upright_err_deg"] = _angle(o["vertical_cos"])
        result["upright"] = result["upright_err_deg"] <= 5.
    if "local_z_tilt_deg" in o:
        result["local_z_tilt_deg"] = o["local_z_tilt_deg"]
    if "in_lane" in o:
        result.update({k: o[k] for k in ("in_lane", "contained", "lying", "near_xy", "far_xy")})
    elif e is not None:
        # Decompose projection error at the *same* centre, without running any
        # counterfactual action: would an axis-aligned face fit in this cell?
        c, s = math.cos(o["pad_yaw"]), math.sin(o["pad_yaw"])
        dx, dy = abs(c*e[0]+s*e[1]), abs(c*e[1]-s*e[0])
        x, y = o["pad_half_xy"]
        result.update(center_in_cell=dx <= x and dy <= y, aligned_overhang_mm=1000*max(
            0., dx+o["half_xyz"][0]-x, dy+o["half_xyz"][1]-y))
    if side:
        a = row["arms"][side]
        # World displacement in the tool frame. Relative yaw is the projected
        # local object x axis in that frame, not a subtraction of Euler angles.
        r = a["R"]
        local = [sum(r[j][i]*(p[j]-a["xyz"][j]) for j in range(3)) for i in range(3)]
        axis = [sum(r[j][i]*o["R"][j][0] for j in range(3)) for i in range(2)]
        result.update(eef_xyz=a["xyz"], offset_mm=1000*math.hypot(*local),
                      eccentricity_mm=1000*math.hypot(*local[:2]),
                      relative_yaw_deg=math.degrees(math.atan2(axis[1], axis[0])) if math.hypot(*axis) > 1e-6 else None,
                      wrist_margin_deg=math.degrees(a["wrist_margin_rad"]), grip=a["grip"],
                      cmd_grip=a["cmd_grip"], finger_contacts=o["contact"][side])
    return result


def _initial_plans(p):
    """Conservative explicit claim extraction. Abstain on ambiguity or no target.

    A wrong point alone is insufficient. Require a target placement verb,
    unambiguous colour and overhead camera. Later classification additionally
    requires the actual pre-opening position to agree with this wrong claim.
    """
    if not (p/"text_turns.json").exists() or not (p/"episode_trace.jsonl").exists():
        return {}
    g, chat = None, set()
    with (p/"episode_trace.jsonl").open("rb") as f:
        for x in map(json.loads, f):
            if x["turn_type"] == "geometry" and x["phase"] == "initial":
                g = x["geometry"]
            if x["turn_type"] == "prompt_update":
                chat.add(x.get("turn_id"))
            if x["turn_type"] == "action":
                break
    if not g:
        return {}
    cam = g["camera"]
    f = cam["height"]/(2*math.tan(math.radians(cam["fovy"])/2))
    candidates = defaultdict(list)
    for turn in _load(p/"text_turns.json"):
        if turn.get("chunk_idx") != 0 or turn.get("turn_id") in chat:
            continue
        text = turn["text"]
        for match in re.finditer(r'\{[^{}]*"point_2d"[^{}]*\}', text):
            try:
                claim = json.loads(match.group())
            except ValueError:
                continue
            uv = claim["point_2d"]
            if (claim.get("camera") != "base_0_rgb" or not isinstance(uv, list) or len(uv) != 2
                    or not all(isinstance(c, (int, float)) and 0 <= c <= 1000 for c in uv)):
                continue
            phrase = re.split(r"[.!?;\n}]", text[:match.start()])[-1].lower()
            if not re.search(r"\b(place|put|drop|set|move|deposit)\b.*\b(on|in|at|to|onto|into)\b", phrase):
                continue
            refs = [o for o in g["objects"] if re.search(
                r"\b" + re.escape(o["label"].removesuffix(" cube")) + r"\b", phrase)]
            if len(refs) != 1 or re.search(r"\b(not|avoid|instead|maybe|either|or)\b", phrase):
                continue
            o = refs[0]
            ray = [(uv[0]/1000-.5)*cam["width"]/f, (.5-uv[1]/1000)*cam["height"]/f, -1.]
            world = [sum(a*b for a, b in zip(axis, ray)) for axis in cam["rotation"]]
            if world[2] >= -1e-8:
                continue
            scale = (o["target_xyz"][2]-cam["origin"][2])/world[2]
            xy = [cam["origin"][i]+scale*world[i] for i in (0, 1)]
            candidates[o["body"]].append(dict(turn_id=turn.get("turn_id"), uv=uv, xy=xy,
                err_mm=1000*math.dist(xy, o["target_xyz"][:2])))
    return {k: v[0] for k, v in candidates.items() if len(v) == 1}


def _ik_stops(p):
    stops = defaultdict(set)
    if not (p/"plans.jsonl").exists():
        return stops
    with (p/"plans.jsonl").open("rb") as f:
        for plan in map(json.loads, f):
            if not plan.get("changed"):
                continue
            for side, diag in plan["diagnostics"].get("arms", {}).items():
                if diag.get("changed") and any(step.get("ik_wrist_stop_with_error") for step in diag.get("rows", [])):
                    stops[diag.get("body"), side].add(plan["chunk"])
    return stops


def _classify(e, task, claim, stops):
    pre, post, settled = (e[k] for k in ("t_pre_release", "t_post_release_1", "t_settled"))
    signals = []
    e.update(signals=signals, category="unknown")
    if not e["t_grasp"]:
        e["category"] = "no_stable_grasp"
        return
    if e["min_wrist_margin_deg"] < 3:
        signals.append("wrist_within_3deg")
    hits = sorted(i for i in stops if e["t_grasp"]["chunk"] <= i <= e["last_pinched"]["chunk"])
    if hits:
        e["ik_stop_chunks"] = hits
        signals.append("ik_wrist_stop_with_residual")
    if e["loss"] is None:
        e["category"] = "held_at_end"
        return
    if not pre:
        signals.append("pinch_lost_without_matched_opening")
        return
    e["pre_to_settled_xy_mm"] = 1000*math.dist(pre["xyz"][:2], settled["xyz"][:2])
    if post:
        e["pre_to_post_xy_mm"] = 1000*math.dist(pre["xyz"][:2], post["xyz"][:2])
    if e.get("recontact"):
        signals.append("later_robot_recontact")
    e["lift_since_grasp_mm"] = (e["peak_z_m"]-e["t_grasp"]["xyz"][2])*1000
    e["transport_xy_mm"] = 1000*math.dist(e["t_grasp"]["xyz"][:2], pre["xyz"][:2])
    if task in GRID | {ROD, DISH} and e["lift_since_grasp_mm"] < 5 and e["transport_xy_mm"] < 25:
        signals.append("limited_transport_before_opening")
        return
    if task in GRID:
        if claim:
            e["claim_distance_mm"] = 1000*math.dist(claim["xy"], pre["xyz"][:2])
            if (claim["err_mm"] >= 50 and e["claim_distance_mm"] <= 20
                    and not pre["center_in_cell"] and e["first_on_body"]):
                signals.append("explicit_wrong_point_matches_pre_release")
        if pre["overhang_mm"] > 1e-6 and pre["aligned_overhang_mm"] <= 1e-6:
            signals.append("orientation_explains_overhang_at_fixed_xy")
        if not pre["center_in_cell"]:
            signals.append("pre_center_outside_cell")
        before = pre["overhang_mm"] <= 1e-6 and pre["upright"]
        after = settled["overhang_mm"] <= 1e-6 and settled["upright"]
    elif task == ROD:
        # A legal chain need not use this order, or even this bar. Only
        # classify orientation of a bar overlapping the lane, not membership.
        if not pre["in_lane"]:
            signals.append("outside_lane_before_open")
            return
        before = pre["contained"] and abs(pre["yaw_err_deg"]) <= 5 and pre["lying"]
        after = settled["contained"] and abs(settled["yaw_err_deg"]) <= 5 and settled["lying"]
        if abs(pre["yaw_err_deg"]) > 5:
            signals.append("rod_planar_axis_outside_5deg")
    elif task == DISH and pre["upright"] is not None:
        before, after = pre["upright"], settled["upright"]
        if not e["upright_while_pinched"]:
            signals.append("never_upright_while_pinched")
        if not pre["support"]["rack"] and settled["support"]["rack"]:
            signals.append("rack_contact_after_opening")
    elif task == MUG:
        # Collision geoms on v2 racks can be anonymous, so use per-mug
        # native threading, load and release metrics at score boundaries.
        if pre["support"]["rack"] and not settled["support"]["rack"]:
            signals.append("rack_contact_lost")
        return
    else:
        return
    e.update(pre_geometry_ok=bool(before), settled_geometry_ok=bool(after))
    if "explicit_wrong_point_matches_pre_release" in signals:
        e["category"] = "planning_error_signal"
    elif not before:
        if hits and ("orientation_explains_overhang_at_fixed_xy" in signals or
                     "rod_planar_axis_outside_5deg" in signals):
            e["category"] = "grasp_yaw_or_limit_signal"
        else:
            e["category"] = "pre_release_error"
    elif e["settled_source"] != "quiet_window":
        signals.append("settling_censored")
    elif after:
        e["category"] = "geometry_maintained"
    elif not e.get("recontact") and not e["shared"] and not settled["support"]["robot"]:
        e["category"] = "release_slip_or_drop_signal"
    else:
        signals.append("post_release_change_with_intervening_contact")


class _Grasps:
    """Keep only open contact runs and unsettled events in memory."""

    def __init__(self):
        self.active = {}
        self.waiting = []
        self.events = []
        self.short = Counter()
        self.longest = defaultdict(float)
        self.touched = set()
        self.geometric = set()

    def observe(self, row, prev):
        now = row["sim_s"]
        for name, o in row["objects"].items():
            if o["support"]["gripper"]:
                self.touched.add(name)
            for j, side in enumerate(SIDES):
                key = name, side
                pinched = o["grasps"][side]
                if not pinched and key not in self.active:
                    continue
                a = row["arms"][side]
                if key not in self.active:
                    self.active[key] = dict(start=row, opening=None, post=None, shared=False,
                        min_wrist=math.inf, upright=False, peg=False, peak=row["sim_s"], max_z=o["xyz"][2])
                run = self.active[key]
                if pinched:
                    run["shared"] |= all(o["grasps"].values())
                    run["min_wrist"] = min(run["min_wrist"], a["wrist_margin_rad"])
                    run["upright"] |= bool(o.get("upright"))
                    run["peg"] |= o["support"]["peg"]
                    if o["xyz"][2] > run["max_z"]:
                        run.update(max_z=o["xyz"][2], peak=now)
                if prev and row["opening"][j] and not prev["opening"][j] and prev["objects"][name]["grasps"][side]:
                    run.update(opening=prev, opened_at=now, post=None)
                before = run["opening"]
                if before and row["phase"] == "chunk_end" and run["post"] is None and now > run["opened_at"]:
                    run["post"] = row
                if not pinched:
                    self.finish(key, prev, row)
        retained = []
        for state in self.waiting:
            e = state["event"]
            name, side = e["body"], e["side"]
            o = row["objects"][name]
            contact = o["support"]["robot"]
            if not contact:
                state["clear"] = True
            elif state["clear"] and "recontact" not in e and e["t_settled"] is None:
                e["recontact"] = _stamp(row)
            if e["t_pre_release"] and not e["t_post_release_1"] and row["phase"] == "chunk_end" and now > e["opened_s"]:
                e["t_post_release_1"] = _snapshot(row, name, side)
            if e["t_settled"] is None:
                if o["grasps"][side]:
                    e.update(t_settled=_snapshot(prev, name, side), settled_source="before_repinch")
                elif (not any(o["grasps"].values()) and math.hypot(*o["v_xyz"]) <= .010
                      and math.hypot(*o["omega_xyz"]) <= .15):
                    if state["quiet"] is None:
                        state["quiet"] = row
                    if now-state["quiet"]["sim_s"] >= QUIET-1e-8:
                        e.update(t_settled=_snapshot(state["quiet"], name, side), settled_source="quiet_window")
                else:
                    state["quiet"] = None
            if not e["t_settled"] or (e["t_pre_release"] and not e["t_post_release_1"]):
                retained.append(state)
        self.waiting = retained

    def finish(self, key, last, lost):
        name, side = key
        run = self.active.pop(key)
        begin = run["start"]
        duration = (lost or last)["sim_s"]-begin["sim_s"]
        self.longest[name] = max(self.longest[name], duration)
        if duration < HOLD-1e-8:
            self.short[name] += 1
            return
        e = dict(body=name, side=side, kind="grasp", first_on_body=name not in self.geometric,
                 t_grasp=_snapshot(begin, name, side), t_pre_release=None, t_post_release_1=None, t_settled=None,
                 min_wrist_margin_deg=math.degrees(run["min_wrist"]), shared=run["shared"],
                 upright_while_pinched=run["upright"], peg_while_pinched=run["peg"],
                 peak_z_m=run["max_z"], peak_z_s=run["peak"], hold_ms=duration*1000, last_pinched=_stamp(last),
                 loss=_stamp(lost) if lost else None, settled_source=None)
        before = run["opening"]
        if lost and before and lost["sim_s"]-run["opened_at"] <= OPEN_LOOKBACK:
            drop = before["arms"][side]["cmd_grip"]-lost["arms"][side]["cmd_grip"]
            if drop >= OPEN_DROP:
                e.update(t_pre_release=_snapshot(before, name, side), opened_s=run["opened_at"],
                         cmd_open_delta=drop, t_post_release_1=(
                             _snapshot(run["post"], name, side) if run["post"] else None))
        self.geometric.add(name)
        self.events.append(e)
        if lost:
            self.waiting.append(dict(event=e, clear=False, quiet=None))

    def close(self, row, task, claims, stops):
        for key in list(self.active):
            self.finish(key, row, None)
        for name in row["objects"]:
            if name not in self.geometric:
                self.events.append(dict(body=name, side=None, kind="no_stable_grasp",
                    gripper_contact=name in self.touched, longest_ms=1000*self.longest[name],
                    t_grasp=None, t_pre_release=None, t_post_release_1=None, t_settled=None))
        self.events.sort(key=lambda e: (e["t_grasp"] or row)["tick"])
        seen = set()
        for e in self.events:
            name, side = e["body"], e["side"]
            if side:
                e["first_on_body"] = name not in seen
                seen.add(name)
            e["terminal"] = _snapshot(row, name, side)
            if not e["t_settled"]:
                e.update(t_settled=e["terminal"], settled_source="terminal")
            _classify(e, task, claims.get(name), stops.get((name, side), ()))
        return self.events


def _tray_point(row):
    s = row["scene"]
    tray = next(o for o in row["objects"].values() if o["joint"] == "ball_tray_joint")
    return dict(**_stamp(row), **s, tray_vz_mm_s=1000*tray["v_xyz"][2],
                eef_height_diff_mm=1000*(row["arms"]["left"]["xyz"][2]-row["arms"]["right"]["xyz"][2]),
                gripper_opening=row["opening"])


def _tray(out, row, prev):
    m, s = row["metrics"] or {}, row["scene"]
    if m:
        for flag in ("both_handles_gripped", "lifted", "current_balanced", "hold_complete", "settling",
                     "ball_lost_after_hold", "early_placement", "late_placement", "rough_placement"):
            if m.get(flag) and flag not in out:
                out[flag] = _tray_point(row)
        out["peak_hold_s"] = max(out.get("peak_hold_s", 0.), m.get("continuous_hold_s") or 0.)
        out["required_s"] = m.get("hold_duration_s")
        out["native_end"] = {k: m.get(k) for k in (
            "inside_tray", "ball_lost_after_hold", "hold_complete", "ball_dropped", "handles_held", "success")}
        if s["inside_tray"] != m.get("inside_tray"):
            out["inside_disagreements"] = out.get("inside_disagreements", 0) + 1
    if not prev:
        return
    old = prev["scene"]
    hold = out.get("hold_complete")
    if hold:
        out["max_tilt_after_hold_deg"] = max(out.get("max_tilt_after_hold_deg", 0.), s["tray_tilt_deg"])
        out["max_abs_dh_after_hold_mm"] = max(out.get("max_abs_dh_after_hold_mm", 0.),
                                              abs(s["handle_height_diff_m"])*1000)
    for key, flag, value in (
        ("exit", "inside_tray", False), ("drop", "ball_dropped", True),
        ("table_return", "tray_table_contact", True), ("handle_loss", "both_handles_gripped", False),
        ("ball_contact_loss", "ball_tray_contact", False)):
        if s[flag] != value or old[flag] == value:
            continue
        if key not in out:
            out[key] = _tray_point(row)
        if hold and key+"_after_hold" not in out:
            point = _tray_point(row)
            point.update(ms_since_confirmation=(row["sim_s"]-hold["sim_s"])*1000,
                         edge_resolution_ms=1000*(row["sim_s"]-prev["sim_s"]))
            out[key+"_after_hold"] = point
            if key == "exit":
                point["context"] = (
                    "on_table_hands_clear" if s["tray_table_contact"] and not any(s["handle_contacts"])
                    else "on_table_handle_contact" if s["tray_table_contact"] else
                    "descending" if point["tray_vz_mm_s"] < -5. else "off_table_other")
                out["before_exit_after_hold"] = _tray_point(prev)


def _plates(out, row, prev):
    m = row["metrics"] or {}
    for name, o in row["objects"].items():
        if o.get("upright") is None:
            continue
        result = out.setdefault(name, {})
        support = o["support"]
        if support["rack"] and "rack_contact" not in result:
            result["rack_contact"] = _stamp(row)
        if o["upright"] and "upright" not in result:
            result["upright"] = _stamp(row)
        if m and name in m["plate_names"]:
            i = m["plate_names"].index(name)
            result.update(end_in_rack=m["plate_in_rack_mask"][i],
                          end_upright_in_rack=m["plate_upright_in_rack_mask"][i])
            if result["end_upright_in_rack"] and "scored_upright" not in result:
                result["scored_upright"] = _stamp(row)
        if not prev or "fall" in result:
            continue
        old = prev["objects"][name]
        if "scored_upright" in result and support["robot"] and not old["support"]["robot"]:
            result["last_robot_recontact"] = _stamp(row)
        if "scored_upright" in result and old["upright"] and not o["upright"]:
            result.update(fall=_stamp(row), fall_support=support, fall_held=any(o["grasps"].values()))
            if "last_robot_recontact" in result:
                result["ms_since_recontact"] = 1000*(row["sim_s"]-result["last_robot_recontact"]["sim_s"])


def _numbers(x):
    if isinstance(x, (list, tuple)):
        return [v for a in x for v in _numbers(a)]
    if isinstance(x, (float, int)):
        return [x]
    return []


def _mug(out, row, prev):
    m = row["metrics"] or {}
    if m:
        for i, name in enumerate(m.get("mug_names",())):
            cup = out.setdefault("official",{}).setdefault(name,{})
            threaded = bool(m["mug_threaded"][i])
            released = bool(m["mug_released"][i])
            stable = bool(m["mug_stable"][i] and m.get("rack_stable"))
            supported = max(m["mug_peg_support_n"][i],default=0.)
            dwell = m["mug_settling_seconds"][i]
            point = dict(**_stamp(row),threaded=threaded,released=released,stable=stable,
                         support_n=supported,dwell_s=dwell,robot=m["mug_touching_robot"][i])
            cup["final"] = point
            for field, flag in (("threaded",threaded), ("threaded_free",threaded and released),
                                ("supported_free",released and threaded and supported > 0.),
                                ("qualified",name in m["mugs_hanging"]),
                                ("lost_thread","threaded" in cup and not threaded),
                                ("lost_free","threaded_free" in cup and not threaded),
                                ("lost_qualified","qualified" in cup and name not in m["mugs_hanging"])):
                if flag and field not in cup:
                    cup[field] = point
            if dwell > cup.get("peak_dwell_s",0.):
                cup.update(peak_dwell_s=dwell,peak_dwell=point)
        if m.get("num_mugs_hanging") and "first_hanging" not in out:
            out["first_hanging"] = _stamp(row)
        signals = {k: v for k, v in m.items() if k.startswith("mug_") or k == "num_mugs_hanging"}
        out["native_end"] = signals
        current = max(_numbers(m.get("mug_peg_support_n")) or [0])
        if current > out.get("peak_support_n", 0.):
            out.update(peak_support_n=current, at_peak_support=dict(**_stamp(row), metrics=signals))
        if "first_hanging" in out and m.get("num_mugs_hanging") == 0 and "lost_hanging" not in out:
            out.update(lost_hanging=dict(**_stamp(row), metrics=signals))
    for name, o in row["objects"].items():
        if not o["joint"].startswith("mug_"):
            continue
        cup = out.setdefault("cups", {}).setdefault(name, {})
        if o["support"]["peg"] and "peg_contact" not in cup:
            cup["peg_contact"] = _stamp(row)
        if o["support"]["peg"] and not o["support"]["gripper"] and "released_peg" not in cup:
            cup["released_peg"] = _stamp(row)
        if prev and "released_peg" in cup and "lost_peg" not in cup:
            if prev["objects"][name]["support"]["peg"] and not o["support"]["peg"]:
                cup["lost_peg"] = _snapshot(row, name)
        cup.update(end_peg=o["support"]["peg"], end_table=o["support"]["table"])


def phases(p: Path) -> dict:
    """Return compact summaries with 1-based line numbers in physics_trace.jsonl.gz.

    One row per stable *arm-object* run, plus a placeholder for each body with
    none. Never count this mixed table as independent trials. A terminal
    fallback is explicitly censored and does not certify settling.
    """
    p = Path(p)
    summary = _load(p/"summary.json")
    task = summary["task"]
    trace = p/"physics_trace.jsonl.gz"
    ep = {k: summary.get(k) for k in (
        "task", "seed", "arm", "success", "chunks", "termination_reason", "privileged", "split")}
    ep.update(available=trace.is_file(), trace=trace.name)
    if not ep["available"]:
        # For instance the pre-existing knapsack controls have no native trace.
        return dict(events=[], episode=ep)
    claims = _initial_plans(p) if task in GRID else {}
    stops = _ik_stops(p) if summary["arm"] in {"micro", "combined", "pregrasp"} else {}
    study = _Grasps()
    prev = None
    timing = dict(stable_ms=1000*HOLD, max_open_to_loss_ms=1000*OPEN_LOOKBACK, min_cmd_open=OPEN_DROP,
                  quiet_ms=1000*QUIET, quiet_max_mm_s=10., quiet_max_rad_s=.15,
                  t_post_release_1="first score strictly after opening onset, possibly still pinched",
                  settled="first sustained quiet sample, otherwise pre-repinch or terminal as marked")
    ep.update(method=timing, explicit_initial_targets=claims, tray={}, plates={}, mug={}, max_connected_mm=None,
              max_placed=None, max_grasped=0, max_gap_ms=0., native_boundaries=0)
    for row in _frames(trace, summary["chunks"]):
        if prev is None:
            meta = row["meta"]
            if (meta["task"], meta["seed"]) != (task, summary["seed"]):
                raise ValueError("Mismatched physical trace identity")
            table = meta["table_z_m"]
            ep.update(dt_ms=1000*meta["dt_s"], stride=meta["tick_stride"], start_s=row["sim_s"],
                      profile=meta.get("profile"), collision_roles={k: len(v) for k, v in
                          meta.get("collision_roles", {}).items()})
        else:
            delta = row["tick"]-prev["tick"]
            if delta < 0 or delta > ep["stride"]:
                raise ValueError(f"Unexpected native tick gap {delta} at line {row['line']}")
            ep["max_gap_ms"] = max(ep["max_gap_ms"], 1000*(row["sim_s"]-prev["sim_s"]))
        row["table_z"] = table
        if row["phase"] == "chunk_end":
            ep["native_boundaries"] += 1
            m = row["metrics"]
            for field, target in (("connected_mm", "max_connected_mm"), ("num_placed", "max_placed"),
                                  ("num_grasped", "max_grasped")):
                if isinstance(m.get(field), (int, float)):
                    ep[target] = max(ep[target] or 0, m[field])
        study.observe(row, prev)
        if task == TRAY:
            _tray(ep["tray"], row, prev)
        elif task == DISH:
            _plates(ep["plates"], row, prev)
        elif task == MUG:
            _mug(ep["mug"], row, prev)
        prev = row
    events = study.close(prev, task, claims, stops)
    grasps = [e for e in events if e["kind"] == "grasp"]
    ep.update(n_grasps=len(grasps), n_grasped_objects=len(study.geometric), n_bodies=len(prev["objects"]),
              n_pre_release=sum(e["t_pre_release"] is not None for e in grasps), end_s=prev["sim_s"],
              n_settled=sum(e["settled_source"] == "quiet_window" for e in grasps),
              n_pinches_under_40ms=sum(study.short.values()), brief_pinches_by_body=dict(study.short),
              categories=dict(Counter(e["category"] for e in events)),
              signals=dict(Counter(k for e in events for k in e["signals"])),
              targets=[k for k, o in prev["objects"].items() if o["target"] is not None])
    return dict(events=events, episode=ep)
