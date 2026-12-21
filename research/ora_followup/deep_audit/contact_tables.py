"""Descriptive Base contact tables from already verified phase and transport records.

Native scores are observed at chunk boundaries. Physical events use trace time.
An object is a named entry in a native mask. A carried segment is one hand's
transport proxy and can overlap another segment. Neither is an independent trial.
"""
from collections import defaultdict
from statistics import median, quantiles


DISH = "load_plates_into_dish_rack"
MUG = "hang_mug_on_mug_rack"
TRAY = "ball_tray_balancing"
SPLITS = {"exploratory": range(5), "held_out": range(5, 10), "all": range(10)}
POINTS = ("t_grasp", "t_pre_release", "t_post_release_1", "t_settled")


def _time(event):
    return None if not event else round(1000 * event["sim_s"], 6)


def _objects(ep):
    for body, p in ep["plates"].items():
        if "end_in_rack" not in p:
            continue
        fall = _time(p.get("fall"))
        score = _time(p.get("scored_upright"))
        touch = _time(p.get("last_robot_recontact"))
        gap = None if fall is None or touch is None else fall - touch
        yield dict(body=body, scored=score is not None, scored_ms=score, tilt_loss_ms=fall,
                   loss_if_scored=None if score is None else fall is not None,
                   score_to_loss_ms=None if fall is None else fall - score,
                   last_recontact_ms=touch, recontact_to_loss_ms=gap,
                   last_recontact_precedes_loss_if_lost=None if fall is None else gap is not None and gap > 0,
                   robot_at_loss=p.get("fall_support", {}).get("robot"), held_at_loss=p.get("fall_held"),
                   final_in_rack=p["end_in_rack"], final_upright_in_rack=p["end_upright_in_rack"])
    if ep["task"] != MUG:
        return
    native = ep["mug"]["native_end"]
    for i, body in enumerate(native["mug_names"]):
        p = ep["mug"]["official"][body]
        last = p["final"]
        lost = p.get("lost_qualified")
        support = [f for f, hit in zip(native["mug_peg_support_n"][i],
                                       native["mug_threaded_pegs"][i], strict=True) if hit]
        yield dict(body=body, ever_threaded="threaded" in p, ever_threaded_free="threaded_free" in p,
                   lost_thread_if_threaded=None if "threaded" not in p else "lost_thread" in p,
                   lost_thread_if_free=None if "threaded_free" not in p else "lost_free" in p,
                   ever_qualified="qualified" in p, loss_if_qualified=None if "qualified" not in p else bool(lost),
                   still_threaded_at_qualification_loss=None if not lost else lost["threaded"],
                   final_threaded=last["threaded"], final_any_support_n=last["support_n"],
                   final_qualified=any(native["mug_qualified_pegs"][i]),
                   final_threaded_peg_support_n=max(support, default=0.),
                   final_support_without_thread=last["support_n"] > 0 and not last["threaded"],
                   **{k+"_ms": _time(p.get(k)) for k in ("threaded", "threaded_free", "qualified",
                                                          "lost_thread", "lost_free", "lost_qualified")})


def _transport(r):
    pre = r["t_pre_release"]
    post = r["t_post_release_1"]
    clear = _time(r["robot_clear"])
    loss = _time(r["finger_loss"])
    quiet = r["settled_source"] == "quiet_window"
    t, n = r["transition"], r["native"]
    row = {k: r[k] for k in ("body", "side", "operation_index", "active", "category", "release",
                              "opening_confirmed", "settled_source", "censored_by_pickup")}
    row.update(matched_pre=bool(pre), matched_post=bool(post), quiet=quiet,
               matched_quiet=bool(pre and post and quiet), confirmed_clear=clear is not None,
               robot_contact_at_post=None if not post else post["support"]["robot"],
               opposite_hand_contact=r["simultaneous_other_hand_ms"] > 0,
               command_ms=_time(r["command_open"]), measured_ms=_time(r["measured_open"]),
               finger_loss_ms=loss, robot_clear_ms=clear, recontact_ms=_time(t["robot_recontact"]),
               recontact_to_loss_ms=t.get("recontact_to_loss_ms"),
               **{k+"_ms": _time(r[k]) for k in POINTS if k != "t_settled" or quiet})
    if r["task"] == DISH:
        row.update(pre_upright=None if not pre else pre["upright"],
                   tilt_loss_by_post_if_pre_upright=None if not (pre and pre["upright"] and post)
                   else not post["upright"],
                   tilted_at_quiet_if_pre_upright=None if not (pre and pre["upright"] and quiet)
                   else not r["t_settled"]["upright"],
                   no_40ms_upright_during_contact=not t["upright_during_contact"],
                   rack_contact_ms=_time(t["first_rack_contact"]), tilt_loss_ms=_time(t["tilt_loss"]),
                   rack_near_open_if_matched=None if not pre else
                   "rack_contact_within_150ms_of_open" in r["signals"])
    elif n["n"]:
        row.update(observed_free_thread="threaded_free" in n,
                   free_thread_with_matching_support="supported_free" in n,
                   support_without_thread="support_without_thread" in n,
                   thread_loss_score_ms=_time(t["thread_loss_score"]))
    return row


def _tray(t):
    exit_point = t.get("exit_after_hold")
    result = dict(confirmed_hold="hold_complete" in t, peak_hold_s=t["peak_hold_s"],
                  native_loss_flag="ball_lost_after_hold" in t, inside_disagreements=t.get("inside_disagreements", 0),
                  exit_if_confirmed=None if "hold_complete" not in t else bool(exit_point),
                  **{key+"_ms": _time(t.get(key)) for key in (
                      "hold_complete", "exit", "exit_after_hold", "ball_lost_after_hold",
                      "drop_after_hold", "table_return_after_hold", "handle_loss_after_hold")})
    if exit_point:
        result.update(exit_context=exit_point["context"], edge_resolution_ms=exit_point["edge_resolution_ms"],
                      both_handles_at_exit=exit_point["both_handles_gripped"],
                      descending_off_table_at_exit=exit_point["context"] == "descending",
                      table_contact_at_exit=exit_point["tray_table_contact"],
                      hold_to_exit_ms=exit_point["ms_since_confirmation"],
                      exit_abs_dh_mm=abs(1000 * exit_point["handle_height_diff_m"]),
                      exit_tilt_deg=exit_point["tray_tilt_deg"])
    return result


def _tray_points(t):
    for key in ("hold_complete", "before_exit_after_hold", "exit_after_hold", "ball_lost_after_hold",
                "handle_loss_after_hold", "table_return_after_hold", "drop_after_hold"):
        if key in t:
            p = t[key]
            yield dict(point=key, sim_ms=_time(p), line=p["line"], chunk=p["chunk"],
                       dh_mm=1000 * p["handle_height_diff_m"], eef_dh_mm=p["eef_height_diff_mm"],
                       tilt_deg=p["tray_tilt_deg"], vz_mm_s=p["tray_vz_mm_s"],
                       both_handles=p["both_handles_gripped"], on_table=p["tray_table_contact"],
                       inside=p["inside_tray"], dropped=p["ball_dropped"])


def _distribution(samples, fraction=False):
    values = [sum(xs)/len(xs) if fraction else median(xs) for xs in samples.values() if xs]
    q = quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
    return dict(within_seed="fraction" if fraction else "median", n_seeds=len(values),
                q1=q[0] if q else None, median=q[1] if q else None, q3=q[2] if q else None,
                iqr=q[2]-q[0] if q else None)


def _stages(rows, meta):
    # Per-seed medians prevent long episodes from dominating. The matched
    # subset requires pre/post observations and an uncensored quiet interval.
    angle = "upright_err_deg" if meta["task"] == DISH else "local_z_tilt_deg"
    for subset in ("available", "matched_quiet"):
        for point in POINTS:
            groups = defaultdict(list)
            for r in rows:
                quiet = r["settled_source"] == "quiet_window"
                if subset == "matched_quiet" and not (r["t_pre_release"] and r["t_post_release_1"] and quiet):
                    continue
                if r[point] and (point != "t_settled" or quiet):
                    groups[r["seed"]].append(r[point])
            for metric in ("height_mm", angle, "eccentricity_mm", "wrist_margin_deg", "robot", "table"):
                field = "support" if metric in ("robot", "table") else None
                samples = {s: [float(p[field][metric] if field else p[metric]) for p in points
                               if field or p.get(metric) is not None] for s, points in groups.items()}
                yield dict(**meta, subset=subset, point=point, metric=metric,
                           segments=sum(map(len, samples.values())), **_distribution(samples, bool(field)))


def summarize_contacts(episodes, runs) -> dict[str, list[dict]]:
    """Pass the 70 episode dicts and 20-episode contact_review runs.

    Missing conditional observations do not enter flag denominators. Time
    columns use simulated milliseconds. Contact timings alone cannot prove causation.
    """
    contacts = [e for e in episodes if e["task"] in (DISH, MUG, TRAY)]
    selected = {(e["task"], e["seed"]): e for e in contacts}
    expected = {(t, i) for t in (DISH, MUG, TRAY) for i in SPLITS["all"]}
    if set(selected) != expected or len(selected) != len(contacts):
        raise ValueError("Need all Base contact episodes")
    by_key = defaultdict(list)
    seen = set()
    for r in runs:
        key = (r["task"], r["seed"])
        index = (*key, r["operation_index"])
        if (key not in selected or r["task"] == TRAY or index in seen or r["arm"] != "base"
                or r["privileged"] or r["success"] != selected[key]["success"]):
            raise ValueError("Unexpected contact run")
        seen.add(index)
        if r["kind"] == "carried":
            by_key[key].append(r)
    scenes, objects, carried, tray, totals, stages, metrics = [], [], [], [], [], [], []
    for (task, seed), ep in sorted(selected.items()):
        if ep["arm"] != "base" or ep["privileged"] or not ep["available"]:
            raise ValueError("Expected observed Base trajectories")
        meta = dict(task=task, seed=seed, split=ep["split"], arm="base", privileged=False)
        scene = dict(**meta, success=ep["success"])
        if task == TRAY:
            scene.update(_tray(ep["tray"]))
            tray.extend({**meta, **p} for p in _tray_points(ep["tray"]))
        else:
            obs = list(_objects(ep))
            segments = by_key[task, seed]
            scene.update(listed=len(obs), carried_segments=len(segments),
                         carried_objects=len({r["body"] for r in segments}))
            if task == MUG:
                scene["final_hanging"] = ep["mug"]["native_end"]["num_mugs_hanging"]
            objects.extend({**meta, **o} for o in obs)
            carried.extend({**meta, **_transport(r)} for r in segments)
        scenes.append(scene)
    for task in (DISH, MUG, TRAY):
        for split, seeds in SPLITS.items():
            meta = dict(task=task, split=split, arm="base", privileged=False, episodes=len(seeds))
            if task != TRAY:
                subset = [r for s in seeds for r in by_key[task, s]]
                stages.extend(_stages(subset, meta))
            for unit, table in (("episode", scenes), ("listed_object", objects), ("carried_segment", carried)):
                group = [x for x in table if x["task"] == task and x["seed"] in seeds]
                for metric in ("score_to_loss_ms", "recontact_to_loss_ms", "exit_abs_dh_mm",
                               "exit_tilt_deg", "hold_to_exit_ms", "final_hanging"):
                    if not any(x["task"] == task and metric in x for x in table):
                        continue
                    samples = defaultdict(list)
                    for x in group:
                        if x.get(metric) is not None:
                            samples[x["seed"]].append(x[metric])
                    metrics.append(dict(**meta, unit=unit, metric=metric, rows=len(group),
                                        observed=sum(map(len, samples.values())), **_distribution(samples)))
                flags = {k for row in table if row["task"] == task for k, v in row.items()
                         if isinstance(v, bool) and k != "privileged"}
                for flag in sorted(flags):
                    observed = [x for x in group if x.get(flag) is not None]
                    yes = [x for x in observed if x[flag]]
                    totals.append(dict(**meta, unit=unit, flag=flag, rows=len(group), observed=len(observed),
                                       yes=len(yes), observed_seeds=sorted({x["seed"] for x in observed}),
                                       yes_seeds=sorted({x["seed"] for x in yes})))
    return dict(contact_scene=scenes, contact_totals=totals, contact_stages=stages,
                contact_objects=objects, contact_carried=carried, contact_tray=tray, contact_metrics=metrics)
