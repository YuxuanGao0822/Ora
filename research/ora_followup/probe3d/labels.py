"""Privileged labels for a synchronized, unmodified deep-audit observation.

Input units: MuJoCo metres, radians, scalar-first quaternions. Outputs: mm,
degrees and dimensionless targets. Only the ball is expressed in a local
frame. End effector geometry, contacts and all auxiliary fields returned here
are for supervision and sampling diagnostics only, never encoder inputs.

The object choice uses this instant, never a later grasp, outcome, or score.
The phase is a sampling heuristic, not a retrospective estimate of an event.
"""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np


SIDES = ("left", "right")


def _vec(x):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected a finite 3-vector")
    return a


def _rotation(wxyz):
    q = np.asarray(wxyz, dtype=np.float64)
    if q.shape != (4,) or not np.isclose(np.linalg.norm(q), 1., atol=1e-6):
        raise ValueError("Bad wxyz quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def _active(frame, names):
    """Choose a pinched object, then a touched one, then proximity.

    For bars and cubes the distance is from the gripper site to the oriented
    box. For mugs use body origin. No target or class enters this ranking.
    """
    choices = []
    for name in names:
        obj = frame["objects"][name]
        for side in SIDES:
            p = _vec(frame["arms"][side]["xyz"]) - _vec(obj["xyz"])
            if obj.get("half_xyz") is not None:
                p = np.maximum(0., np.abs(_rotation(obj["quat_wxyz"]).T @ p) - _vec(obj["half_xyz"]))
            finger = obj["contact"][side]
            rank = 0 if obj["grasps"][side] else 1 if all(finger) else 2 if any(finger) else 3
            choices.append((rank, float(np.linalg.norm(p)), name, side))
    rank, dist, name, side = min(choices)
    return dict(active=name, active_side=side, active_distance_mm=dist*1000,
                active_mode=("pinch", "two_fingers", "touch", "nearest")[rank],
                held=rank == 0, touch=rank < 3,
                held_count=sum(any(frame["objects"][n]["grasps"].values()) for n in names))


def _phase(frame, info):
    """Opening while held or held over a nearby target gives a release candidate."""
    side = info["active_side"]
    obj = frame["objects"][info["active"]]
    opening = bool(frame["opening"][SIDES.index(side)])
    if info["held"]:
        if opening or (info["near"] and obj["v_xyz"][2] <= .01):
            return "pre_release"
        return "carry"
    if info["touch"]:
        return "contact"
    if obj["v_xyz"][2] < -.02 and not obj["support"]["table"]:
        return "fall"
    if info["near"] or obj["support"]["rack"]:
        return "hover"
    return "pregrasp"


def _bar(obj, meta):
    # BarLengthLayout._build_instance uses +y and the translated lane x.
    axis = _rotation(obj["quat_wxyz"])[:, 0]
    projected = math.hypot(axis[0], axis[1])
    if projected < 1e-8:
        signed = pair = aligned = None
    else:
        theta = (math.atan2(axis[1], axis[0]) % math.pi) - math.pi/2
        signed = math.degrees(theta)
        pair = [math.sin(2*theta), math.cos(2*theta)]
        aligned = 1 if abs(signed) < 20 else 0 if abs(signed) >= 70 else None
        if abs(math.sin(theta-obj["err_yaw"])) > 1e-6:
            raise ValueError("Bar yaw disagrees with the native pose record")
    expected = np.array([obj["pad_center_xy"][0], -.15, meta["table_z_m"]])
    marker = meta.get("lane_start_xyz")
    start = _vec(marker) if marker is not None else expected
    if not np.allclose(expected[:2], start[:2], rtol=0, atol=1e-6):
        raise ValueError("Inconsistent lane start")
    delta = _vec(obj["xyz"]) - start
    return dict(bar_yaw_sincos=pair, bar_yaw_deg=signed, bar_aligned_cls=aligned,
                bar_projection_norm=projected, bar_lane_offset_3d=(1000*delta).tolist(),
                bar_lane_start_source="marker" if marker is not None else "table_plane",
                near=bool(obj["in_lane"] or abs(delta[0]) < .04))


@lru_cache(maxsize=32)
def _grid(seed, half):
    # Exactly the seed/geometry used by probes.ground._grid. The first six
    # markers are the source pattern, the last six the answer lattice.
    from ora.sim.abc.tasks.reasoning_pnp.group_a.layout import GRID_ANSWER_BODIES, grid_instance
    goal = grid_instance("rotate", seed, half).goal
    cells = np.array([goal["marker_bodies"][f"s30a_grid_cell{i}"][:2] for i in range(6,12)])
    return dict(zip(GRID_ANSWER_BODIES, goal["targets"], strict=True)), cells, goal["rotation_degrees"]


def _cube(obj, meta, name):
    targets, cells, angle = _grid(int(meta["seed"]), tuple(obj["half_xyz"]))
    t, xyz = _vec(obj["target"]), _vec(obj["xyz"])
    expected = [*targets[name], meta["table_z_m"] + obj["half_xyz"][2]]
    if not np.allclose(expected, t, rtol=0, atol=1e-6):
        raise ValueError("The recovered answer cell differs from the native assignment")
    correct = int(np.argmin(np.linalg.norm(cells-t[:2], axis=1)))
    if not np.allclose(cells[correct], t[:2], rtol=0, atol=1e-6):
        raise ValueError("Cube assignment outside the answer lattice")
    nearest = int(np.argmin(np.linalg.norm(cells-xyz[:2], axis=1)))
    nearest_delta = xyz - np.r_[cells[nearest],t[2]]
    delta = xyz-t
    # Check the signed footprint independently of the recorder. Include roll,
    # pitch and the projected height of all eight corners, not centre only.
    c, s = math.cos(obj["pad_yaw"]), math.sin(obj["pad_yaw"])
    local = np.array([[c,s],[-s,c]])
    extent = np.abs(local @ _rotation(obj["quat_wxyz"])[:2]) @ _vec(obj["half_xyz"])
    margin = float(np.max(np.abs(local @ delta[:2]) + extent - obj["pad_half_xy"]))
    excess = float(obj["overhang_m"])
    if abs(max(margin,0.)-excess) > 1e-7:
        raise ValueError("Footprint disagrees with the logged overhang")
    return dict(cube_slot_offset_3d=(1000*delta).tolist(),
                cube_nearest_offset_3d=(1000*nearest_delta).tolist(),
                cube_nearest_is_correct=nearest == correct,
                cube_rotation_deg=float(angle), cube_overhang_cls=int(excess > 0.),
                cube_overhang_mm=1000*excess, cube_signed_margin_mm=1000*margin,
                near=bool(np.linalg.norm(nearest_delta[:2]) < .04))


def _tray(frame, meta):
    s = frame["scene"]
    if list(meta["handle_order"]) != list(SIDES):
        raise ValueError("Handle order is ambiguous")
    left, right = s["handle_heights_m"]
    if abs((left-right)-s["handle_height_diff_m"]) > 1e-8:
        raise ValueError("Inconsistent handle delta")
    if s["ball_dropped"] or not s["inside_tray"]:
        phase = "fall"
    elif not s["tray_table_contact"]:
        phase = "carry" if s["both_handles_gripped"] else "hover"
    elif any(s["handle_contacts"]):
        phase = "contact"
    else:
        phase = "pregrasp"
    return dict(active="ball_tray_ball", phase=phase, touch=any(s["handle_contacts"]),
                held=bool(s["both_handles_gripped"]), ball_inside=bool(s["inside_tray"]),
                ball_dropped=bool(s["ball_dropped"]),
                ball_tray_offset_2d=(1000*_vec(s["ball_local_xyz"])[:2]).tolist(),
                tray_tilt_deg=float(s["tray_tilt_deg"]), tray_dz_mm=1000*(left-right))


def _mug(obj, meta, native, name):
    # The task accepts any peg. Associate by the nearest tip at this instant,
    # independently of the official through-aperture binary target.
    rack = meta["fixed_rack_poses"]["mug_tree"]
    tips = np.asarray(meta["peg_tips"], dtype=np.float64)
    if tips.shape != (6,3) or not np.isfinite(tips).all():
        raise ValueError("Expected six rack-local peg tips")
    tips = tips @ _rotation(rack["quat_wxyz"]).T + _vec(rack["xyz"])
    local = meta.get("handle_center")
    if isinstance(local, dict):
        local = local[name]
    center = _vec(obj["xyz"])
    if local is not None:
        center = center + _rotation(obj["quat_wxyz"]) @ _vec(local)
    dist = np.linalg.norm(center-tips, axis=1)
    i = int(np.argmin(dist))
    j = native["mug_names"].index(name)
    threaded = bool(native["mug_threaded"][j])
    if threaded != any(native["mug_threaded_pegs"][j]):
        raise ValueError("Contradictory mug threading masks")
    return dict(mug_peg_rel_3d=(1000*(center-tips[i])).tolist(),
                mug_point="handle_aperture" if local is not None else "body",
                mug_peg_index=i, mug_threaded_cls=int(threaded), near=bool(dist[i] < .04))


def labels(task, frame, meta, metrics, summary):
    """Use physics_trace's synchronized metrics, never terminal summary labels."""
    if task == "tray":
        return _tray(frame, meta)
    native = frame.get("metrics") or {}
    if task == "mug":
        names = native["mug_names"]
        if "mug_active_mask" in native:
            names = [n for n,v in zip(names,native["mug_active_mask"], strict=True) if v]
        if len(names) != native["num_active_mugs"]:
            raise ValueError("Active mug subset unavailable")
    elif task in ("cube","bar"):
        names = list(frame["objects"])
    else:
        raise ValueError(task)
    info = _active(frame,names)
    name = info["active"]
    obj = frame["objects"][name]
    if task == "bar":
        info.update(_bar(obj,meta))
    elif task == "cube":
        info.update(_cube(obj,meta,name))
    else:
        info.update(_mug(obj,meta,native,name))
        if metrics is not None and "mug_threaded" in metrics:
            info["capture_mug_threaded_matches"] = native["mug_threaded"] == metrics["mug_threaded"]
    info["phase"] = _phase(frame,info)
    return info
