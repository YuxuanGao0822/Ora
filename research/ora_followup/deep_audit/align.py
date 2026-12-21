"""ABC Crank placement probe. The station alone owns the simulator and stock IK.

The unprompted controller uses every visible grid cell, without using the
answer assignment. On rods it controls orientation only, for any held rod.
Predictions assume rigid transport until the next grasp sample. Measurements
at the end of the matching chunk are logged separately from IK and forecasts.
"""
from __future__ import annotations

import re
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from micro import Micro as _Kinematics, SIDES, _angle, _clip, _fold, _orientation


RADIUS, OFFSET = .040, .025
STEP, TURN, GRIP = .008, np.deg2rad(4.), .12
SPEED = 6.  # rad/s, per joint. Additional probe guard on the stock IK output.
ANGLE, XY = np.deg2rad(3.), .002
BAR_TASK = "reasoning_pnp_c_build_target_length"


def _yaw(r, col=0):
    return float(np.arctan2(r[1, col], r[0, col]))


def _axis(r, rod):
    # Same face convention as cube_planar_orientations.
    return r[:, int(not rod and np.argmax(np.abs(r[2])) == 0)]


def _cell_list(adapter):
    # Measure all visible decals at reset. No labels, goal cells, colour,
    # selected subset, evaluator progress or sampled answer enter the list.
    m, data = adapter.env.model, adapter.snap.data
    cells = []
    for i in range(m.ngeom):
        name = m.geom(i).name
        if re.fullmatch(r"grid_cell[0-9]+_mark", name or ""):
            cells.append(dict(name=name, xy=data.geom_xpos[i, :2].tolist(),
                              pad_xy=data.geom_xpos[i, :2].tolist(),
                              half=m.geom_size[i, :2].tolist(),
                              yaw=_yaw(data.geom_xmat[i].reshape(3, 3))))
    if not cells:
        raise ValueError("No compiled grid markers")
    return cells


def _stats(ref, xyz, r, half, rod):
    """Full projected footprint around the intervention's own reference."""
    xy = np.asarray(xyz)[:2]
    pad_yaw = 0. if rod else ref["yaw"]
    c, s = np.cos(pad_yaw), np.sin(pad_yaw)
    local = np.array([[c, s], [-s, c]])
    extent = np.abs(local @ r[:2]) @ half
    excess = np.abs(local @ (xy - ref["pad_xy"])) + extent - ref["half"]
    signed, angle = _orientation(_axis(r, rod), ref["yaw"], rod)
    distance = None if ref["xy"] is None else float(np.linalg.norm(xy - ref["xy"]))
    aligned = angle < ANGLE and (distance is None or distance < XY) and (rod or max(excess) <= 0)
    return dict(xy_mm=None if distance is None else 1000 * distance,
                overhang_mm=float(max(0., max(excess)) * 1000),
                yaw_deg=float(np.rad2deg(signed)), axis_deg=float(np.rad2deg(angle)),
                aligned=bool(aligned))


def _measure(ref, o, rod):
    return _stats(ref, np.asarray(o["xyz"]), np.asarray(o["R"]), o["half_xyz"], rod)


def _grasp_angle(tool_r, obj_r):
    return float(np.rad2deg(abs(_fold(_yaw(tool_r, 1) - _yaw(obj_r), np.pi))))


def _limit_rotation(r, ideal, q6, limits):
    # Tool +z coincides with joint 6 on YAM. Project this component to the
    # remaining travel. The coupled IK solution is validated separately.
    move = _clip(Rotation.from_matrix(ideal @ r.T).as_rotvec(), .90 * TURN)
    spin = float(move @ r[:, 2])
    allowed = np.clip(q6 + spin, *limits) - q6
    clipped = abs(allowed - spin) > 1.e-7
    if clipped:
        move = _clip(move + (allowed - spin) * r[:, 2], .90 * TURN)
    return Rotation.from_rotvec(move).as_matrix() @ r, q6 + move @ r[:, 2], bool(clipped)


def _swing(native, local_object, ref, rod):
    axis = _axis(native @ local_object, rod)
    err, angle = _orientation(axis, ref["yaw"], rod)
    if not rod:
        return Rotation.from_rotvec([0., 0., -err]).as_matrix() @ native
    # Shortest 3D rotation to either sign of the lane. No target-segment
    # information is used for this step, including for unselected rods.
    lane = np.array([0., 1., 0.])
    pole = np.cross(axis, lane if axis[1] >= 0 else -lane)
    swing = pole * (angle / max(1.e-12, np.linalg.norm(pole)))
    return Rotation.from_rotvec(swing).as_matrix() @ native


def _pregrasp_yaw(r, rod_yaw, q6, limits):
    # The YAM fingers close along tool x. Align tool y to the bar's long
    # axis. Choose its sign by predicted remaining wrist room after placement.
    gain = float(r[2, 2])
    grasp_delta = _fold(rod_yaw - _yaw(r, 1), np.pi)
    place_delta = _fold(np.pi/2 - rod_yaw, np.pi)
    lo, hi = limits
    choices = []
    for k in (0, -1, 1):
        yaw = grasp_delta + k * np.pi
        if abs(yaw) > np.pi + 1.e-8:
            continue
        grasp = q6 + yaw / gain
        place = grasp + place_delta / gain
        room = min(grasp - lo, hi - grasp, place - lo, hi - place)
        # Prefer a short feasible move. Do not spin an extra half turn to
        # gain a few degrees if the normal path already fits.
        choices.append((max(0., -room), abs(yaw), yaw, room))
    _, _, yaw, room = min(choices)
    return _yaw(r, 1) + yaw, float(np.rad2deg(room))


def _unchanged(d, why):
    """Rollback an entire arm/chunk. Candidate data never counts as sent."""
    d.update(rejection=why, candidate_rows=d["rows"], rows=[], gate_steps=0,
             joint_limit_clipped=False, changed=False, release_allowed=False)


class Micro(_Kinematics):
    def __init__(self, adapter, geo, enabled, macro=False, pregrasp=False):
        self.rod = geo["task"] == BAR_TASK
        self.macro, self.pregrasp = bool(macro), bool(pregrasp)
        if pregrasp and not (self.rod and macro):
            raise ValueError("PreGrasp-Yaw requires the designated rod plan")
        # In the Micro-only arm the inherited FK helper never receives answers.
        super().__init__(adapter, geo if macro else {"objects": []}, enabled)
        self.cells = [] if self.rod else _cell_list(adapter)
        self.pending = {}
        self.chunk = 0
        self.full_fk = None
        self.frames = {}

    def _frames(self, snap):
        """Match the live and encoder grasp sites at *identical measured joints*.

        The task and station have different site axes and mounting heights.
        Offsets live in world xyz; the site basis correction multiplies on
        the right. The last commanded knot cannot stand in for measured q.
        """
        poses = self._fk(np.asarray(snap["q14"], dtype=float))
        for side, (p, r) in zip(SIDES, poses, strict=True):
            hand = snap["arms"][side]
            dr = np.asarray(hand["R"]).T @ r
            shift = np.asarray(hand["xyz"]) - p
            if side not in self.frames:
                self.frames[side] = (shift, dr)
            delta, basis = self.frames[side]
            if (not np.isfinite([*shift, *dr.ravel()]).all() or
                    np.linalg.norm(delta-shift) > 1.e-4 or np.linalg.norm(basis-dr) > 2.e-4):
                raise ValueError("Live to encoder grasp transform is not constant")

    def _measured_axes(self, snap, side):
        return np.asarray(snap["arms"][side]["R"]) @ self.frames[side][1]

    def _fk(self, q):
        poses = super()._fk(q)
        if self.full_fk is None:
            self.full_fk = not np.any(poses[0][1])
        if not self.full_fk:
            return poses
        # Older bindings may not propagate site transforms in mj_kinematics.
        # The data here belongs to a private FK workspace, not to ABC.
        mujoco.mj_fwdPosition(self.model, self.data)
        return [(self.data.site_xpos[i].copy(), self.data.site_xmat[i].reshape(3, 3).copy())
                for i in self.sites]

    def _reference(self, body, o):
        xy = np.asarray(o["xyz"][:2])
        if self.macro and body not in self.targets:
            return None, None
        if self.rod:
            center, half = o["pad_center_xy"], o["pad_half_xy"]
            dest = self.targets[body]["target_xyz"][:2] if self.macro else None
            ref = dict(name="segment" if self.macro else "parallel_only", xy=dest,
                       pad_xy=center, half=half, yaw=np.pi/2)
            if dest is None:
                # Closest point on the entire lane axis, never an assigned
                # longitudinal coordinate and never a translational target.
                distance = np.hypot(xy[0] - center[0], max(0., abs(xy[1] - center[1]) - half[1]))
            else:
                distance = np.linalg.norm(xy - dest)
        else:
            if self.macro:
                name = self.targets[body]["target_geom"]
                ref = next(c for c in self.cells if c["name"] == name)
            else:
                ref = min(self.cells, key=lambda c: np.linalg.norm(xy - c["xy"]))
            distance = np.linalg.norm(xy - ref["xy"])
        return ref, float(distance)

    def _approach(self, side, snap, p, r, goals, seed, bounds, d):
        if not self.pregrasp or d["held"] or abs(r[2, 2]) < .75 or seed[6] > .65:
            return None
        if not d["descending"] and max(g[2] for g in goals) < seed[6] + .03:
            return None
        if any(any(o["contact"][side]) for o in snap["objects"].values()):
            return None
        candidates = []
        for name, o in snap["objects"].items():
            if name not in self.targets or any(o["grasps"].values()):
                continue
            dr = p - np.asarray(o["xyz"])
            local = np.asarray(o["R"]).T @ dr
            lateral = np.hypot(max(0., abs(local[0]) - o["half_xyz"][0]), local[1])
            if lateral < .045 and .010 < dr[2] < .120:
                candidates.append((float(lateral), name))
        if not candidates:
            return None
        _, name = min(candidates)
        o = snap["objects"][name]
        yaw, room = _pregrasp_yaw(r, _yaw(np.asarray(o["R"])), seed[5], bounds[5])
        ref, _ = self._reference(name, o)
        d.update(body=name, active=True, trigger=True, reason="pregrasp", phase="pregrasp",
                 pregrasp_yaw_deg=float(np.rad2deg(yaw)), projected_place_margin_deg=room,
                 grasp_angle_before_deg=_grasp_angle(self._measured_axes(snap, side), np.asarray(o["R"])),
                 reference=ref, measured_before=_measure(ref, o, True))
        return yaw

    def _arm(self, side, snapshot, rows, goals, base, anchor, start, seed, bounds):
        p, r = start
        grip = float(seed[6])
        z = np.array([p[2], *(g[0][2] for g in goals)])
        grips = np.array([grip, *(g[2] for g in goals)])
        descending = bool(max(np.maximum.accumulate(z) - z) >= .001)
        opening = bool(max(np.maximum.accumulate(grips) - grips) >= .01)
        objects = snapshot["objects"]
        held = [n for n, o in objects.items() if o["grasps"][side]]
        body = held[0] if len(held) == 1 else None
        d = dict(body=body, held=held, trigger=False, active=False, reason="no_unique_grasp",
                 descending=descending, opening=opening, phase="placement", rod=self.rod,
                 gate_steps=0, extra_chunks=0, joint_limit_clipped=False, release_allowed=False,
                 rows=[], ik=[])
        origin = self.frames[side][0] if self.enabled else np.zeros(3)
        approach = self._approach(side, snapshot, p + origin, r, goals, seed, bounds, d)
        if approach is not None:
            self.latched.pop(side, None)
            body = d["body"]
            ref = d["reference"]
        else:
            if body is None:
                return d
            o = objects[body]
            if sum(o["grasps"].values()) != 1:
                d["reason"] = "shared_grasp"
                return d
            ref, dist = self._reference(body, o)
            if ref is None:
                d["reason"] = "not_in_macro"
                return d
            before = _measure(ref, o, self.rod)
            d.update(reference=ref, measured_before=before, proximity_mm=1000*dist,
                     xy_mm=before["xy_mm"], yaw_deg=before["yaw_deg"])
            if dist >= RADIUS:
                d["reason"] = "outside_40mm"
                return d
            latch = (body, ref["name"])
            d["trigger"] = opening or descending
            if not d["trigger"] and self.latched.get(side) != latch:
                d["reason"] = "no_place_intent"
                return d
            d.update(active=True, reason="intent" if d["trigger"] else "latched")
            self.latched[side] = latch
        if not self.enabled:
            return d
        o = objects[body]
        hand = snapshot["arms"][side]
        # The observed tool may lag the previous chunk's last commanded
        # knot. Use measured object-in-tool geometry but rate-limit from FK
        # of that last command. The policy anchor stays fixed for all rows.
        world_to_tool = self._measured_axes(snapshot, side).T
        local_xyz = world_to_tool @ (np.asarray(o["xyz"]) - hand["xyz"])
        local_r = world_to_tool @ np.asarray(o["R"])
        translate = approach is None and ref["xy"] is not None
        candidate = rows.copy()
        q6 = seed[5]
        for k, (nom, native_r, ng) in enumerate(goals):
            if approach is None:
                ideal = _swing(native_r, local_r, ref, self.rod)
            else:
                dyaw = _fold(approach - _yaw(native_r, 1), 2*np.pi)
                ideal = Rotation.from_rotvec([0., 0., dyaw]).as_matrix() @ native_r
            rot, q6, clipped = _limit_rotation(r, ideal, q6, bounds[5])
            new = nom
            if translate:
                target = nom.copy()
                target[:2] = ref["xy"] - origin[:2] - (rot @ local_xyz)[:2]
                if ng < grip and not d["measured_before"]["aligned"]:
                    target[2] = min(nom[2], p[2])  # delay lift only, no extra descent
                bounded = nom + _clip(target - nom, OFFSET)
                new = p + _clip(bounded - p, .90 * STEP)
                if np.linalg.norm(new - nom) > OFFSET:
                    # Try the admissible point nearest the policy before
                    # declaring the two step/offset balls incompatible.
                    new = p + _clip(nom - p, STEP)
            if approach is None:
                before = _stats(ref, nom + origin + native_r @ local_xyz, native_r @ local_r, o["half_xyz"], self.rod)
                after = _stats(ref, new + origin + rot @ local_xyz, rot @ local_r, o["half_xyz"], self.rod)
                gate = bool(ng < grip and not (d["measured_before"]["aligned"] and after["aligned"]))
                g = grip if gate else float(grip + np.clip(ng - grip, -GRIP, GRIP))
            else:
                # No carry assumption before contact, no gripper/XYZ edits.
                before = after = None
                gate, g = False, float(ng)
            turn = _angle(rot @ r.T)
            shift = new - nom
            step = np.linalg.norm(new - p)
            delta_yaw = _fold(_yaw(rot) - _yaw(native_r), 2*np.pi)
            d["rows"].append(dict(
                row=k, gate=gate, policy_grip=float(ng), sent_grip=g,
                predicted_before=before, predicted_after=after, wrist_proxy_clipped=clipped,
                joint_limit_clipped=clipped, extra_chunks=0,
                applied_delta_xy_mm=(shift[:2] * 1000).tolist(),
                applied_delta_yaw_deg=float(np.rad2deg(delta_yaw)),
                applied_delta_z_mm=float(shift[2]*1000),
                offset_mm=float(np.linalg.norm(shift)*1000), step_mm=float(step*1000),
                turn_deg=float(np.rad2deg(turn)), rotation_delta_deg=float(np.rad2deg(_angle(rot @ native_r.T)))))
            if approach is not None:
                d["rows"][-1].update(policy_grasp_angle_deg=_grasp_angle(native_r, np.asarray(o["R"])),
                                     predicted_grasp_angle_deg=_grasp_angle(rot, np.asarray(o["R"])))
            if (step > STEP + 1.e-9 or np.linalg.norm(shift) > OFFSET + 1.e-9 or
                    turn > TURN + 1.e-9 or abs(g - grip) > GRIP + 1.e-9):
                _unchanged(d, "native_target_incompatible_with_rate_or_offset")
                return d
            d["release_allowed"] |= bool(approach is None and grip - g > 1.e-5)
            d["gate_steps"] += int(gate)
            if translate:
                candidate[k, :3] = new - anchor[:3]
                candidate[k, 9] = g
            elif approach is None:
                candidate[k, 9] = g
            candidate[k, 3:9] = (rot @ base.T)[:, :2].T.ravel()
            p, r, grip = new, rot, g
        rows[:] = candidate
        return d

    def plan(self, actions, anchor, seed, previous, snapshot):
        self.chunk += 1
        chunk = snapshot.get("meta", {}).get("chunk", self.chunk)
        if chunk != self.chunk:
            raise ValueError("Controller chunk and station trace differ")
        anchor = np.asarray(anchor, dtype=np.float64)
        if self.enabled:
            self._frames(snapshot)
        out, info = super().plan(actions, anchor, seed, previous, snapshot)
        if self.enabled:
            info["encoder_frames"] = {side: dict(live_minus_encoder_m=offset.tolist(),
                                                 live_to_encoder_axes=basis.tolist())
                                      for side, (offset, basis) in self.frames.items()}
        info.update(chunk=chunk, macro=self.macro, pregrasp=self.pregrasp, extra_chunks=0,
                    privileged=self.enabled or self.macro, joint_limit_clipped=False)
        self._original = {}
        for i, side in enumerate(SIDES):
            cols = slice(i * 10, i * 10 + 10)
            self._original[side] = self._goals(actions[:, cols], anchor[cols])[0]
        return out, info

    def accept(self, knots, info):
        """Reject the entire candidate before enqueueing if its IK breaks a bound.

        On False the caller must call stock IK on the untouched policy with
        the same arguments. observe() receives only the final, selected knots.
        """
        if not info["changed"]:
            return True
        prev = self._seed
        last = self._fk(prev)
        for k, knot in enumerate(knots):
            q = np.asarray(knot)
            poses = self._fk(q)
            for i, side in enumerate(SIDES):
                if side not in info["changed_arms"]:
                    continue
                j = slice(7*i, 7*i + 6)
                bounds = self.bounds[j]
                step = np.linalg.norm(poses[i][0] - last[i][0])
                turn = _angle(poses[i][1] @ last[i][1].T)
                speed = np.max(np.abs(q[j] - prev[j])) * 30.
                margin = np.min(np.minimum(q[j] - bounds[:, 0], bounds[:, 1] - q[j]))
                if (not np.isfinite(q).all() or margin < -1.e-7 or step > STEP + 1.e-8 or
                        turn > TURN + 1.e-8 or speed > SPEED + 1.e-8):
                    info["rejected_ik"] = dict(side=side, row=k, step_mm=float(1000*step),
                                               turn_deg=float(np.rad2deg(turn)), joint_speed=float(speed),
                                               margin_deg=float(np.rad2deg(margin)))
                    for arm in info["changed_arms"]:
                        _unchanged(info["arms"][arm], "candidate_ik_limit")
                    info.update(changed=False, changed_arms=[])
                    self._goals_sent = self._original
                    return False
            prev, last = q, poses
        return True

    def observe(self, knots, info):
        super().observe(knots, info)
        tracked = {}
        for side, d in info["arms"].items():
            if not d["active"]:
                continue
            if d["changed"]:
                for record, ik in zip(d["rows"], d["ik"], strict=True):
                    at_stop = ik["wrist_margin_deg"] <= .05 and ik["angle_deg"] > .1
                    record["ik_wrist_stop_with_error"] = bool(at_stop)
                    record["joint_limit_clipped"] |= bool(at_stop)
                    d["joint_limit_clipped"] |= record["joint_limit_clipped"]
                info["joint_limit_clipped"] |= d["joint_limit_clipped"]
            tracked[side] = {k: d[k] for k in ("body", "phase", "reference", "measured_before", "changed",
                                               "gate_steps", "joint_limit_clipped", "release_allowed")}
            if d["phase"] == "pregrasp":
                tracked[side]["grasp_angle_before_deg"] = d["grasp_angle_before_deg"]
        self.pending[info["chunk"]] = tracked

    def outcome(self, snapshot, chunk):
        """Chunk-boundary evidence. Use physics edges for within-chunk loss time."""
        result = dict(chunk=chunk, sim_s=snapshot["sim_s"], arms={}, extra_chunks=0)
        for side, d in self.pending.pop(chunk).items():
            o = snapshot["objects"][d["body"]]
            held = bool(o["grasps"][side])
            placing = d["phase"] == "placement" and d["changed"]
            # Observed contact loss without authorising opening is a proxy
            # for a drop. With release allowed it is not distinguishable here.
            lost = (not held) if placing and not d["release_allowed"] else None
            result["arms"][side] = dict(**d, held_after=held, dropped_during_align=lost,
                                        measured_after=_measure(d["reference"], o, self.rod))
            if d["phase"] == "pregrasp":
                tool = self._measured_axes(snapshot, side)
                result["arms"][side]["grasp_angle_after_deg"] = _grasp_angle(tool, np.asarray(o["R"]))
        return result
