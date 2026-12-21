"""Bounded ABC placement probe. One controller per episode, one stock IK per chunk.

All corrections are requests in the original anchored 20D action space. The
rigid-grasp prediction lasts only to the next contact sample. It is neither a
physics rollout nor evidence that an object remained held during playback.
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


SIDES = ("left", "right")
RADIUS, XY_TOL, ANG_TOL = .040, .002, np.deg2rad(3.)
OFFSET, RAMP, STEP = .020, .002, .008  # m per nominal target, offset slew, TCP step
TURN, GRIP = np.deg2rad(4.), .12        # per 1/30 s knot


def _clip(v, cap):
    return v * min(1., cap / max(1.e-12, np.linalg.norm(v)))


def _angle(r):
    return np.arccos(np.clip((np.trace(r) - 1.) / 2., -1., 1.))


def _fold(angle, period):
    return (angle + .5 * period) % period - .5 * period


def _orientation(axis, yaw, rod):
    projected = np.arctan2(axis[1], axis[0])
    signed = _fold(projected - yaw, np.pi if rod else np.pi / 2)
    # A rod pitched out of the plane can have perfect projected yaw and fail.
    along = axis[0] * np.cos(yaw) + axis[1] * np.sin(yaw)
    angle = np.arccos(np.clip(abs(along), 0., 1.)) if rod else abs(signed)
    return signed, angle


class Micro:
    def __init__(self, adapter, geo, enabled):
        self.enabled = bool(enabled)
        self.targets = {o["body"]: o for o in geo["objects"] if o["target_xyz"] is not None}
        self.latched = {}
        self.bounds = np.asarray(adapter.bounds, dtype=float).copy()
        self.decode = adapter.kin.controller._rot6d_to_matrix
        # Separate FK workspace on the exact encoder model, never simulator data.
        self.model = model = adapter.encoder.model
        self.data = mujoco.MjData(model)
        self.adr = [model.jnt_qposadr[model.joint(f"{side}_joint{j}").id]
                    for side in SIDES for j in range(1, 7)]
        self.sites = [model.site(f"{side}_grasp_site").id for side in SIDES]

    def _fk(self, q):
        # Grasp sites are attached to link 6, not to the sliding fingers.
        self.data.qpos[self.adr] = np.asarray(q).reshape(2, 7)[:, :6].ravel()
        mujoco.mj_kinematics(self.model, self.data)
        if not np.any(self.data.site_xmat[self.sites[0]]):
            mujoco.mj_fwdPosition(self.model, self.data)
            self.full_fk = True
        elif getattr(self, "full_fk", False):
            mujoco.mj_fwdPosition(self.model, self.data)
        return [(self.data.site_xpos[i].copy(), self.data.site_xmat[i].reshape(3, 3).copy())
                for i in self.sites]

    def _goals(self, a, anchor):
        base = self.decode(anchor[3:9], "anchor_state")
        return [(anchor[:3] + row[:3], self.decode(row[3:9], "action") @ base, row[9])
                for row in a], base

    def plan(self, actions, anchor, seed, previous, snapshot):
        out = actions.copy()
        start = self._fk(seed)
        self._seed = np.asarray(seed).copy()
        self._goals_sent = {}
        info = dict(enabled=self.enabled, arms={}, changed_arms=[],
                    previous_available=previous is not None)
        for i, side in enumerate(SIDES):
            cols = slice(i * 10, i * 10 + 10)
            rows = out[:, cols]
            goals, base = self._goals(rows, anchor[cols])
            d = self._arm(side, snapshot, rows, goals, base, anchor[cols], start[i],
                          np.asarray(seed)[7*i:7*i+7], self.bounds[7*i:7*i+7])
            if not d["active"]:
                self.latched.pop(side, None)
            d["changed"] = not np.array_equal(rows, actions[:, cols])
            if d["changed"]:
                info["changed_arms"].append(side)
            self._goals_sent[side] = self._goals(rows, anchor[cols])[0] if d["changed"] else goals
            info["arms"][side] = d
        for key in ("active", "trigger", "changed"):
            info[key] = any(d[key] for d in info["arms"].values())
        return (out if info["changed"] else actions), info

    def _arm(self, side, snapshot, rows, goals, base, anchor, start, seed, bounds):
        p, r = start
        grip = float(seed[6])
        z = np.array([p[2], *(g[0][2] for g in goals)])
        closures = np.array([grip, *(g[2] for g in goals)])
        descending = bool(np.max(np.maximum.accumulate(z) - z) >= .001)
        opening = bool(np.max(np.maximum.accumulate(closures) - closures) >= .01)
        objects = snapshot["objects"]
        held = [name for name, o in objects.items() if o["grasps"][side]]
        body = held[0] if len(held) == 1 else None
        d = dict(body=body, held=held, trigger=False, active=False, descending=descending,
                 opening=opening, reason="no_unique_grasp", gate_steps=0, rows=[],
                 xy_mm=None, yaw_deg=None, ik=[])
        if body is None:
            return d
        obj = objects[body]
        if body not in self.targets or obj["target"] is None:
            d["reason"] = "not_in_plan"
            return d
        if sum(obj["grasps"].values()) != 1:
            d["reason"] = "shared_grasp"
            return d
        rod = self.targets[body]["path_xyz"] is not None
        target = np.asarray(obj["target"], dtype=float)
        xyz = np.asarray(obj["xyz"], dtype=float)
        yaw = float(obj["target_yaw"])
        obj_r = np.asarray(obj["R"])
        # Match cube_planar_orientations exactly: use local +x unless vertical.
        use_y = not rod and np.argmax(np.abs(obj_r[2])) == 0
        axis = obj_r[:, int(use_y)]
        distance = np.linalg.norm(xyz[:2] - target[:2])
        _, angle = _orientation(axis, yaw, rod)
        # The recorder folds cube yaw for the actual face pointing up.
        if not rod:
            angle = abs(obj["err_yaw"])
        aligned = bool(distance < XY_TOL and angle < ANG_TOL)
        d.update(xy_mm=float(distance * 1000), yaw_deg=float(np.rad2deg(obj["err_yaw"])),
                 angle_deg=float(np.rad2deg(angle)), measured_aligned=aligned, rod=rod)
        if distance >= RADIUS:
            d["reason"] = "outside_40mm"
            return d
        d["trigger"] = opening or descending
        continuing = self.latched.get(side) == body
        if not d["trigger"] and not continuing:
            d["reason"] = "no_place_intent"
            return d
        self.latched[side] = body
        d.update(active=True, reason="intent" if d["trigger"] else "latched")
        if not self.enabled:
            return d

        # Snapshot at plan time, not the old action anchor. The previous chunk
        # may still have a knot outstanding. Its seed FK starts the rate limit.
        arm = snapshot["arms"][side]
        measured_r = np.asarray(arm["R"])
        offset = measured_r.T @ (xyz - np.asarray(arm["xyz"]))
        local_axis = measured_r.T @ axis
        # Preserve the previous alignment when a fresh policy chunk changes
        # its anchor. Carry over only the residual in this chunk's coordinates.
        corr = _clip(p - goals[0][0], OFFSET) if continuing else np.zeros(3)
        corr[2] = 0.
        q6 = seed[5]
        for k, (nom, native_r, native_grip) in enumerate(goals):
            predicted_axis = native_r @ local_axis
            err, mismatch = _orientation(predicted_axis, yaw, rod)
            if rod:
                # Shortest 3D swing toward the undirected lane, including pitch.
                lane = np.array([np.cos(yaw), np.sin(yaw), 0.])
                pole = np.cross(predicted_axis, lane if predicted_axis @ lane >= 0 else -lane)
                correction = pole * (mismatch / max(np.linalg.norm(pole), 1.e-12))
            else:
                correction = [0., 0., -err]
            ideal = Rotation.from_rotvec(correction).as_matrix() @ native_r
            delta = Rotation.from_matrix(ideal @ r.T).as_rotvec()
            move = _clip(delta, TURN)
            # Joint 6 is coaxial with tool z. This is only a local proxy;
            # independent FK of the actual solver output is logged below.
            q6_request = np.dot(move, r[:, 2])
            allowed = np.clip(q6 + q6_request, *bounds[5]) - q6
            wrist_clip = abs(allowed - q6_request) > 1.e-7
            if wrist_clip:
                move = _clip(move + (allowed - q6_request) * r[:, 2], TURN)
            next_r = Rotation.from_rotvec(move).as_matrix() @ r
            q6 += np.dot(move, r[:, 2])

            # Rotate about the object centre by compensating the grasp lever.
            # No new descent. Delay withdrawal only while withholding opening.
            desired = nom.copy()
            desired[:2] = (target - next_r @ offset)[:2]
            if native_grip < grip and not aligned:
                desired[2] = min(nom[2], p[2])
            request = desired - nom
            limited = _clip(request, OFFSET)
            shift = corr + _clip(limited - corr, RAMP)
            new = p + _clip(nom + shift - p, STEP)
            # At a chunk boundary the policy can rebase far from the last IK
            # seed. Prioritise continuous motion when offset slew conflicts.
            incompatible = np.linalg.norm(new - nom) > OFFSET + 1.e-9
            if incompatible:
                # If the balls overlap the point nearest nom is admissible.
                new = p + _clip(nom - p, STEP)
                incompatible = np.linalg.norm(new - nom) > OFFSET + 1.e-9
            if incompatible:
                # No point obeys both bounds. Keep the original position only,
                # flag the policy jump and never increase it or add a snap.
                new = nom
            pred = new + next_r @ offset
            residual = np.linalg.norm(pred[:2] - target[:2])
            _, angular = _orientation(next_r @ local_axis, yaw, rod)
            gate = bool(native_grip < grip and not (aligned and residual < XY_TOL and angular < ANG_TOL))
            new_grip = grip if gate else grip + np.clip(native_grip - grip, -GRIP, GRIP)
            new_grip = float(np.clip(new_grip, 0., 1.))
            d["gate_steps"] += int(gate)
            if not incompatible:
                rows[k, :3] = new - anchor[:3]
            rows[k, 3:9] = (next_r @ base.T)[:, :2].T.ravel()
            rows[k, 9] = new_grip
            d["rows"].append(dict(
                gate=gate, policy_grip=float(native_grip), sent_grip=new_grip,
                request_mm=float(np.linalg.norm(request)*1000),
                offset_mm=float(np.linalg.norm(new - nom)*1000),
                offset_slew_mm=float(np.linalg.norm(new - nom - corr)*1000),
                slew_conflict=bool(np.linalg.norm(new - nom - corr) > RAMP + 1.e-9),
                step_mm=float(np.linalg.norm(new - p)*1000),
                turn_deg=float(np.rad2deg(_angle(next_r @ r.T))),
                offset_limited=bool(np.linalg.norm(request) > OFFSET),
                native_step_incompatible=bool(incompatible), wrist_proxy_clipped=bool(wrist_clip),
                predicted_xy_mm=float(residual*1000), predicted_angle_deg=float(np.rad2deg(angular))))
            corr, p, r, grip = new - nom, new, next_r, new_grip
        return d

    def observe(self, knots, info):
        """Compare the stock solver's joint targets with sent goals, not actual playback."""
        prev = self._seed
        for k, knot in enumerate(knots):
            q = np.asarray(knot)
            fk = self._fk(q)
            for i, side in enumerate(SIDES):
                joints = slice(7*i, 7*i + 6)
                pos, rot, _ = self._goals_sent[side][k]
                p, r = fk[i]
                residual = np.linalg.norm(p - pos)
                orient = _angle(r @ rot.T)
                bounds = self.bounds[joints]
                margins = np.minimum(q[joints] - bounds[:, 0], bounds[:, 1] - q[joints])
                wrist = np.min(margins[3:])
                info["arms"][side]["ik"].append(dict(
                    position_mm=float(residual * 1000), angle_deg=float(np.rad2deg(orient)),
                    margins_deg=np.rad2deg(margins).tolist(),
                    wrist_margin_deg=float(np.rad2deg(wrist)),
                    j6_margin_deg=float(np.rad2deg(margins[5])),
                    outside_limits=bool(np.min(margins) < -1.e-6),
                    max_joint_speed_rad_s=float(30 * np.max(np.abs(q[joints] - prev[joints]))),
                    wrist_near_limit_with_error=bool(wrist < np.deg2rad(1.) and
                                                     (orient >= ANG_TOL or residual >= XY_TOL))))
            prev = q
