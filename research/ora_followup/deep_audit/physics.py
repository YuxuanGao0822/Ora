"""Episode-local, read-only telemetry for the ABC deep audit.

Import with probes_c on sys.path. start/close take the station lock, sample
requires it. Native metrics are passed by the existing scorer at chunk_end.
No hidden evaluation calls, solver steps, renders, or writes to the live scene.

All velocities refer to body origins in world axes. Contact and scene fields
describe the logged qpos, not solved impulse/force or official success. Grasp
is the v1 antipodal friction-cone predicate, a diagnostic on Crank tasks.
For terminal attribution use the final chunk_end, not the disconnect snapshot.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from poses import SIDES, Recorder as Prior, _bar_features, _contacts, _yaw
from ora.sim.abc.tasks.reasoning_pnp._common import TABLE_TOP_Z, ObjectGraspDetector
from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations
from ora.sim.abc.tasks.reasoning_pnp.placement_reward import footprint_overhang


TRAY = "ball_tray_balancing"
DISH = "load_plates_into_dish_rack"
MUG = "hang_mug_on_mug_rack"
PACK = "reasoning_pnp_d_knapsack"
TABLE, RACK, PAN, ROBOT, HAND, PEG = 1, 2, 4, 8, 16, 32
OBJECT_BIT = 64


def _plain(x):
    """Native metrics occasionally have NaN sentinels for absent measurements."""
    if isinstance(x, (np.ndarray, np.generic)):
        return _plain(x.tolist())
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_plain(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _deg_cos(value):
    return math.degrees(math.acos(max(-1., min(1., float(value)))))


def _descendants(m, roots, default=-1):
    lookup = np.full(m.nbody, default, dtype=np.int32)
    for body in range(1, m.nbody):
        lookup[body] = roots.get(body, lookup[m.body_parentid[body]])
    return lookup


def _free_objects(rec, m):
    """Include free racks, balls and distractors, even with anonymous free joints."""
    jids = np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    rec.ids = m.jnt_bodyid[jids].tolist()
    rec.names = [m.body(b).name or f"body_{b}" for b in rec.ids]
    if not rec.ids or len(rec.names) != len(set(rec.names)):
        raise ValueError("No uniquely identifiable task bodies")
    rec.indices = m.jnt_qposadr[jids, None] + np.arange(7)
    # Same descendant mapping as ObjectGraspDetector, without relying on every
    # free joint having a name. Only this recorder's private detector is bound.
    rec.detector = ObjectGraspDetector(m, ())
    rec.detector._num_objects = len(rec.ids)
    rec.detector._geom_object = _descendants(m, {b: i for i, b in enumerate(rec.ids)})[m.geom_bodyid]
    rec.bars = False
    rec.header = dict(task=rec.task, seed=int(rec.adapter.seed), dt_s=rec.dt, tick_stride=rec.stride,
                      table_z_m=TABLE_TOP_Z, profile=str(rec.initial.get("progress_reward_version", "")),
                      q14="per arm 6 radians plus closure fraction (0 open, 1 closed)")
    if rec.task == PACK:
        from ora.sim.abc.tasks.reasoning_pnp.group_d.task_061_knapsack import CUBE_JOINTS, _MARKER_GEOM
        if tuple(m.joint(int(j)).name for j in jids) != CUBE_JOINTS:
            raise ValueError("Unexpected knapsack object order")
        marker = rec.adapter.snap.data.geom(_MARKER_GEOM)
        rec.half = np.array([m.geom(n + "_col").size for n in rec.names])
        rec.centers = np.tile(marker.xpos[:2], (len(jids), 1))
        rec.halves = np.tile(m.geom(_MARKER_GEOM).size[:2], (len(jids), 1))
        rec.angles = np.full(len(jids), _yaw(marker.xmat.reshape(3, 3)))
        rec.targets = [None] * len(jids)
        rec.header["pad"] = "knapsack area, overhang diagnostic only. Native selection uses containment_error_m"


class Recorder(Prior):
    """Recorder(adapter, geo_or_None, episode_directory). Never feeds the policy."""

    def __init__(self, adapter, geo, path):
        super().__init__(adapter, geo, path)
        self.path = Path(path) / "physics_trace.jsonl.gz"
        self.edges = 0  # salient changes for the caller's sparse image retention
        self.pending = None
        self.last_key = self.last_cmd = None

    def _bind(self):
        a = self.adapter
        self.env, self.task = a.env, a.task
        self.initial = _plain(a.metrics or {})
        m = self.env.model
        if self.geo is not None:
            super()._bind()
        else:
            if a.sim_clock != "lockstep" or self.task not in (PACK, TRAY, MUG, DISH):
                raise ValueError(f"Unexpected ungrounded scene {self.task}")
            self.dt, self.last_s = float(m.opt.timestep), float(self.env.data.time)
            self.stride = max(1, round(0.008 / self.dt))
            self.limits = np.asarray(a.bounds).reshape(14, 2).tolist()
            self.sites = [m.site(f"{s}_grasp_site").id for s in SIDES]
            jids = np.array([[m.joint(f"{s}_{f}_finger").id for f in SIDES] for s in SIDES])
            self.finger_adr = m.jnt_qposadr[jids]
            _free_objects(self, m)
            self.header["fingers_limits_m"] = m.jnt_range[jids].tolist()
        self.boxes = self.geo is not None or self.task == PACK
        self.arm_bounds = np.asarray(self.limits).reshape(2, 7, 2)[:, :6]
        jids = m.body_jntadr[self.ids]
        self.joints = [m.joint(int(j)).name for j in jids]
        self.dofs = m.jnt_dofadr[jids, None] + np.arange(6)
        self.header.update(
            bodies=dict(zip(self.names, self.joints)),
            grasp="per arm v1 antipodal pinch, diagnostic only on abc_crank. Finger order left/right",
            velocity="world m/s and rad/s at body origin",
            wrist="joint6 axial travel, signed distance to nearest bound, not world yaw reachability",
            contacts="recomputed active contacts at qpos. No solver forces inferred",
            scene="geometric diagnostics only. Chunk-end metrics are the native measurements",
            units="m, s, rad unless suffixed _deg",
        )
        self._bind_roles(m)
        if self.task == TRAY:
            self._bind_tray(m)

    def _bind_roles(self, m):
        robot, hand = {}, {}
        for s in SIDES:
            robot[int(m.jnt_bodyid[m.joint(s + "_joint1").id])] = ROBOT
            hand[int(m.jnt_bodyid[m.joint(s + "_joint6").id])] = HAND
        roles = _descendants(m, robot, 0) | _descendants(m, hand, 0)
        self.groles = roles[m.geom_bodyid].astype(np.int64)
        self.groles[self.detector._geom_finger >= 0] |= HAND | ROBOT
        self.gobj = self.detector._geom_object
        self.gnames = []
        fixtures = {}
        for gi in range(m.ngeom):
            body = int(m.geom_bodyid[gi])
            label = m.geom(gi).name or f"geom_{gi}"
            self.gnames.append(label)
            path = [label]
            while body:
                name = m.body(body).name
                path.append(name)
                if any(k in name.lower() for k in ("rack", "mug_tree", "peg")) and self.gobj[gi] < 0:
                    site = self.adapter.snap.data.body(body)
                    fixtures[name] = dict(xyz=site.xpos.tolist(), quat_wxyz=site.xquat.tolist())
                body = int(m.body_parentid[body])
            text = " ".join(path).lower()
            if "table" in text:
                self.groles[gi] |= TABLE
            if "rack" in text or "tree" in text or "peg" in text:
                self.groles[gi] |= RACK
            if "peg" in text or "hook" in text:
                self.groles[gi] |= PEG
            if self.gobj[gi] >= 0:
                self.groles[gi] |= OBJECT_BIT << int(self.gobj[gi])
        self.header["fixed_rack_poses"] = fixtures
        self.header["collision_roles"] = {
            k: [self.gnames[i] for i in np.flatnonzero(self.groles & flag)
                if m.geom_contype[i] or m.geom_conaffinity[i]]
            for k, flag in (("table", TABLE), ("rack", RACK), ("peg", PEG))
        }

    def _bind_tray(self, m):
        self.pan = self.joints.index("ball_tray_joint")
        self.ball = self.joints.index("ball_tray_ball_joint")
        self.groles[self.gobj == self.pan] |= PAN
        self.center = m.site("ball_tray_center_site").id
        self.handles = [m.geom(f"ball_tray_{s}_handle_collision").id for s in SIDES]
        # Use the scaled native threshold. A hard-coded nominal size would
        # silently mis-time exits on randomized trays.
        self.usable = np.asarray(self.env._task_evaluator._usable_half_extents, float).reshape(2).copy()
        self.header.update(usable_half_extents_m=self.usable.tolist(),
                           tray_center="ball_tray_center_site", handle_order=list(SIDES))

    def _support(self, d):
        contacts = d.contact
        pairs = contacts.geom[contacts.dist <= contacts.includemargin]
        roles = np.zeros(len(self.names) + 1, dtype=np.int64)
        # Index -1 collects contacts not involving any task object, then discard.
        for a, b in ((0, 1), (1, 0)):
            np.bitwise_or.at(roles, self.gobj[pairs[:, a]], self.groles[pairs[:, b]])
        return roles[:-1], pairs

    def _tray(self, d, roles, pairs):
        center = d.site_xpos[self.center]
        rot = d.site_xmat[self.center].reshape(3, 3)
        local = rot.T @ (d.xpos[self.ids[self.ball]] - center)
        heights = d.geom_xpos[self.handles, 2]
        grip = []
        for handle in self.handles:
            grip.append(any(np.any(self.groles[pairs[pairs[:, i] == handle, 1-i]] & HAND) for i in (0, 1)))
        return dict(inside_tray=bool(np.all(np.abs(local[:2]) <= self.usable)),
                    ball_dropped=bool(local[2] < 0.008), ball_local_xyz=local.tolist(),
                    handle_heights_m=heights.tolist(), handle_height_diff_m=float(heights[0]-heights[1]),
                    tray_tilt_deg=_deg_cos(rot[2, 2]), tray_center_xyz=center.tolist(),
                    handle_contacts=grip, both_handles_gripped=all(grip),
                    tray_table_contact=bool(roles[self.pan] & TABLE), ball_tray_contact=bool(roles[self.ball] & PAN))

    def _arms(self, d, q, cmd):
        arms = {}
        for i, side in enumerate(SIDES):
            site = self.sites[i]
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, d.site_xmat[site])
            r = d.site_xmat[site].reshape(3, 3)
            j = i*7
            values = q[j:j+6]
            lo = values - self.arm_bounds[i, :, 0]
            hi = self.arm_bounds[i, :, 1] - values
            margin = np.minimum(lo, hi)
            fingers = d.qpos[self.finger_adr[i]]
            arms[side] = dict(xyz=d.site_xpos[site].tolist(), R=r.tolist(), yaw=_yaw(r),
                              quat_wxyz=quat.tolist(), grip=q[j+6], cmd_grip=cmd[j+6],
                              open_fraction=1.-q[j+6], fingers_m=fingers.tolist(), q=values,
                              margin_rad=margin.tolist(), wrist_margin_rad=float(margin[-1]),
                              wrist_to_limits_rad=[float(lo[-1]), float(hi[-1])])
        return arms

    def _boxes(self, xyz, quat):
        over = footprint_overhang(xyz, quat, self.half, self.centers, self.halves, self.angles)
        if not self.bars:
            yaws, vertical = cube_planar_orientations(quat)
        result = []
        for i, p in enumerate(xyz):
            h, target = self.half[i], self.targets[i]
            if self.bars:
                w, x, y, z = quat[i]
                yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
                ref, period = math.pi / 2, math.pi
                details = _bar_features(p, quat[i], h, yaw, self.lane)
                details["axis_err_deg"] = _deg_cos(abs(2*(x*y+w*z)))
            else:
                yaw, ref, period = float(yaws[i]), float(self.angles[i]), math.pi / 2
                details = dict(vertical_cos=float(vertical[i]))
            result.append(dict(
                yaw=yaw, target=target, target_yaw=ref, err_xyz=None if target is None else (p-target).tolist(),
                err_yaw=(yaw-ref+period/2) % period - period/2, half_xyz=h.tolist(),
                pad_center_xy=self.centers[i].tolist(), pad_half_xy=self.halves[i].tolist(),
                pad_yaw=float(self.angles[i]), overhang_m=float(over[i]), **details))
        return result

    def _objects(self, d, qvel, contact, held, roles):
        poses = d.qpos[self.indices]
        xyz, quat = poses[:, :3], poses[:, 3:]
        details = self._boxes(xyz, quat) if self.boxes else None
        objects = {}
        for i, name in enumerate(self.names):
            r = d.xmat[self.ids[i]].reshape(3, 3)
            yaw, tag = _yaw(r), int(roles[i])
            support = dict(table=bool(tag & TABLE), rack=bool(tag & RACK), tray=bool(tag & PAN),
                           robot=bool(tag & ROBOT), gripper=bool(tag & HAND), peg=bool(tag & PEG),
                           objects=[n for k, n in enumerate(self.names) if k != i and tag & (OBJECT_BIT << k)])
            fields = dict(yaw=yaw, target=None, target_yaw=None, err_xyz=None, err_yaw=None, overhang_m=None)
            if self.boxes:
                fields.update(details[i], bottom_gap_m=float(xyz[i, 2]-abs(r[2]) @ self.half[i]-TABLE_TOP_Z))
            elif self.task == DISH and self.joints[i].startswith("plate_joint"):
                normal = abs(float(r[2, 2]))
                fields.update(normal_abs_z=normal, upright_err_deg=90.-_deg_cos(normal),
                              upright=normal <= self.initial["upright_normal_z_max"])
            elif self.task == MUG and self.joints[i].startswith("mug_"):
                fields.update(local_z_tilt_deg=_deg_cos(r[2, 2]))
            # MuJoCo free-joint rotations use local angular rates, translations
            # world rates. Do not read cvel left over from the previous step.
            objects[name] = dict(joint=self.joints[i], xyz=xyz[i].tolist(), R=r.tolist(),
                                 quat_wxyz=quat[i].tolist(), body_yaw=yaw,
                                 v_xyz=qvel[i, :3].tolist(), omega_xyz=(r @ qvel[i, 3:]).tolist(),
                                 contact={s: contact[k, :, i].tolist() for k, s in enumerate(SIDES)},
                                 grasps={s: bool(held[k, i]) for k, s in enumerate(SIDES)},
                                 support=support, **fields)
        return objects

    def _capture(self, wall, sim, measured, command, phase, meta):
        live = self.env.data
        contact, held = _contacts(self.detector, live.qpos)
        d = self.detector._data
        roles, pairs = self._support(d)
        # On some bindings mj_kinematics does not update attachments. Always
        # use a private FK solve there, including for the moving tray site.
        if self.last_key is None:
            self.full_fk = not np.any(d.site_xmat[self.sites[0]])
        if self.full_fk:
            mujoco.mj_fwdPosition(self.env.model, d)
        scene = self._tray(d, roles, pairs) if self.task == TRAY else {}
        tray_flags = tuple(scene.get(k) for k in (
            "inside_tray", "ball_dropped", "tray_table_contact", "both_handles_gripped", "ball_tray_contact"))
        salient = held.tobytes(), contact.all(axis=1).tobytes(), tray_flags
        # Detect the start of every actual command opening and retain the
        # preceding native step, even if it was between regular 125 Hz rows.
        cmd = np.asarray(command)
        moving = cmd[[6, 13]]
        if phase in ("initial", "tick"):
            self.opening = ((moving < self.last_cmd - 1e-8).tolist() if self.last_cmd is not None
                            else [False, False])
            self.last_cmd = moving
        key = (salient, contact.tobytes(), roles.tobytes(), tuple(self.opening),
               tuple(scene.get("handle_contacts", ())))
        if phase == "tick" and key != self.last_key:
            if self.last_key[0] != salient:
                self.edges += 1
            phase = "edge"
        self.last_key = key
        metrics = meta.pop("metrics", None)
        if phase == "initial":
            metrics = self.initial
        sample = dict(wall_s=float(wall), sim_s=float(sim), phase=phase, tick=self.ticks, meta=meta,
                      q14=np.asarray(measured).tolist(), cmd14=cmd.tolist(), limits14=self.limits,
                      scene=scene, metrics=_plain(metrics), opening=self.opening)
        frame = (sample, live.qvel[self.dofs], contact, held, roles)
        if phase == "tick" and self.ticks % self.stride:
            self.pending = live.qpos.copy(), frame
            return None
        if phase == "edge" and self.pending is not None:
            q, before = self.pending
            before[0]["phase"] = "pre_edge"
            fk = mujoco.mj_fwdPosition if self.full_fk else mujoco.mj_kinematics
            d.qpos[:] = q
            fk(self.env.model, d)
            self._emit(d, *before)
            d.qpos[:] = live.qpos
            fk(self.env.model, d)
        self.pending = None
        return self._emit(d, *frame)

    def _emit(self, d, row, qvel, contact, held, roles):
        row["arms"] = self._arms(d, row["q14"], row["cmd14"])
        row["objects"] = self._objects(d, qvel, contact, held, roles)
        self.file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        self.rows += 1
        if row["phase"] not in ("tick", "pre_edge", "edge"):
            self.file.flush()
        return row
