"""Read-only ABC Crank telemetry for the grid / target-length probes.

One gzip JSONL per episode. Standard rows use metres, radians and seconds.
Only rec_tap observes the native clock, once per completed physics step.
Boundary rows may share sim_s with another row. Use the last chunk_end
for the pose at scoring, not the (potentially one integration later) terminal.
Neither the live MjData nor the evaluator and its success latch are advanced.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from ora.playground.stations.abc_da import canonical
from ora.sim.abc.tasks.reasoning_pnp._common import TABLE_TOP_Z, ObjectGraspDetector, free_joint_adr
from ora.sim.abc.tasks.reasoning_pnp._predicates import cube_planar_orientations
from ora.sim.abc.tasks.reasoning_pnp.group_a.layout import GRID_ANSWER_BODIES
from ora.sim.abc.tasks.reasoning_pnp.group_c.common import (
    flat_rest, footprint_in_rect, footprint_overlaps_rect, rests_on_table,
)
from ora.sim.abc.tasks.reasoning_pnp.group_c.layouts import BarLengthLayout
from ora.sim.abc.tasks.reasoning_pnp.placement_reward import footprint_overhang


SIDES = ("left", "right")


def _contacts(detector, qpos):
    """Get per-finger contact and per-arm *official* friction-supported pinch.

    The detector reconstructs current contacts and site poses on its own MjData.
    In contrast env.data.contact may still describe the previous integrator state.
    The detector returns OR across arms. Where both arms touch with both fingers,
    repeat the exact predicate masking the other arm's labels, not its collisions.
    """
    pose = qpos[None, :]
    grasped = detector.grasped(pose)[0]
    contacts = detector._data.contact
    pairs = contacts.geom[contacts.dist <= contacts.includemargin]
    fingers = detector._geom_finger
    touched = np.zeros((4, len(grasped)), dtype=bool)
    for a, b in ((0, 1), (1, 0)):
        finger = fingers[pairs[:, a]]
        obj = detector._geom_object[pairs[:, b]]
        valid = (finger >= 0) & (obj >= 0)
        touched[finger[valid], obj[valid]] = True
    touched = touched.reshape(2, 2, -1)
    held = touched.all(axis=1) & grasped
    if np.any(held[0] & held[1]):
        try:
            for arm in (0, 1):
                detector._geom_finger = np.where(fingers // 2 == arm, fingers, -1)
                held[arm] = detector.grasped(pose)[0]
        finally:
            detector._geom_finger = fingers
    if not np.array_equal(held.any(axis=0), grasped):
        raise RuntimeError("Per-arm antipodal contacts disagree with ObjectGraspDetector")
    return touched, held


def _yaw(r):
    return math.atan2(r[1, 0], r[0, 0])


def _bar_features(p, quat, half, yaw, lane):
    """Planar terms as in BarLengthEvaluator. They do not imply success."""
    rest = flat_rest(quat, tuple(half))
    lying = rest is not None and rest.vertical_axis != 0
    half_xy = rest.half_xy if lying else tuple(half[:2])
    axis = np.array([math.cos(yaw), math.sin(yaw)]) * half[0]
    if axis[1] < 0:
        axis *= -1
    return dict(near_xy=(p[:2] - axis).tolist(), far_xy=(p[:2] + axis).tolist(),
                lying=lying, table_height_ok=bool(lying and rests_on_table(p, rest.half_z)),
                in_lane=bool(footprint_overlaps_rect(p[:2], half_xy, yaw, lane)),
                contained=bool(footprint_in_rect(p[:2], half_xy, yaw, lane, clearance_m=0.0)))


class Recorder:
    """Call start/close outside adapter.lock. Call sample with that lock held."""

    def __init__(self, adapter, geo, path):
        self.adapter, self.geo = adapter, geo
        self.path = Path(path) / "poses.jsonl.gz"
        self.ready = False
        self.error = None
        self.tap = self._tick
        self.ticks = self.rows = 0
        self.last_contact = None

    def _bind(self):
        a, g = self.adapter, self.geo
        if (a.task, a.seed) != (g["task"], g["seed"]) or a.sim_clock != "lockstep":
            raise ValueError("Pose recorder requires this episode's lockstep geometry")
        self.env = a.env
        m = self.env.model
        self.dt = float(m.opt.timestep)
        self.stride = max(1, round(0.008 / self.dt))
        self.last_s = float(self.env.data.time)
        self.limits = np.asarray(a.bounds).reshape(14, 2).tolist()
        self.sites = [m.site(f"{s}_grasp_site").id for s in SIDES]
        finger_ids = [[m.joint(f"{s}_{f}_finger").id for f in SIDES] for s in SIDES]
        self.finger_adr = m.jnt_qposadr[finger_ids]
        self.bars = g["task"] == "reasoning_pnp_c_build_target_length"
        self.names = [o["body"] for o in g["objects"]]
        expected = GRID_ANSWER_BODIES
        if self.bars:
            layout = BarLengthLayout().for_model(m)
            expected = [f"bar_{mm}" for mm in layout.bar_lengths_mm]
            goal = layout.generate(g["seed"]).goal
            self.lane = tuple(goal["lane_rect"])
            xmin, xmax, ymin, ymax = self.lane
        if sorted(self.names) != sorted(expected):
            raise ValueError("Missing or duplicate movable objects in probe geometry")
        joints = tuple(name + "_joint" for name in self.names)
        self.detector = ObjectGraspDetector(m, joints)
        self.indices = np.array([free_joint_adr(m, j) for j in joints])[:, None] + np.arange(7)
        self.ids = [m.body(n).id for n in self.names]
        self.half = np.array([m.geom(n + "_col").size for n in self.names])
        self.targets, centers, halves, angles = [], [], [], []
        for o, h in zip(g["objects"], self.half, strict=True):
            # Marker height is for rendering. The reference centre uses the
            # nominal broad-face rest. Another bar face or order can be valid.
            xy = o["target_xyz"]
            self.targets.append(None if xy is None else [*xy[:2], float(TABLE_TOP_Z + h[2])])
            if self.bars:
                centers.append([(xmin + xmax) / 2, (ymin + ymax) / 2])
                halves.append([(xmax - xmin) / 2, (ymax - ymin) / 2])
                angles.append(0.)
            else:
                name = o["target_geom"]
                centers.append(xy[:2])
                halves.append(m.geom(name).size[:2].tolist())
                angles.append(_yaw(a.snap.data.geom(name).xmat.reshape(3, 3)))
        self.centers, self.halves, self.angles = map(np.asarray, (centers, halves, angles))
        metrics = a.metrics or {}
        self.header = dict(
            task=g["task"], seed=int(g["seed"]), dt_s=self.dt, tick_stride=self.stride,
            grasp="ObjectGraspDetector antipodal, per arm. contact order left/right finger",
            q14="left then right, 6 rad and closure fraction (0 open, 1 closed) per arm",
            fingers_limits_m=m.jnt_range[finger_ids].tolist(), table_z_m=TABLE_TOP_Z,
            reference="one legal bar order, broad face" if self.bars else "assigned cube cells",
            overhang="max(0, max(abs(pad_local_xy) + abs(pad_local_R[:2]) @ half_xyz - pad_half_xy))",
            pad="lane, diagnostic only" if self.bars else "cell",
            profile=str(metrics.get("progress_reward_version", "")),
            tolerances={k: float(metrics[k]) for k in (
                "placement_coarse_tolerance_m", "placement_medium_tolerance_m", "placement_fine_tolerance_m",
                "placement_full_credit_overhang_m", "placement_zero_credit_overhang_m") if k in metrics},
        )

    def start(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.adapter.lock:
            self._bind()
            self.previous = self.adapter.rec_tap
            self.file = gzip.open(self.path, "xt", encoding="utf-8", compresslevel=1)
            self.ready = True
            try:
                self.sample("initial", **self.header)
                self.adapter.rec_tap = self.tap
            except BaseException:
                self.ready = False
                self.file.close()
                raise

    def _tick(self, wall, sim, measured, command):
        if self.previous is not None:
            self.previous(wall, sim, measured, command)
        if self.error is not None:
            return
        try:
            if abs(sim - self.last_s - self.dt) > 1e-9:
                raise RuntimeError("Gap in native pose telemetry")
            self.last_s = float(sim)
            self.ticks += 1
            self._capture(wall, sim, measured, command, "tick", {})
        except Exception as exc:
            # Never kill or strand the station thread on a recorder error.
            # Reject the episode at the next boundary or on close.
            self.error = exc

    def sample(self, phase="boundary", **meta):
        """Unthinned, synchronous sample. Caller owns the physics lock."""
        if self.error is not None:
            raise RuntimeError("Invalid pose telemetry") from self.error
        if not self.ready or self.adapter.env is not self.env:
            raise RuntimeError("Pose recorder inactive or scene replaced")
        return self._capture(time.monotonic(), self.env.data.time, canonical(self.env.get_state()),
                             self.adapter.hold, phase, meta)

    def _capture(self, wall, sim, measured, command, phase, meta):
        contact, held = _contacts(self.detector, self.env.data.qpos)
        key = (contact.tobytes(), held.tobytes())
        if phase == "tick":
            if key != self.last_contact:
                phase = "edge"
            elif self.ticks % self.stride:
                return None
        self.last_contact = key
        d = self.detector._data
        if not np.any(d.site_xmat[self.sites[0]]) or getattr(self, "full_fk", False):
            self.full_fk = True
            mujoco.mj_fwdPosition(self.env.model, d)
        q14, cmd14 = np.asarray(measured).tolist(), np.asarray(command).tolist()
        arms = {}
        for i, (side, site) in enumerate(zip(SIDES, self.sites)):
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, d.site_xmat[site])
            r = d.site_xmat[site].reshape(3, 3)
            arms[side] = dict(xyz=d.site_xpos[site].tolist(), R=r.tolist(), yaw=_yaw(r),
                              quat_wxyz=quat.tolist(), grip=q14[i*7+6], cmd_grip=cmd14[i*7+6],
                              fingers_m=d.qpos[self.finger_adr[i]].tolist())
        poses = d.qpos[self.indices]
        xyz, quats = poses[:, :3], poses[:, 3:]
        overhang = footprint_overhang(xyz, quats, self.half, self.centers, self.halves, self.angles)
        if not self.bars:
            footprint_yaws, vertical = cube_planar_orientations(quats)
        objects = {}
        for i, name in enumerate(self.names):
            r = d.xmat[self.ids[i]].reshape(3, 3)
            p, h, target = xyz[i], self.half[i], self.targets[i]
            yaw = _yaw(r) if self.bars else float(footprint_yaws[i])
            ref = math.pi / 2 if self.bars else float(self.angles[i])
            period = math.pi if self.bars else math.pi / 2
            details = (_bar_features(p, quats[i], h, yaw, self.lane) if self.bars
                       else dict(vertical_cos=float(vertical[i])))
            objects[name] = dict(
                xyz=p.tolist(), R=r.tolist(), quat_wxyz=quats[i].tolist(), yaw=yaw, body_yaw=_yaw(r),
                contact={s: contact[k, :, i].tolist() for k, s in enumerate(SIDES)},
                grasps={s: bool(held[k, i]) for k, s in enumerate(SIDES)},
                target=target, target_yaw=ref, err_xyz=None if target is None else (p - target).tolist(),
                err_yaw=(yaw - ref + period / 2) % period - period / 2, half_xyz=h.tolist(),
                pad_center_xy=self.centers[i].tolist(), pad_half_xy=self.halves[i].tolist(),
                pad_yaw=float(self.angles[i]), overhang_m=float(overhang[i]), **details)
        row = dict(sim_s=float(sim), wall_s=float(wall), phase=phase, meta=meta, tick=self.ticks,
                   q14=q14, cmd14=cmd14, limits14=self.limits, arms=arms, objects=objects)
        self.file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        self.rows += 1
        if phase not in ("tick", "edge"):
            self.file.flush()
        return row

    def close(self):
        with self.adapter.lock:
            if not self.ready:
                return
            try:
                if self.adapter.rec_tap is not self.tap:
                    raise RuntimeError("Native pose tap was replaced during recording")
                self.adapter.rec_tap = self.previous
                self.sample("terminal", native_ticks=self.ticks, total_rows=self.rows + 1)
            finally:
                self.ready = False
                self.file.close()
