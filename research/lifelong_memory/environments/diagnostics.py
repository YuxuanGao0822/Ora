"""Offline bottle diagnostics. No event, pose or contact is a policy observation."""

import json
from math import ceil, hypot
from pathlib import Path

import mujoco as mj
import numpy as np
from abc_sim.task_eval.bottles import (
    _quat_to_rotmat_batch,
    _resolve_bottle_center_offsets,
    _resolve_bottle_qpos_addrs,
)
from abc_sim.task_eval.contacts import subtree_geom_ids


SIDES = ("left", "right")
THRESHOLDS = dict(
    finger_normal_n=0.05, bridge_s=0.010, grasp_s=0.040,
    lift_m=0.030, lift_s=0.100, slip_m=0.015, slip_deg=20.0, slip_s=0.030,
    opening_m=0.004, opening_window_s=0.060, drop_m=0.030, drop_window_s=0.250,
)


def _runs(mask):
    """Half-open intervals of consecutive true samples."""
    return np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2).tolist()


def _events(name, dt, normal, other, z, xyz, rot, aperture, thresholds=THRESHOLDS):
    """Operational proxies. Work independently per hand, resetting drift on regrasp."""
    p = thresholds

    def steps(key):
        return ceil(p[key] / dt)

    loaded = (normal >= p["finger_normal_n"]).all(axis=-1)
    held = loaded.copy()
    grasp_ticks = steps("grasp_s")
    for hand in held.T:
        for start, end in _runs(~hand):
            if start and end < len(hand) and (end - start) * dt <= p["bridge_s"]:
                hand[start:end] = True
        # Only a qualifying grasp by either arm can interrupt a fall.
        for start, end in _runs(hand):
            if end - start < grasp_ticks:
                hand[start:end] = False

    events = []
    for a, arm in enumerate(SIDES):
        for start, end in _runs(held[:, a]):
            def mark(kind, tick, **fields):
                events.append(dict(name=name, arm=arm, kind=kind, tick=tick, grasp_tick=start, **fields))

            ref = start + grasp_ticks - 1
            delta = xyz[ref:end, a] - xyz[ref, a]
            distance = np.linalg.norm(delta, axis=-1)
            trace = np.einsum("tij,ij->t", rot[ref:end, a], rot[ref, a])
            angle = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
            valid = loaded[ref:end, a]
            mark("grasp", start, last_tick=end - 1, reference_tick=ref,
                 drift_m=float(distance[valid].max(initial=0)),
                 drift_deg=float(angle[valid].max(initial=0)))

            lifted = (z[start:end] - z[0] >= p["lift_m"]) & ~other[start:end]
            for i, j in _runs(lifted):
                if j - i >= steps("lift_s"):
                    mark("stable_lift", start + i, last_tick=start + j - 1)

            drifted = (distance >= p["slip_m"]) | (angle >= p["slip_deg"])
            for i, j in _runs(valid & drifted):
                if j - i >= steps("slip_s"):
                    mark("slip", ref + i, last_tick=ref + j - 1)

            # Keep opening and falling independent, including their timing relative to loss.
            if end == len(z):
                mark("censored", end - 1, windows=["grasp_end"])
                continue
            w = steps("opening_window_s")
            before = aperture[max(start, end - w):end, a].min()
            opening = aperture[end:end + w, a] - before
            opened = np.flatnonzero(opening >= p["opening_m"])
            incomplete = []
            if opened.size:
                tick = end + int(opened[0])
                mark("release", end, opening_m=float(opening.max()), opening_tick=tick)
                mark("opening", tick, loss_tick=end)
            elif len(opening) < w:
                incomplete.append("opening")

            stop = end + steps("drop_window_s")
            falling = (z[end - 1] - z[end:stop] >= p["drop_m"])
            free = ~np.maximum.accumulate(held[end:stop].any(axis=-1))
            fall = np.flatnonzero(free & falling)
            if fall.size:
                tick = end + int(fall[0])
                if not opened.size and len(opening) == w:
                    mark("drop", end, fall_tick=tick)
                mark("fall", tick, loss_tick=end)
            elif stop > len(z) and free[-1]:
                incomplete.append("fall")
            if incomplete:
                mark("censored", end, windows=incomplete)
    return events


class Diagnostics:
    """Bind after ABC reset/reload. Sample once per solved MuJoCo timestep."""

    def __init__(self, model, data, objects=None, centers=None):
        self.model = model
        if objects is None:
            self.names, self.addrs = _resolve_bottle_qpos_addrs(model)
            self.offsets = _resolve_bottle_center_offsets(model, self.names)
        else:
            self.names = list(objects)
            joints = model.body_jntadr[[model.body(n).id for n in objects]]
            self.addrs = model.jnt_qposadr[joints]
            self.offsets = np.asarray(centers)
        self.center_kind = "COM" if objects is None else "fixed object reference"
        self.sites = [model.site(f"{arm}_grasp_site").id for arm in SIDES]
        self.jaws = np.array([
            [model.jnt_qposadr[model.joint(f"{arm}_{side}_finger").id] for side in SIDES]
            for arm in SIDES
        ])

        def geoms(name):
            return subtree_geom_ids(model, model.body(name).id)

        self.objects = {g: i for i, name in enumerate(self.names) for g in geoms(name)}
        self.fingers = {
            g: (a, f) for a, arm in enumerate(SIDES) for f, side in enumerate(SIDES)
            for g in geoms(f"{arm}_link_{side}_finger")
        }
        self.times = [data.time]
        self.qpos = [data.qpos.copy()]
        self.loads = [np.zeros((len(self.names), 2, 2, 3), np.float32)]
        self.other = [np.zeros(len(self.names), bool)]
        self.force = np.empty(6)

    def sample(self, model, data):
        self.times.append(data.time)
        self.qpos.append(data.qpos.copy())
        loads = np.zeros_like(self.loads[0])
        other = np.zeros_like(self.other[0])
        for i in range(data.ncon):
            c = data.contact[i]
            g, h = int(c.geom1), int(c.geom2)
            if g not in self.objects:
                g, h = h, g
            if g not in self.objects:
                continue
            b = self.objects[g]
            if h not in self.fingers:
                if c.dist <= 0:
                    other[b] = True
                    if h in self.objects:
                        other[self.objects[h]] = True
                continue
            mj.mj_contactForce(model, data, i, self.force)
            magnitude = hypot(*self.force[:3])
            if c.dist <= 0 or magnitude > 0:
                a, f = self.fingers[h]
                loads[b, a, f] += (1, self.force[0], magnitude)
        self.loads.append(loads)
        self.other.append(other)

    def _poses(self):
        # The live site arrays can still describe the pre-integration state.
        # Evaluate FK on a private MjData at precisely the logged qpos instead.
        model = self.model
        fk = mj.MjData(model)
        q = np.asarray(self.qpos)
        grip = np.empty((len(q), 2, 3))
        gr = np.empty((len(q), 2, 3, 3))
        for i, row in enumerate(q):
            fk.qpos[:] = row
            mj.mj_kinematics(model, fk)
            grip[i] = fk.site_xpos[self.sites]
            gr[i] = fk.site_xmat[self.sites].reshape(2, 3, 3)

        pose = q[:, self.addrs[:, None] + np.arange(7)]
        rot = _quat_to_rotmat_batch(pose[..., 3:].reshape(-1, 4)).reshape(len(q), -1, 3, 3)
        center = pose[..., :3] + np.einsum("tbij,bj->tbi", rot, self.offsets)
        inv = gr[:, None].swapaxes(-1, -2)
        delta = center[:, :, None] - grip[:, None]
        return dict(
            bottle_pose=pose, bottle_center=center,
            gripper_xyz=grip, gripper_rot=gr, aperture_m=q[:, self.jaws] @ [1., -1.],
            relative_xyz=(inv @ delta[..., None])[..., 0], relative_rot=inv @ rot[:, :, None],
        )

    def save(self, directory: Path, final_metrics: dict) -> dict:
        dt = float(self.model.opt.timestep)
        if not np.allclose(np.diff(self.times), dt, rtol=1e-7, atol=1e-12):
            raise ValueError("Bottle diagnostics require one sample per native physics step")
        placement = dict(zip(
            final_metrics.get("bottle_names", self.names),
            np.asarray(final_metrics["bottle_in_bin_mask"]).reshape(-1), strict=True,
        ))
        poses = self._poses()
        counts, normal, force = np.moveaxis(np.asarray(self.loads), -1, 0)
        contact = counts > 0
        other = np.asarray(self.other)
        bottles, events = [], []
        for b, name in enumerate(self.names):
            spans = _events(
                name, dt, normal[:, b], other[:, b], poses["bottle_center"][:, b, 2],
                poses["relative_xyz"][:, b], poses["relative_rot"][:, b], poses["aperture_m"],
            )
            events.extend(spans)
            kinds = {e["kind"] for e in spans}
            bottles.append(dict(
                name=name, initial_pose=poses["bottle_pose"][0, b].tolist(),
                final_pose=poses["bottle_pose"][-1, b].tolist(),
                contact_s=float(contact[:, b].any(axis=(1, 2)).sum() * dt),
                finger_contact_s=(contact[:, b].sum(axis=0) * dt).tolist(),
                peak_force_n=float(force[:, b].sum(axis=(1, 2)).max()),
                drift_m=max((e.get("drift_m", 0.) for e in spans), default=0.),
                drift_deg=max((e.get("drift_deg", 0.) for e in spans), default=0.),
                stable_lift="stable_lift" in kinds, slip="slip" in kinds,
                drop="drop" in kinds, release="release" in kinds,
                fall="fall" in kinds, opening="opening" in kinds, censored="censored" in kinds,
                final_placement=bool(placement[name]),
            ))

        result = dict(
            ticks=len(self.times) - 1, dt_s=dt, thresholds=THRESHOLDS,
            bottles=bottles, events=sorted(events, key=lambda e: e["tick"]),
            alignment="Row 0 reset, then post-step poses and loads over each preceding interval",
            pose=f"Root xyz + wxyz. Relative pose uses {self.center_kind} and root axes in grasp-site frame",
            load="Tick, bottle, arm, finger (left then right). Sum of force magnitudes, excluding torque",
        )
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "physical.npz", time_s=self.times, bottle_names=self.names,
            contact=contact, normal_force_n=normal, force_n=force, other_contact=other,
            **{k: v.astype(np.float32) for k, v in poses.items()},
        )
        (directory / "physical.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return result
