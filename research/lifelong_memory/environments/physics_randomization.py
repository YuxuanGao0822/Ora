"""Targeted object interventions for ABC, MuJoCo 4.0.1."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
from abc_sim.task_eval.bottles import _resolve_bottle_qpos_addrs
from abc_sim.task_eval.contacts import gripper_geom_ids, subtree_geom_ids
from abc_sim.task_eval.dishrack import DishrackEvaluator, _plate_body_name
from abc_sim.task_eval.mugs import MugFlipUprightEvaluator

from .materials import bottle_colors, object_properties

TASK = "put_plastic_bottles_in_bin"
MUG = "turn_mug_right_side_up"
PLATES = "load_plates_into_dish_rack"
REQUEST = dict(bottle_count=4, bottle_variant="bottle_0", randomize_scales=False)
ALTERNATIVES = {
    MUG: dict(mass=.15, offset=.018, slide=.12, torsion=.006),
    PLATES: dict(mass=.225, offset=.022, slide=.12, torsion=.006),
}


def object_names(model, task):
    """Use the evaluator's ordering, including the unnumbered first plate."""
    if task == TASK:
        return _resolve_bottle_qpos_addrs(model)[0]
    if task == MUG:
        return MugFlipUprightEvaluator._resolve_mug_qpos_addrs(model)[0]
    if task == PLATES:
        return [_plate_body_name(i) for i in DishrackEvaluator._resolve_plate_indices(model)]
    raise ValueError(f"Unsupported physical intervention task: {task}")


def collision_groups(model, objects=None):
    def active(ids):
        return sorted(i for i in ids if model.geom_contype[i] or model.geom_conaffinity[i])

    fingers = active(gripper_geom_ids(model))
    if objects is None:
        objects = object_names(model, TASK)
    bottles = [active(subtree_geom_ids(model, model.body(name).id)) for name in objects]
    return fingers, bottles


def apply_profile(env, task, profile, appearance=None):
    """Install once after reset and before rendering, logging or taking a step.

    A profile specifies mass per object (kg), signed local COM shift (m),
    sliding friction and torsional friction. Omitted fields stay native.
    """
    intervention = FingerBottle(
        env, profile.get("slide"), task=task, torsion=profile.get("torsion"),
        mass=profile.get("mass"), offset=profile.get("offset", 0.),
    )
    if task == TASK:
        intervention.colors = bottle_colors(env.model, intervention.objects, appearance)
    return intervention


def geometry(model, gid):
    return dict(id=gid, name=model.geom(gid).name, body=model.body(model.geom_bodyid[gid]).name,
                priority=int(model.geom_priority[gid]), dim=int(model.geom_condim[gid]),
                friction=model.geom_friction[gid].tolist(), solref=model.geom_solref[gid].tolist(),
                solimp=model.geom_solimp[gid].tolist(), solmix=float(model.geom_solmix[gid]),
                masks=[int(model.geom_contype[gid]), int(model.geom_conaffinity[gid])])


class FingerBottle:
    """Override only the gripper–object contact rows. Preserve M1's native constructor.

    ABC owns actuator mapping and reward. This scene has one unobserved native physics
    step per env.step and no task runtime. P0 delegates that step to MuJoCo untouched.
    """
    def __init__(self, env, friction=None, *, rebuild_only=False, task=TASK,
                 torsion=None, mass=None, offset=0.):
        m = self.model = env.model
        self.data = env.data
        if (env._task_runtime or env._step_updates or env._physics_observer or env._control_decimation != 1
                or m.opt.integrator != mj.mjtIntegrator.mjINT_IMPLICITFAST or m.npair or m.opt.enableflags):
            raise ValueError("Expected the native, single-tick ABC stepping contract")
        self.task = task
        self.friction = friction
        self.torsion = torsion
        self.profile = dict(mass=mass, offset=offset, slide=friction, torsion=torsion)
        self.split = rebuild_only or friction is not None or torsion is not None
        self.objects = object_names(m, task)
        self.fingers, self.bottles = collision_groups(m, self.objects)
        if not self.fingers or not self.bottles or not all(self.bottles):
            raise ValueError("Missing finger or object collision geometry")
        # Local +Z points towards the opening. For a plate use in-plane +X.
        direction = (1., 0., 0.) if task == PLATES else (0., 0., 1.)
        self.axes = np.tile(direction, (len(self.objects), 1))
        self.centers, self.properties = object_properties(
            env, self.objects, self.bottles, self.axes, mass, offset,
        )
        self.colors = {}
        self.target = np.zeros((m.ngeom, m.ngeom), dtype=bool)
        self.target[np.ix_(self.fingers, sum(self.bottles, []))] = True
        self.target |= self.target.T.copy()
        self.pairs = {}
        self.ticks = 0
        self.changes = 0
        self.unrelated = 0
        self.matches = 0
        self.initial = dict(qpos=env.data.qpos.copy(), qvel=env.data.qvel.copy(), ctrl=env.data.ctrl.copy())
        env.advance_physics = self.advance

    def advance(self, steps=None):
        if steps not in (None, 1):
            raise ValueError("One control sample must correspond to one native tick")
        m, d = self.model, self.data
        if not self.split:
            mj.mj_step(m, d)
        else:
            mj.mj_step1(m, d)
        pairs = d.contact.geom
        mask = self.target[pairs[:, 0], pairs[:, 1]]
        if self.split and mask.any():
            self._intervene(mask)
        if self.split:
            mj.mj_step2(m, d)
        self.ticks += 1
        self.matches += int(mask.sum())
        self.unrelated += d.ncon - int(mask.sum())
        for i, (a, b) in enumerate(pairs.tolist()):
            key = (a, b)
            if key not in self.pairs:
                c = d.contact[i]
                self.pairs[key] = dict(geom=[a, b], targeted=bool(mask[i]), first_tick=self.ticks,
                                       dim=int(c.dim), effective=c.friction.tolist(), count=0)
            self.pairs[key]["count"] += 1

    def _intervene(self, mask):
        m, d = self.model, self.data
        # step1 has already formed the friction pyramid. Reconstruct it, its
        # islands and velocity references before step2 solves the new system.
        before = d.contact.friction.copy()
        expected = before.copy()
        if self.friction is not None:
            expected[mask, :2] = self.friction
            d.contact.friction[mask, :2] = self.friction
        if self.torsion is not None:
            expected[mask, 2] = self.torsion
            d.contact.friction[mask, 2] = self.torsion
        mj.mj_makeConstraint(m, d)
        mj.mj_island(m, d)
        mj.mj_projectConstraint(m, d)
        mj.mj_referenceConstraint(m, d)
        if not np.array_equal(d.contact.friction, expected):
            raise RuntimeError("Contact parameters differed outside the intended friction entries")
        self.changes += int(np.count_nonzero(np.any(before != expected, axis=1)))

    def save(self, directory: Path):
        m = self.model
        inventory = [geometry(m, i) for i in range(m.ngeom)]
        pairs = list(self.pairs.values())
        for pair in pairs:
            a, b = pair["geom"]
            pa, pb = m.geom_priority[[a, b]]
            f = (m.geom_friction[a if pa > pb else b] if pa != pb
                 else np.maximum(m.geom_friction[a], m.geom_friction[b]))
            pair["native"] = f[[0, 0, 1, 2, 2]].tolist()
        out = dict(task=self.task, profile=self.profile, objects=self.objects,
                   centers=self.centers.tolist(), axes=self.axes.tolist(),
                   properties=self.properties, colors=self.colors,
                   fingers=self.fingers, bottles=self.bottles, geoms=inventory, pairs=pairs,
                   friction=self.friction, split=self.split, ticks=self.ticks, target_contacts=self.matches,
                   changed_contacts=self.changes, non_target_contacts=self.unrelated,
                   torsion_capable_contacts=sum(p["count"] for p in pairs if p["targeted"] and p["dim"] >= 4),
                   dt=float(m.opt.timestep), cone=int(m.opt.cone), integrator=int(m.opt.integrator),
                   npair=m.npair, enableflags=int(m.opt.enableflags), body_mass=m.body_mass.tolist(),
                   body_inertia=m.body_inertia.tolist(), body_ipos=m.body_ipos.tolist())
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "contacts.json").write_text(json.dumps(out, allow_nan=False))
        np.savez(directory / "initial.npz", **self.initial)
        mj.mj_saveModel(m, str(directory / "scene.mjb"))
        return out
