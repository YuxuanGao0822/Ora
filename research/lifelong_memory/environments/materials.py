"""Per-episode object properties. Bind once to a fresh ABC model after reset."""

import mujoco as mj
import numpy as np
from abc_sim.randomization.assets.xml_common import _dishrack_geom_world_bounds
from abc_sim.task_eval.bottles import _resolve_bottle_center_offsets
from abc_sim.task_eval.contacts import subtree_geom_ids


LABEL_RGBA = {"A0": (1., .18, .18, 1.), "A1": (.18, .36, 1., 1.)}
BIN_RGBA = (.10, .10, .25, 1.)  # ABC's original navy


def bottle_colors(model, objects, appearance):
    """Only edit the visual label materials. The underlying texture also maps the bottle."""
    model.mat_rgba[model.mat("water_bottle_garbage_can_mat").id] = BIN_RGBA
    labels = []
    if appearance is not None:
        rgba = LABEL_RGBA[appearance]
        for name in objects:
            materials = {
                int(model.geom_matid[g]) for g in subtree_geom_ids(model, model.body(name).id)
                if model.geom_group[g] == 2 and model.geom_matid[g] >= 0
            }
            ids = [i for i in sorted(materials) if model.mat(i).name.endswith(("_txt_label", "_txt_label_back"))]
            if not ids:
                raise ValueError(f"No visual label material for {name}")
            model.mat_texid[ids] = -1
            model.mat_rgba[ids] = rgba
            labels.extend(model.mat(i).name for i in ids)
    return dict(appearance=appearance, bin_rgba=BIN_RGBA, label_rgba=LABEL_RGBA.get(appearance), labels=labels)


def _local_frames(model, roots):
    """Place each free joint at the origin in scratch data, without solving collisions."""
    scratch = mj.MjData(model)
    for root in roots:
        adr = model.jnt_qposadr[model.body_jntadr[root]]
        scratch.qpos[adr:adr + 7] = [0, 0, 0, 1, 0, 0, 0]
    mj.mj_kinematics(model, scratch)
    return scratch


def _mesh_center(model, scratch, geoms):
    bounds = [_dishrack_geom_world_bounds(model, scratch, g) for g in geoms]
    low, high = np.asarray(bounds).transpose(1, 0, 2)
    return (low.min(axis=0) + high.max(axis=0)) / 2


def object_properties(env, objects, groups, axes, mass, offset):
    """Return fixed geometric references and a separate audit of the physical changes.

    ABC uses the bottle bounding-box centre for its native COM and caches the
    score reference on reset. Keep that evaluator and the geometry unchanged.
    """
    m = env.model
    roots = [m.body(name).id for name in objects]
    scratch = _local_frames(m, roots)
    before = _resolve_bottle_center_offsets(m, objects).astype(float)
    centers = np.array([_mesh_center(m, scratch, g) for g in groups])
    audit = []
    for name, root, axis, com in zip(objects, roots, axes, before):
        # A bottle or plate can have a massless root and an inertial child.
        ids = np.flatnonzero((m.body_rootid == root) & (m.body_mass > 0))
        original = float(m.body_mass[ids].sum())
        if not original:
            raise ValueError(f"No inertial body for {name}")
        audit.append(dict(name=name, bodies=ids.tolist(), mass_before=original,
                          com_before=com.tolist(), inertia_before=m.body_inertia[ids].tolist()))
        if mass is not None:
            ratio = mass / original
            m.body_mass[ids] *= ratio
            m.body_inertia[ids] *= ratio  # same principal radii of gyration about the new COM
        if offset:
            rotations = scratch.xmat[ids].reshape(-1, 3, 3)
            m.body_ipos[ids] += rotations.transpose(0, 2, 1) @ (offset * axis)

    if mass is not None or offset:
        # setConst evaluates several reference configurations, not the reset pose.
        mj.mj_setConst(m, scratch)
        state = mj.mjtState.mjSTATE_INTEGRATION
        initial = np.empty(mj.mj_stateSize(m, state))
        mj.mj_getState(m, env.data, initial, state)
        mj.mj_forward(m, env.data)
        mj.mj_setState(m, env.data, initial, state)

    after = _resolve_bottle_center_offsets(m, objects).astype(float)
    for row, root, com in zip(audit, roots, after):
        row.update(mass_after=float(m.body_subtreemass[root]), com_after=com.tolist())
    return centers, audit
