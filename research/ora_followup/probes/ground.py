"""Read the live ABC station at c0 and its own scoring boundaries.

No new captures, evaluator calls, randomization of the live scene or simulation
steps. Only the initial 'prompt' field is meant for the privileged spatial arm.
"""
from __future__ import annotations

import itertools
import json
import math
import numpy as np

GRIDS = {"reasoning_pnp_a_rotate_90": "rotate", "reasoning_pnp_a_mirror_image": "mirror",
         "reasoning_pnp_a_copy_offset": "offset"}
BARS = "reasoning_pnp_c_build_target_length"
TASKS = (*GRIDS, BARS)
W, H = 600, 450


def _check(ok, detail):
    if not ok:
        raise ValueError(f"Stage 3 geometry: {detail}")


def camera(adapter):
    _check(adapter.strict and adapter.mode_name == "abc-sim" and adapter.sim_clock == "lockstep",
           "unexpected setup")
    _check((adapter.room, adapter.table) == ("studio", "white"), "unexpected background")
    _check(tuple(adapter.pipeline()[0]["render"]) == (H, W), "unexpected top camera size")
    m, d = adapter.env.model, adapter.snap.data
    _check(m is adapter.snap.model, "camera snapshot belongs to a different scene")
    i = m.cam("top").id
    return dict(name="base_0_rgb", mujoco="top", width=W, height=H, fovy=float(m.cam_fovy[i]),
                origin=d.cam_xpos[i].tolist(), rotation=d.cam_xmat[i].reshape(3, 3).tolist())


def project(cam, xyz):
    """Continuous image-edge coordinates. Pixel (i,j) has center (i+.5,j+.5)."""
    x, y, z = (np.asarray(xyz) - cam["origin"]) @ np.asarray(cam["rotation"])
    _check(z < 0 and np.isfinite([x, y, z]).all(), "non-finite point or point behind the camera")
    f = H * .5 / math.tan(math.radians(cam["fovy"]) * .5)
    return [float(.5 * W + f * x / -z), float(.5 * H - f * y / -z)]


def _norm(cam, xyz, *, required=True):
    u, v = project(cam, xyz)
    if not (0 <= u < W and 0 <= v < H):
        _check(not required, "point outside the policy image")
        return None
    return [round(1000 * u / W), round(1000 * v / H)]


def _wire(kind, coords, label):
    # Exactly the serialization in serving/sglang/serve.py:canonical_groundings.
    # The policy server independently canonicalizes the complete initial instruction.
    return "`" + json.dumps({kind: coords, "label": label, "camera": "base_0_rgb"}, ensure_ascii=False) + "`"


def _position(model, qpos, name):
    i = int(model.jnt_qposadr[model.joint(name + "_joint").id])
    return qpos[i:i+3], qpos[i+3:i+7]


def _match(observed, expected, name):
    _check(np.allclose(observed, expected, rtol=0, atol=1e-6), f"seed/layout mismatch at {name}")


def _color(model, body, rgba):
    mid = int(model.geom_matid[model.geom(body + "_vis").id])
    _check(mid >= 0, f"material missing for {body}")
    _match(model.mat_rgba[mid], rgba, body + " color")


def _grid(model, data, task, seed, attrs):
    from ora.sim.abc.tasks.reasoning_pnp.group_a import layout
    from ora.sim.abc.tasks.reasoning_pnp.group_a.common import COLORS

    half = tuple(map(float, model.geom("s30a_grid_ans0_col").size))
    # The same generator and compiled size as _GridRandomizer.make_instance.
    goal = layout.grid_instance(GRIDS[task], seed, half).goal
    if "targets" in attrs:
        _match(attrs["targets"], goal["targets"], "evaluator targets")
        _check(list(attrs["colors"]) == goal["colors"], "evaluator colors")
    targets = {}
    clues = []
    for k, (body, clue, color, target) in enumerate(zip(
            layout.GRID_ANSWER_BODIES, layout.GRID_CLUE_BODIES, goal["colors"], goal["targets"], strict=True)):
        _color(model, body, COLORS[color])
        _color(model, clue, COLORS[color])
        cxyz = data.body(clue).xpos.copy()
        _match(cxyz[:2], goal["clue_cells"][k], clue)
        clues.append(dict(body=clue, label=color + " clue", xyz=cxyz.tolist(), geom=clue + "_vis"))
        matches = [n for n, pos in goal["marker_bodies"].items()
                   if n.startswith("s30a_grid_cell") and np.allclose(pos[:2], target, rtol=0, atol=1e-7)]
        _check(len(matches) == 1, f"no unique target cell for {body}")
        marker = matches[0].removeprefix("s30a_") + "_mark"
        xyz = data.geom(marker).xpos.copy()
        _match(xyz[:2], target, marker)
        targets[body] = dict(label=color + " cube", target_xyz=xyz.tolist(), target_geom=marker, path_xyz=None)
    return targets, clues, dict(rule=goal["rule"], rotation_degrees=goal.get("rotation_degrees"))


def _bars(model, data, seed, metrics):
    from ora.sim.abc.tasks.reasoning_pnp.group_c.layouts import BarLengthLayout

    layout = BarLengthLayout().for_model(model)
    scene = layout.generate(seed)
    goal = scene.goal
    start = data.geom("lane_start").xpos.copy()
    _match(start[:2], [goal["lane_x"], goal["lane_start_y"]], "green start")
    target = goal["target_mm"]
    _check(int(metrics["target_mm"]) == target, "evaluator target length")
    lengths = sorted(layout.bar_lengths_mm)
    # Lock one legal plan a priori. Different valid subsets/orders can still solve the task.
    plans = [s for count in (2, 3) for s in itertools.combinations(lengths, count) if sum(s) == target]
    _check(bool(plans), "no legal chain")
    chosen = plans[0]
    colors = goal["sampled_attributes"]["visible_colors"]
    targets = {}
    cursor = start.copy()
    for mm in lengths:
        name = f"bar_{mm}"
        _color(model, name, scene.colors[name])
        obj = dict(label=f"{colors[name]} {mm} mm bar", target_geom=None, target_xyz=None, path_xyz=None)
        if mm in chosen:
            last = cursor + [0., mm / 1000, 0.]
            obj.update(path_xyz=[cursor.tolist(), last.tolist()], target_xyz=((cursor + last) / 2).tolist())
            cursor = last
        targets[name] = obj
    return targets, [], dict(rule="increasing_length", rotation_degrees=None,
                             chosen_mm=list(chosen), feasible_subsets_mm=[list(s) for s in plans],
                             target_mm=int(target), lane_start_xyz=start.tolist(), lane_end_xyz=cursor.tolist())


def _geometry(adapter, task, seed, qpos, metrics, initial):
    _check(adapter.task == task and adapter.seed == seed, "wrong reset")
    model, data = adapter.env.model, adapter.snap.data
    cam = camera(adapter)
    if task in GRIDS:
        attrs = metrics.get("sampled_attributes") or {}
        if isinstance(attrs, (list, tuple)):
            attrs = attrs[0]
        targets, clues, extra = _grid(model, data, task, seed, attrs)
    else:
        targets, clues, extra = _bars(model, data, seed, metrics)
    objects, snippets, distances, axes = [], [], [], []
    for name, spec in targets.items():
        xyz, quat = _position(model, qpos, name)
        point = _norm(cam, xyz, required=initial)
        target, path = spec["target_xyz"], spec["path_xyz"]
        obj = dict(**spec, body=name, geom=name + "_vis", xyz=xyz.tolist(), point_2d=point,
                   target_2d=None, path_2d=None, distance_mm=None, axis_deg=None)
        objects.append(obj)
        if target is None:
            continue
        distance = float(np.linalg.norm(xyz[:2] - target[:2])) * 1000
        distances.append(distance)
        obj.update(distance_mm=distance, target_2d=_norm(cam, target))
        label = spec["label"]
        if initial:
            snippets.append(_wire("point_2d", point, label + " now"))
        if path:
            obj["path_2d"] = [_norm(cam, p) for p in path]
            # Local +x is the bar's long axis. World +y is the lane. Ignore the axis sign.
            w, x, y, z = quat / np.linalg.norm(quat)
            obj["axis_deg"] = math.degrees(math.acos(min(1., abs(float(2 * (x * y + w * z))))))
            axes.append(obj["axis_deg"])
            if initial:
                snippets.append(_wire("path_2d", obj["path_2d"], label + " target endpoints"))
        elif initial:
            snippets.append(_wire("point_2d", obj["target_2d"], label + " target cell"))
    message = "Top-view placement guide. " + " ".join(snippets) if initial else None
    return dict(task=task, seed=seed, camera=cam, prompt=message, objects=objects, clues=clues, **extra,
                errors=dict(mean_distance_mm=sum(distances) / len(distances),
                            mean_axis_deg=sum(axes) / len(axes) if axes else None))


def geometry(adapter, task, seed):
    """Call synchronously on receipt of c0, before the first action."""
    if task not in TASKS:
        return None
    with adapter.lock:
        qpos = adapter.env.data.qpos.copy()
        _match(adapter.snap.data.qpos, qpos, "initial capture")
        return _geometry(adapter, task, seed, qpos, adapter.metrics, True)


def attach(adapter, task, seed):
    """Install before _one. Restore after disconnect, before reusing the station.

    _evaluate already runs under the adapter's non-reentrant physics lock.
    Snapshot its exact qpos, without a new evaluation or any modification of its result.
    """
    if task not in TASKS:
        return lambda: None
    evaluate = adapter._evaluate
    prior = vars(adapter).get("_evaluate")
    last = None

    def observe():
        nonlocal last
        metrics = evaluate()
        last = adapter.env.data.qpos.copy(), metrics
        return metrics

    def restore_and_get():
        with adapter.lock:
            _check(adapter._evaluate is observe, "score observer replaced")
            if prior is None:
                del adapter._evaluate
            else:
                adapter._evaluate = prior
            if last is None or adapter.task != task or adapter.seed != seed:
                return None  # no successful reset
            return _geometry(adapter, task, seed, *last, initial=False)

    with adapter.lock:
        adapter._evaluate = observe
    return restore_and_get
