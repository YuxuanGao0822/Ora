"""Preflight the exact spatial prompt pipeline. Run with station Python under run_card.py.

Only reset and capture, with no actions, policy processes, or evaluation trials.
Keep the full station ID map and two replicated renders on one frozen copy.
Only the ID pass in the second replica has no multisampling. RGB is untouched.
Unmarked bar joints and the chain end use a separate render-only marker mask.
"""
from __future__ import annotations

import argparse
from copy import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ground
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def segmentation(view, model, data, geo):
    """Capture the complete resolved segmentation with no component filtering."""
    import mujoco as mj
    from OpenGL import GL

    view._gl_context.make_current()
    mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN.value, view._mjr_context)
    samples = dict(requested=int(model.vis.quality.offsamples),
                   context=int(getattr(view._mjr_context, "offSamples", -1)),
                   sample_buffers=int(GL.glGetIntegerv(GL.GL_SAMPLE_BUFFERS)),
                   framebuffer=int(GL.glGetIntegerv(GL.GL_SAMPLES)))
    view.update_scene(data, camera="top")
    view.enable_segmentation_rendering()
    try:
        # Use only visible native meshes. Never substitute an isolated object mask.
        seg = view.render().copy()
        assert seg.shape == (ground.H, ground.W, 2)
        ids = {"full": seg}
        masks = {}
        for obj in geo["objects"] + geo["clues"]:
            for attr in ("geom", "target_geom"):
                name = obj.get(attr)
                if name:
                    masks[name] = _mask(seg, model.geom(name).id, mj.mjtObj.mjOBJ_GEOM)
        if geo["task"] == ground.BARS:
            # The start dot exists in the real scene. The intermediate joints and
            # end are virtual targets with no native segment. Move only the
            # dot's *visualization copy* inside this preflight MjvScene.
            gid = model.geom("lane_start").id
            masks["lane_start"] = _mask(seg, gid, mj.mjtObj.mjOBJ_GEOM)
            dot, = [g for g in view.scene.geoms[:view.scene.ngeom]
                    if g.objtype == mj.mjtObj.mjOBJ_GEOM and g.objid == gid]
            for obj in geo["objects"]:
                if obj["path_xyz"] is not None:
                    dot.pos[:] = obj["path_xyz"][1]
                    key = obj["body"] + "_end"
                    ids[key] = view.render().copy()
                    masks[key] = _mask(ids[key], gid, mj.mjtObj.mjOBJ_GEOM)
        return masks, ids, samples
    finally:
        view.disable_segmentation_rendering()
        view.update_scene(data, camera="top")


def _mask(seg, gid, kind):
    return (seg[:, :, 0] == gid) & (seg[:, :, 1] == int(kind))


def render_controls(adapter, geo):
    """Same camera, pose, visible scene, and object IDs in all three raw passes."""
    import mujoco as mj
    from mujoco.rendering.classic.renderer import Renderer

    snap = adapter.snap
    view = adapter.renderers[ground.H, ground.W]
    native = adapter.cam.submit(segmentation, view, snap.model, snap.data, geo).result()
    adapter.cam.submit(adapter.gls.check).result()
    # On this thread create fresh renderers on a copy. Do not edit the station,
    # its framebuffer, its native RGB, camera, light, mesh or action parameters.
    model = copy(snap.model)
    data = mj.MjData(model)
    mj.mj_copyData(data, model, snap.data)
    replicas = []
    for samples in (native[2]["requested"], 0):
        model.vis.quality.offsamples = samples
        assert np.array_equal(model.cam_fovy, snap.model.cam_fovy)
        for field in ("qpos", "cam_xpos", "cam_xmat", "geom_xpos", "geom_xmat"):
            assert np.array_equal(getattr(data, field), getattr(snap.data, field))
        with Renderer(model, height=ground.H, width=ground.W) as replica:
            replicas.append(segmentation(replica, model, data, geo))
    assert int(snap.model.vis.quality.offsamples) == native[2]["requested"]
    return {"station": native, "replica": replicas[0], "single": replicas[1]}


def mask_stats(mask, uv, wire_px):
    import cv2
    yy, xx = np.nonzero(mask)
    centroid, err, wire_err = None, None, None
    if xx.size:
        centroid = [float(xx.mean() + .5), float(yy.mean() + .5)]
        err = math.dist(uv, centroid)
        wire_err = math.dist(wire_px, centroid)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    components = [dict(pixels=int(stats[i, 4]), xywh=stats[i, :4].tolist(),
                       center=(centers[i] + .5).tolist()) for i in range(1, count)]
    assert sum(c["pixels"] for c in components) == xx.size
    return dict(centroid=centroid, n_pixels=int(xx.size), error_px=err,
                normalized_roundtrip_error_px=wire_err, components=components,
                n_components=len(components), passed=err is not None and max(err, wire_err) < 5)


def inspect(out, adapter, task, seed):
    from PIL import Image, ImageDraw
    from ora.playground.station_server import _policy_image
    from ora.playground.presets import JPEG_QUALITY

    stem = f"{task}-seed-{seed}"
    restore = ground.attach(adapter, task, seed)
    try:
        adapter.reset(seed, task)
        cap = adapter.capture()
        geo = ground.geometry(adapter, task, seed)
    finally:
        end = restore()
    assert end["objects"] == geo["objects"] and end["errors"] == geo["errors"]
    assert JPEG_QUALITY == 85 and all(im.shape == (ground.H, ground.W, 3) for im in cap["images"])
    top = cap["images"][0]
    with (out / (stem + ".jpg")).open("xb") as stream:
        stream.write(_policy_image(top, JPEG_QUALITY))
    controls = render_controls(adapter, geo)
    for mode, (planes, ids, _) in controls.items():
        with (out / (stem + "-" + mode + ".npz")).open("xb") as stream:
            np.savez_compressed(stream, **planes, **{"ids_" + k:v for k,v in ids.items()})
    orig, orig_ids, orig_gl = controls["station"]
    replica, replica_ids, replica_gl = controls["replica"]
    masks, single_ids, single_gl = controls["single"]
    assert orig.keys() == replica.keys() == masks.keys() and orig_ids.keys() == replica_ids.keys() == single_ids.keys()
    repeat_diff = {k:int(np.any(orig_ids[k] != replica_ids[k], axis=-1).sum()) for k in orig_ids}
    change = {k:int(np.any(orig_ids[k] != single_ids[k], axis=-1).sum()) for k in orig_ids}
    # A tiny number of irrelevant edge pixels can change between two renderer
    # implementations. Require exact reproducibility on every measured ID.
    same_samples = orig_gl == replica_gl and orig_gl["sample_buffers"] > 0 and orig_gl["framebuffer"] > 1
    no_msaa = (single_gl["sample_buffers"] == 0 and single_gl["framebuffer"] in (0, 1)
               and single_gl["requested"] == 0)
    # Keep the exact station masks under the old filename for comparison.
    with (out / (stem + ".npz")).open("xb") as stream:
        np.savez_compressed(stream, **orig)
    rows = []
    canvas = Image.fromarray(top).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for obj in geo["objects"]:
        if obj["path_xyz"]:
            draw.line([tuple(ground.project(geo["camera"], p)) for p in obj["path_xyz"]], "#09c6ce", width=2)

    def mark(name, xyz, role, label):
        uv = ground.project(geo["camera"], xyz)
        wire = [round(uv[0] * 1000 / ground.W), round(uv[1] * 1000 / ground.H)]
        wire_px = [wire[0] * ground.W / 1000, wire[1] * ground.H / 1000]
        original = mask_stats(orig[name], uv, wire_px)
        repeated = mask_stats(replica[name], uv, wire_px)
        result = mask_stats(masks[name], uv, wire_px)
        centroid = result["centroid"]
        repeat = int(np.count_nonzero(orig[name] ^ replica[name]))
        # No pixels are discarded, merged, relabeled or selected by proximity.
        passed = same_samples and no_msaa and repeat == 0 and result["passed"]
        n = len(rows) + 1
        rows.append(dict(id=n, name=name, role=role, label=label, xyz=xyz, uv=uv, wire=wire,
                         **{k:v for k,v in result.items() if k != "passed"}, passed=passed,
                         station=original, replica=repeated, replica_xor_pixels=repeat,
                         both_pixels=int((orig[name] & masks[name]).sum()),
                         station_only_pixels=int((orig[name] & ~masks[name]).sum()),
                         single_only_pixels=int((masks[name] & ~orig[name]).sum())))
        x, y = uv
        color = "#fc5045" if not passed else "#00eaf4" if role in ("cell", "start", "virtual_end") else "#ffda24"
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=color, width=2)
        draw.text((x + 5, y - 13), str(n), fill="white", stroke_width=1, stroke_fill="black")
        if original["centroid"]:
            ox, oy = original["centroid"]
            draw.rectangle((ox-2, oy-2, ox+2, oy+2), outline="#ff7518")
        if centroid is not None:
            cx, cy = centroid
            draw.line((cx - 2, cy, cx + 2, cy), fill="#f302ae")
            draw.line((cx, cy - 2, cx, cy + 2), fill="#f302ae")

    for obj in geo["objects"] + geo["clues"]:
        mark(obj["geom"], obj["xyz"], "clue" if obj in geo["clues"] else "loose", obj["label"])
        if obj.get("target_geom"):
            mark(obj["target_geom"], obj["target_xyz"], "cell", obj["label"])
    if task == ground.BARS:
        mark("lane_start", geo["lane_start_xyz"], "start", "green origin")
        for obj in geo["objects"]:
            if obj["path_xyz"]:
                mark(obj["body"] + "_end", obj["path_xyz"][1], "virtual_end", obj["label"])
    assert len(rows) == len(masks) and {p["name"] for p in rows} == set(masks)
    draw.text((8, 6), f"{task}  s{seed}", fill="white", stroke_width=1, stroke_fill="black")
    draw.text((8, 428), "Yellow: object  Cyan: goal  Pink: single  Orange: MSAA  Red: failed",
              fill="white", stroke_width=1, stroke_fill="black")
    with (out / (stem + ".png")).open("xb") as stream:
        canvas.save(stream, format="PNG")
    result = dict(task=task, seed=seed, points=rows, geometry=geo, image=stem + ".png",
                  masks=stem + "-single.npz", initial_top=stem + ".jpg", passed=all(r["passed"] for r in rows),
                  controls={mode:dict(masks=stem+"-"+mode+".npz", sampling=entry[2])
                            for mode, entry in controls.items()}, replica_full_id_diff=repeat_diff,
                  single_full_id_diff=change)
    save(out / (stem + ".json"), result)
    print("PROJECTION", task, seed, result["passed"], orig_gl, replica_gl, single_gl,
          [(r["name"], r["station"]["error_px"], r["error_px"], r["replica_xor_pixels"]) for r in rows],
          flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out.resolve()
    root = Path.cwd()
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert __debug__ and os.getuid() != 0 and gpu in {"1", "3", "4", "5", "6"}
    assert os.environ["MUJOCO_EGL_DEVICE_ID"] == gpu and os.environ["MUJOCO_GL"] == "egl"
    assert Path(sys.prefix).resolve() == root / "sim-v1/station"
    assert root == Path("/data1/workspace/gaoyuxuan2/ora-runtime")
    assert root / "followup-02-probes" in out.parents and shutil.disk_usage(root).free >= 50 << 30
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir()), "pick a new output directory"
    os.environ.update(ABC_PREFETCH="0", ABC_MJB_CACHE="0", ABC_SIM_CACHE_DIR=str(root/"sim-v1/cache"),
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.path.insert(0, str(Path(os.environ["ORA_REPO"]) / "research/ora_sim"))
    import layout

    src, revisions = layout.verify()
    if os.getenv("PROBE_SHA"):
        assert revisions["ora"] == os.environ["PROBE_SHA"]
    sys.path.insert(0, str(src))
    import abc_sim
    from ora.playground import station_server

    assert Path(abc_sim.__file__).resolve().parents[1] == root / "sim-v1/abc-rigor"
    rng_seed = 20261220
    plan = list(zip(ground.TASKS, random.Random(rng_seed).sample(range(5), len(ground.TASKS)), strict=True))
    save(out/"plan.json", dict(tasks=plan, seed=rng_seed, threshold_px=5, gpu=gpu, revisions=revisions,
        rule="Retain all pixels. Reproduce station MSAA masks exactly in separate renderer. "
             "Require every single-sample centroid error before and after wire rounding to be < 5 px."))
    opts = SimpleNamespace(task="put_plastic_bottles_in_bin", seed=0, variant="abc_crank", view=False,
                           preset="abc-sim", sim_clock="lockstep", view_port=None)
    adapter = station_server.load_adapter("abc_da", opts)
    try:
        adapter.background("studio", "white")
        scenes = [inspect(out, adapter, task, seed) for task, seed in plan]
    finally:
        adapter.close()
        adapter.cam.shutdown(wait=True)
        adapter.post.shutdown(wait=True)
    points = [p for scene in scenes for p in scene["points"]]
    valid = len(scenes) == 4 and all(scene["passed"] for scene in scenes)
    metrics = dict(passed=valid, revisions=revisions, n_scenes=len(scenes), n_points=len(points), scenes=scenes,
                   id_reference="single", station_mask_failures=sum(not p["station"]["passed"] for p in points),
                   station_max_error_px=max((p["station"]["error_px"] for p in points
                                             if p["station"]["n_pixels"]), default=None),
                   replica_mask_xor_pixels=sum(p["replica_xor_pixels"] for p in points),
                   threshold_px=5, max_error_px=max((r["error_px"] for r in points if r["n_pixels"]), default=None),
                   max_wire_error_px=max((r["normalized_roundtrip_error_px"] for r in points if r["n_pixels"]),
                                         default=None),
                   missing=[r["name"] for r in points if not r["n_pixels"]],
                   ground_sha256=digest(HERE/"ground.py"), projcheck_sha256=digest(Path(__file__)),
                   sha256={f.name:digest(f) for f in sorted(out.iterdir())})
    save(out/("passed.json" if valid else "failed.json"), metrics)
    if not valid:
        raise RuntimeError("Projection error, visibility, or wire round trip failed. Block the spatial arm.")
    print("PROJECTION_PASS", len(scenes), len(points), metrics["max_error_px"], metrics["max_wire_error_px"])


if __name__ == "__main__":
    main()
