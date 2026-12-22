"""Reconstruct missing *history* observations from deep-audit state, not actions.

Use run_card.py 1, sim-v1/station/bin/python -IBu, this file, expected SHA.
Restore the chunk-boundary qpos to private MjData and call the original camera
pipeline. No policy, action submission or simulation rollout. Exact JPEG SHA
from captures_public is required for every camera before accepting a triplet.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P = RT / "followup-06-3d-probe"
SIM = RT / "sim-v1"
SRC = P / "src"
DEEP = RT / "followup-03-deep-audit"
TASK = "reasoning_pnp_c_build_target_length"
VIEWS = ("top", "left", "right")
SIDES = ("left", "right")
OUT = P / "render/bar"


def room():
    if shutil.disk_usage(P).free < 200 << 30:
        raise RuntimeError("Less than 200 GiB free")
    if time.time() >= float(os.environ["PROBE_DEADLINE"]):
        raise TimeoutError("Probe deadline")


def prepare(sha):
    os.umask(0o077)
    assert __debug__ and os.geteuid() and sys.flags.isolated and sys.dont_write_bytecode
    assert Path.cwd() == RT and Path(sys.prefix).resolve() == SIM/"station"
    assert Path(__file__).resolve().parents[3] == SRC and P.resolve(strict=True) == P
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"
    assert os.environ["MUJOCO_GL"] == "egl" and os.environ["HF_HUB_OFFLINE"] == "1"
    room()
    lock = RT / "followup-01/job-1.lock"
    fd, = (int(p.name) for p in Path("/proc/self/fd").iterdir() if p.is_symlink() and p.readlink() == lock)
    assert os.get_inheritable(fd)
    with lock.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError("No exclusive GPU 1 lock")
    for name in ("HOME", "XDG_CACHE_HOME", "TMPDIR", "ABC_SIM_CACHE_DIR", "YAMCTL_BUILD",
                 "HF_HOME", "CUDA_CACHE_PATH", "MPLCONFIGDIR", "MESA_SHADER_CACHE_DIR",
                 "__GL_SHADER_DISK_CACHE_PATH", "NUMBA_CACHE_DIR", "TORCH_HOME"):
        dest = P/"cache/render"/name.lower()
        dest.mkdir(exist_ok=True, parents=True)
        assert dest.resolve() == dest
        os.environ[name] = str(dest)
    os.environ.update(ORA_REPO=str(SRC), ORA_RUNTIME=str(RT), ABC_MJB_CACHE="0", ABC_PREFETCH="0",
                      PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    git = ["git", "--no-optional-locks", "-C", SRC]
    assert subprocess.check_output(git+["rev-parse","HEAD"], text=True).strip() == sha
    assert not subprocess.check_output(git+["status","--porcelain"])
    sys.path.insert(0, str(SRC/"research/ora_sim"))
    from layout import verify
    root, rev = verify()
    assert rev["ora"] == sha and root == SIM/"layout"
    sys.path.insert(0, str(root))
    bg = Path("agent_ui_backgrounds/v2")
    bg_dest = Path(os.environ["ABC_SIM_CACHE_DIR"])/bg
    if not bg_dest.exists():
        shutil.copytree(SIM/"cache"/bg, bg_dest)
    assert (bg_dest/"index.json").is_file()
    OUT.mkdir(exist_ok=True, parents=True)
    assert OUT.resolve() == OUT
    os.chdir(OUT)
    return rev


def readlines(filename):
    with filename.open("rb") as f:
        yield from map(json.loads, f)


def triplet(folder, k):
    phase = "initial" if not k else "start"
    return [folder/f"{k:04d}-{phase}-{v}.jpg" for v in VIEWS]


def hashes(images):
    return [sha256(im).hexdigest() for im in images]


def boundaries(ep):
    """start 1 = c0, start k = chunk_end k-1 before the ensuing native step."""
    with gzip.open(ep/"physics_trace.jsonl.gz", "rb") as f:
        for raw in f:
            if b'"phase":"initial"' in raw or b'"phase":"chunk_end"' in raw:
                row = json.loads(raw)
                yield (0 if row["phase"] == "initial" else row["meta"]["chunk"]), row


def restore(model, data, row):
    import numpy as np
    data.qpos[:] = np.nan
    data.time = row["sim_s"]
    for side in SIDES:
        arm = row["arms"][side]
        for j, q in enumerate(arm["q"], 1):
            data.joint(f"{side}_joint{j}").qpos[:] = q
        for finger, pos in zip(SIDES, arm["fingers_m"], strict=True):
            data.joint(f"{side}_{finger}_finger").qpos[:] = pos
    for body in row["objects"].values():
        data.joint(body["joint"]).qpos[:] = [*body["xyz"], *body["quat_wxyz"]]
    assert np.isfinite(data.qpos).all() and len(data.qpos) == model.nq
    q = np.array(row["q14"]).reshape(2,7)[:,:6]
    return np.array_equal(q.astype(np.float32), q)


def recover_roundoff(model, data, row):
    """If arm readings were rounded, recover sub-µrad precision from recorded FK.

    Joint space uses the original MJCF. No images or hashes are used in the
    solve. A nontrivial correction, singular ambiguity, or mismatched image
    never licenses substituting an approximate observation.
    """
    import mujoco as mj
    import numpy as np
    before = data.qpos.copy()
    jac = np.empty((6,model.nv))
    for side in SIDES:
        arm = row["arms"][side]
        site = model.site(side+"_grasp_site").id
        joints = [model.joint(f"{side}_joint{i}").id for i in range(1,7)]
        for _ in range(3):
            mj.mj_fwdPosition(model, data)
            R = np.asarray(arm["R"]) @ data.site_xmat[site].reshape(3,3).T
            w = (R-R.T)*.5
            err = np.r_[np.asarray(arm["xyz"])-data.site_xpos[site], w[2,1], w[0,2], w[1,0]]
            if np.max(np.abs(err)) < 1e-14:
                break
            mj.mj_jacSite(model,data,jac[:3],jac[3:],site)
            dx = np.linalg.lstsq(jac[:,model.jnt_dofadr[joints]],err,rcond=1e-9)[0]
            data.qpos[model.jnt_qposadr[joints]] += dx
    correction = float(np.max(np.abs(data.qpos-before)))
    if not correction <= 2e-6:
        raise RuntimeError(f"Excessive arm correction {correction}")
    return correction


def draw(adapter, data, row, public):
    import numpy as np
    from ora.playground.presets import JPEG_QUALITY
    from ora.robot.protocol import encode_jpeg_rgb
    assert JPEG_QUALITY == 85
    q = np.asarray(row["q14"], dtype=np.float64)
    snapshot = (data, row["tick"], q, time.monotonic(), adapter.snap.model, adapter.prompt, None)
    result = adapter.capture(snapshot, jpeg=lambda im: encode_jpeg_rgb(im,JPEG_QUALITY))
    assert np.array_equal(result["state"], np.asarray(public["state20"], dtype=np.float32))
    return result["jpegs"]


def render(adapter, seed, ep, targets, log):
    import mujoco as mj
    start = time.monotonic()
    path = OUT/str(seed)
    path.mkdir(exist_ok=True)
    assert path.resolve() == path and ep.resolve(strict=True) == ep and ep.is_relative_to(DEEP/"attempts")
    mark = json.loads((DEEP/"control"/f"base-{TASK}-{seed}.json").read_bytes())
    assert mark["job"] == ["base",TASK,seed] and mark["path"] == str(ep) and not mark["changed"]
    public = list(readlines(ep/"captures_public.jsonl"))
    plans = list(readlines(ep/"plans.jsonl"))
    assert all(p["chunk"] == k for k,p in enumerate(public))
    assert all(p["chunk"] == k+1 and not p["changed"] and p["before"] == p["sent"] for k,p in enumerate(plans))
    assert len(plans) >= max(targets) and len(public) > max(targets)
    adapter.reset(seed, TASK)
    assert not adapter.running and adapter.strict and adapter.sim_clock == "lockstep"
    assert adapter._plain() and adapter.task == TASK and not adapter.slots
    model = adapter.env.model
    data = mj.MjData(model)
    mj.mj_copyData(data, model, adapter.env.data)
    count = reused = corrected = 0
    prefix = -1
    for t, row in boundaries(ep):
        room()
        k = t+1
        assert k == prefix+1 or (t == 0 and prefix == -1)
        if t == 0:
            assert row["meta"]["seed"] == seed and row["meta"]["task"] == TASK
            raw = [p.read_bytes() for p in triplet(ep/"frames",0)]
            assert hashes(raw) == public[0]["rgb_sha256"] == public[1]["rgb_sha256"]
        wanted = public[k]["rgb_sha256"]
        old, out = triplet(ep/"frames",k), triplet(path,k)
        source = None
        correction = 0.
        rounded = None
        for folder, group in (("archive",old),("reused",out)):
            if all(p.is_file() for p in group):
                assert hashes(p.read_bytes() for p in group) == wanted
                source = folder
                if folder == "reused":
                    reused += 1
                break
        if source is None:
            rounded = restore(model,data,row)
            images = draw(adapter,data,row,public[k])
            source = "reconstructed"
            if hashes(images) != wanted:
                correction = recover_roundoff(model,data,row)
                images = draw(adapter,data,row,public[k])
                corrected += 1
            if hashes(images) != wanted:
                print(json.dumps(dict(seed=seed,chunk=k,status="mismatch",expected=wanted,actual=hashes(images),
                                       rounded=rounded,correction=correction)),file=log,flush=True)
                print("RENDER_MISMATCH",seed,k,rounded,correction,flush=True)
                break
            room()
            for p,im in zip(out,images,strict=True):
                if p.exists():
                    assert p.read_bytes() == im
                else:
                    with p.open("xb") as f:
                        f.write(im)
            count += 1
        prefix = k
        print(json.dumps(dict(seed=seed,chunk=k,status=source,rgb_sha256=wanted,physical_chunk=t,
                              tick=row["tick"],sim_s=row["sim_s"],rounded=rounded,correction=correction)),
              file=log,flush=True)
        if k % 100 == 0:
            print("RENDER_PREFIX",seed,k,count,round(time.monotonic()-start,2),flush=True)
        if k == max(targets):
            break
    summary = dict(seed=seed,targets=targets,verified_prefix=prefix,rendered=count,reused=reused,
                   reached=sum(k<=prefix for k in targets),corrected=corrected,nq=model.nq,
                   elapsed=time.monotonic()-start)
    print("RENDER_SEED",summary,flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    parser.add_argument("--count",type=int,default=20)
    parser.add_argument("--skip",type=int,default=8)
    parser.add_argument("--max-chunk",type=int,default=180)
    parser.add_argument("--seeds",type=int,nargs="+",choices=range(10),default=list(range(10)))
    args = parser.parse_args()
    rev = prepare(args.sha)
    from ora.playground import station_server
    rows = list(readlines(P/"data/bar.jsonl"))
    cfg = SimpleNamespace(task="put_plastic_bottles_in_bin", seed=0, variant="abc_crank", view=False,
                          preset="abc-sim", sim_clock="lockstep", view_port=None)
    stamp = time.time_ns()
    report = []
    adapter = station_server.load_adapter("abc_da",cfg)
    try:
        adapter.background("studio","white")
        with (OUT/f"audit-{stamp}.jsonl").open("x") as f:
            for seed in args.seeds:
                room()
                subset = [r for r in rows if r["seed"] == seed]
                ep, = {Path(r["episode"]) for r in subset}
                targets = sorted(r["chunk"] for r in subset if args.skip < r["chunk"] <= args.max_chunk)[:args.count]
                assert targets
                report.append(render(adapter,seed,ep,targets,f))
    finally:
        adapter.close()
    with (OUT/f"summary-{stamp}.json").open("x") as f:
        print(json.dumps(dict(revisions=rev,episodes=report),allow_nan=False),file=f)
    print("RENDER_DONE",sum(r["reached"] for r in report),flush=True)


if __name__ == "__main__":
    main()
