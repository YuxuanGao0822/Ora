"""GPU 5 only, via run_card.py. Compare one vs three cold EGL processes."""
import asyncio
import filecmp
import json
from multiprocessing.connection import Connection, Pipe
import os
from pathlib import Path
import subprocess
import sys
import time

from .test_station import SEED, TASK, V2, capture, episode, load_tape, require, sha, canon
from ..icl import lifelong_runner as native

REV = "b31c1160c992c2e33b24faa95c5a207847bd6122"
BUILD = native.R / "sim-v2-clock" / REV
MODULE = "research.lifelong_memory.clock_v2.gpu_regression"
MODEL = "cf_dpo_v1_ep1"
N = 32


def check_overlay():
    from ora.robot import yamctl
    from ora.playground.stations import abc_da
    manifest = native.read(BUILD / "manifest.json")
    require(abc_da.SIMULATOR_REVISION == REV and abc_da.CLOCK_VERSION == V2, "wrong station")
    lib = Path(yamctl._tick_api()._name).resolve()
    require(lib == BUILD / manifest["library"] and sha(lib.read_bytes()) == manifest["library_sha256"],
            "wrong playback library")
    for mod in (abc_da, yamctl):
        path = Path(mod.__file__).resolve()
        key = str(path.relative_to(BUILD / "layout"))
        require(sha(path.read_bytes()) == manifest["installed_sha256"][key], key)


async def policy(fd):
    from peft import PeftModel
    from ..icl.cot_injector import FrozenOra
    from ..wave4_mem.eval_arena_a import checkpoint_dir, ARENA_MODELS

    with Connection(fd) as wire:
        ora = FrozenOra(native.MODEL)
        folder = checkpoint_dir(ARENA_MODELS[MODEL])
        ora.backend.engine = PeftModel.from_pretrained(ora.backend.engine, str(folder), is_trainable=False).eval()
        ora.native.SIM = (0., 1, 0., 1)
        wire.send(sha((folder / "adapter_model.safetensors").read_bytes()))
        opened = await ora.start(wire.recv(), 0)
        ora.backend.adaptive_action_temperature = False
        hf = ora.stream.session
        for _ in range(N):
            i = len(hf.trace)
            answer = await ora.step(**wire.recv())
            ids = list(answer["token_ids"])
            require(len(ids) == 5, "FSQ slots")
            wire.send((ids, answer["actions"], [(t["kind"], list(t["ids"])) for t in hf.trace[i:]]))
        ended = await ora.close_episode()
        wire.send(bool(opened["fresh"] and ended["released"]))


def closed_loop(world, wire, file, adapter):
    import numpy as np
    import mujoco
    s = world.station
    info = s.reset(SEED, TASK)
    require(s.physics_tick == 0 and not s.control_events, "stale state")
    prompt = world.suite.resolve_prompt(TASK, info["prompt"], world.suite.cfg.get("prompt_overrides", {}).get(TASK))
    wire.send(prompt)
    samples = []

    def tap(wall, sim, measured, held):
        require(len(samples) == s.physics_tick, "skipped tick")
        samples.append(np.asarray([held, measured], dtype="<f8").tobytes())

    s.rec_tap = tap
    frames, chunks = [], []
    with file.open("xb") as blob:
        cap = s.capture(jpeg=world.jpeg)
        live = cap.get("prompt") or info["prompt"]
        for index in range(1, N + 1):
            require((cap.get("prompt") or live) == live, "unexpected instruction change")
            frames.append(capture(cap, cap["capture_tick"], blob))
            wire.send(native.policy_input(cap))
            tokens, actions, turns = wire.recv()
            act = np.asarray(actions, dtype="<f8")
            require(act.shape == (5, 20) and np.isfinite(act).all(), "bad action")
            blob.write(act.tobytes())
            chunks.append(dict(chunk=index, fsq=tokens, actions=sha(act.tobytes()), turns=sha(canon(turns))))
            if index == 1 or not index % 8:
                native.log(os.getpid(), MODEL, index, cap["capture_tick"], tokens)
            job = s.submit(actions, speed=1., lookahead=index < N)
            if index < N:
                cap = s.capture_started(job, world.jpeg).result(timeout=120)
        require(wire.recv() is True, "unclean policy session")
        metrics = job.done.result(timeout=120)
        final = s.capture(jpeg=world.jpeg)
        frames.append(capture(final, final["capture_tick"], blob))
        s.rec_tap = None
        meta = s.clock_metadata()
        require(meta["start_tick"] == 0 and meta["end_tick"] == final["capture_tick"] == len(samples)
                and len(s.control_events) == 6*N and s.underflows == 1 and meta["simulator_revision"] == REV
                and meta["clock_version"] == V2, "incomplete run")
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        terminal = np.empty(mujoco.mj_stateSize(s.env.model, spec), dtype="<f8")
        mujoco.mj_getState(s.env.model, s.env.data, terminal, spec)
        blob.write(b"".join(samples))
        blob.write(terminal.tobytes())
    return dict(**meta, model=MODEL, adapter_sha256=adapter, chunks=chunks, frames=frames,
                control_events=s.control_events, control_boundaries_thirds=s.control_boundaries_thirds,
                command_and_measured_sha256=sha(b"".join(samples)), terminal_integration_sha256=sha(terminal.tobytes()),
                terminal_success=bool(metrics["success"]), trace_sha256=sha(file.read_bytes()))


def worker(folder, kind):
    check_overlay()
    from OpenGL import GL
    world = native.Station()
    station = world.station
    proc = None
    try:
        renderer = station.cam.submit(lambda: GL.glGetString(GL.GL_RENDERER).decode()).result(timeout=60)
        require("A100" in renderer and station.simulator_revision == REV, renderer)
        if kind == "policy":
            wire, child = Pipe()
            proc = subprocess.Popen([str(native.NATIVE), "-Bu", "-m", MODULE, "decoder", str(child.fileno())],
                                    pass_fds=(child.fileno(),))
            child.close()
            adapter = wire.recv()
        else:
            tape, history = load_tape()
        (folder / "ready").touch(exist_ok=False)
        while not (folder.parent / "go").exists():
            time.sleep(.02)
        start = time.monotonic_ns()
        file = folder / "trace.bin"
        if kind == "policy":
            data = closed_loop(world, wire, file, adapter)
        else:
            data = episode(station, V2, 0, tape, history, file)
        stop = time.monotonic_ns()
        require(not getattr(station, "gl_resets", 0), "GL reset")
        native.write(folder / "run.json", dict(renderer=renderer, data=data, start=start, stop=stop))
    finally:
        station.close()
        if proc is not None:
            wire.close()
            require(proc.wait(timeout=100) == 0, "decoder exit")


def group(out, kind, lanes):
    d = out / f"{kind}-{lanes}"
    d.mkdir()
    procs = []
    try:
        for i in range(lanes):
            lane = d / str(i)
            lane.mkdir()
            env = dict(os.environ, ABC_SIM_CACHE_DIR=str(lane / "cache"), ABC_PREFETCH="0", ABC_MJB_CACHE="0")
            (lane / "cache").mkdir()
            procs.append(subprocess.Popen([sys.executable, "-Bu", "-m", MODULE, "lane", str(lane), kind], env=env))
        timeout = time.monotonic() + 600
        while not all((d / str(i) / "ready").exists() for i in range(lanes)):
            require(time.monotonic() < timeout and all(p.poll() is None for p in procs), "lane readiness")
            time.sleep(.2)
        native.log(kind, "running", [p.pid for p in procs])
        (d / "go").touch()
        for p in procs:
            require(p.wait(timeout=1200) == 0, "lane failure")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
    return [d / str(i) for i in range(lanes)]


def run(out):
    require(os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "5"
            and os.environ["MUJOCO_GL"] == "egl", "GPU 5 run_card required")
    out.mkdir(exist_ok=False)
    report = dict(seed=SEED, task=TASK, gpu=5, simulator_revision=REV, clock_version=V2,
                  code=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=native.REPO, text=True).strip())
    for kind in ("fixed", "policy"):
        dirs = group(out, kind, 1) + group(out, kind, 3)
        runs = [native.read(d / "run.json") for d in dirs]
        overlap = min(r["stop"] for r in runs[1:]) - max(r["start"] for r in runs[1:])
        first = runs[0]["data"]
        same = [filecmp.cmp(dirs[0] / "trace.bin", d / "trace.bin", shallow=False)
                and r["data"] == first and r["renderer"] == runs[0]["renderer"] for d, r in zip(dirs, runs)]
        report[kind] = dict(reference=first, renderer=runs[0]["renderer"], concurrent_overlap_s=overlap/1e9,
                            order=["single", "three:0", "three:1", "three:2"], exact=same,
                            trace_sha256=[r["data"]["trace_sha256"] for r in runs],
                            schedules=[r["data"]["control_schedule_hash"] for r in runs])
        native.log(kind, same, overlap/1e9, first["control_schedule_hash"])
        native.write(out / (kind + ".json"), report[kind])
    report["passed"] = all(all(report[k]["exact"]) and report[k]["concurrent_overlap_s"] > 0
                           for k in ("fixed", "policy")) and report["fixed"]["renderer"] == report["policy"]["renderer"]
    native.write(out / "clock-v2-gpu-regression3.json", report)
    require(report["passed"], "GPU regression failed")


if __name__ == "__main__":
    if sys.argv[1] == "decoder":
        asyncio.run(policy(int(sys.argv[2])))
    elif sys.argv[1] == "lane":
        worker(Path(sys.argv[2]), sys.argv[3])
    else:
        run(Path(sys.argv[1]))
