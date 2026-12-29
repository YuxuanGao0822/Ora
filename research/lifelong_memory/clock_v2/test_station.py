"""CPU, policy-free regression for the isolated station overlay.

Run with the simulator's station Python, the new layout first on PYTHONPATH
and YAMCTL_BUILD inside the isolated build. --out must be a new JSON file.
Each subprocess loads its own station and owns a software-only GL context.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time


SEED = 2201
TASK = "sweep_away_paper_scraps_from_table"
TRACE_SHA = "94490cece7f20c647a9bf1e6a01bbfd75f8e6d0ba0fa7b88db1b9f3bf8306d4c"
FIXED_SHA = "8ddda219101af3cd60f92628d69a0cec705671967e332e7cdabdd75fff11b611"
MESA = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
LEGACY, HIGH, V2 = "clock_v1_legacy", "clock_v1_high_epoch", "clock_v2"
OFFSETS = (0, 2_000_000, 2_200_000, 10_000_000)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canon(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


class StationTime:
    """Vary the station's view of host uptime, leaving process timers intact."""
    def __init__(self, origin):
        self.origin = origin
        self.start = time.monotonic()
        self.calls = 0

    def monotonic(self):
        self.calls += 1
        return self.origin + (time.monotonic() - self.start)

    def __getattr__(self, name):
        return getattr(time, name)


def load_tape():
    import numpy as np

    root = Path(os.environ["ORA_RUNTIME"]) / "lifelong-wave4-mem/scratch/drift_audit_2201"
    trace = (root / "B/trace.jsonl").read_bytes()
    history = (root / "M/fixed.json").read_bytes()
    require(sha(trace) == TRACE_SHA and sha(history) == FIXED_SHA, "Dev 2201 replay inputs changed")
    records = [json.loads(x) for x in trace.splitlines()[:8]]
    require([r["chunk"] for r in records] == list(range(1, 9)), "Wrong Dev tape order")
    actions = np.asarray([r["actions"] for r in records], dtype="<f8")
    require(actions.shape == (8, 5, 20) and np.isfinite(actions).all(), "Invalid fixed tape")
    return actions, json.loads(history)


def capture(frame, tick, blob):
    """Keep exact RGB, wire JPEG and F32 state bytes for cross-process comparison."""
    import numpy as np

    state = np.asarray(frame["state"])
    require(state.shape == (20,) and state.dtype == np.float32, "Incomplete proprioception")
    require(np.isfinite(state).all(), "Nonfinite proprioception")
    require(len(frame["images"]) == len(frame["jpegs"]) == 3, "Wrong camera count")
    raw = []
    for image, jpeg in zip(frame["images"], frame["jpegs"], strict=True):
        require(image.shape == (450, 600, 3) and image.dtype == np.uint8 and jpeg, "Bad image")
        raw.append(image.tobytes())
        blob.write(raw[-1])
        blob.write(struct.pack("<I", len(jpeg)))
        blob.write(jpeg)
    blob.write(state.tobytes())
    return dict(capture_tick=tick, rgb_sha256=list(map(sha, raw)),
                jpeg_sha256=list(map(sha, frame["jpegs"])), state20_f32_hex=state.tobytes().hex())


def episode(station, version, offset, tape, history, file):
    import mujoco
    import numpy as np
    from ora.playground.presets import JPEG_QUALITY
    from ora.robot.protocol import encode_jpeg_rgb

    v2 = version == V2
    if not v2:
        # Native V1 intentionally retains its floating-point clock across reset.
        with station.lock:
            station.running = False
            station.clock = float(offset)
    station.reset(SEED, TASK)
    require(not station.rt and station.env.model.opt.timestep == .002, "Wrong physics configuration")
    if v2:
        require(station.physics_tick == 0 and not station.control_events, "Stale reset state")
    else:
        require(station.clock == offset, "Wrong V1 baseline origin")

    samples, commands = [], []

    def tap(wall_time, sim_time, measured, held):
        # Called after each integration and before the next tick.
        samples.append(station.physics_tick if v2 else station.env.cur_step - 1)
        commands.append(np.asarray(held, dtype="<f8").tobytes() + np.asarray(measured, dtype="<f8").tobytes())

    def jpeg(image):
        return encode_jpeg_rgb(image, JPEG_QUALITY)

    station.rec_tap = tap
    with file.open("xb") as blob:
        initial = station.capture(jpeg=jpeg)
        frames = [capture(initial, initial["capture_tick"] if v2 else 0, blob)]
        require(frames[0]["capture_tick"] == 0, "Wrong initial capture tick")
        for index, actions in enumerate(tape):
            job = station.submit(actions, speed=1., lookahead=index < 7)
            frame = station.capture_started(job, jpeg).result(timeout=60)
            snapshot = job.started.result()
            tick = snapshot[1]
            if v2:
                require(type(frame["capture_tick"]) is int and frame["capture_tick"] == snapshot[7] == tick,
                        "Capture tick differs from snapshot or native step")
            frames.append(capture(frame, tick, blob))
        final_metric = job.done.result(timeout=60)
        last = station.capture(jpeg=jpeg)  # acquire the physics lock after the terminal integration
        with station.lock:
            station.rec_tap = None
            end = station.env.cur_step
            model, data = station.env.model, station.env.data
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            terminal = np.empty(mujoco.mj_stateSize(model, spec), dtype="<f8")
            mujoco.mj_getState(model, data, terminal, spec)
        require(last.get("capture_tick", end) == end, "Wrong terminal capture tick")
        frames.append(capture(last, end, blob))
        require(samples == list(range(end)), "Skipped or extra physics ticks")
        require(station.fault is None and station.underflows == 1, "Expected only the final drain")
        blob.write(b"".join(commands))
        blob.write(terminal.tobytes())

    ticks = [f["capture_tick"] for f in frames[1:-1]]
    require(len(set(tuple(f["rgb_sha256"]) for f in frames)) > 2, "No visual motion")
    require(len(set(commands)) > 2, "Empty command tape")
    result = dict(clock_version=version, start_tick=0, end_tick=end, capture_ticks=ticks,
                  terminal_success=bool(final_metric["success"]), underflows=station.underflows,
                  frames=frames, terminal_integration_sha256=sha(terminal.tobytes()),
                  command_and_measured_sha256=sha(b"".join(commands)), tape_sha256=sha(tape.tobytes()))
    if v2:
        meta = station.clock_metadata()
        require(meta["clock_version"] == version and meta["start_tick"] == 0
                and meta["end_tick"] == end == station.physics_tick, "Clock metadata mismatch")
        require(re.fullmatch("[0-9a-f]{64}", meta["control_schedule_hash"]), "Bad schedule hash")
        require(meta["simulator_revision"], "No simulator revision")
        # Independent oracle for this frozen tape. Bootstrap completes on physics tick 47.
        boundaries = [3 * 47 + 50 * (5*i + j) for i in range(8) for j in range(6)]
        events = [((t + 2)//3, k//6 + 1, k % 6, 5) for k, t in enumerate(boundaries)]
        require(list(station.control_boundaries_thirds) == boundaries, "Rational boundaries drifted")
        require(list(map(tuple, station.control_events)) == events, "Control events drifted")
        require(ticks == [0] + [events[i * 6][0] for i in range(1, 8)], "Wrong chunk-start capture")
        require(events[-1][0] + 1 == end, "Terminal sample was not integrated exactly once")
        result.update(control_events=events, control_boundaries_thirds=boundaries,
                      simulator_revision=meta["simulator_revision"], control_schedule_hash=meta["control_schedule_hash"])
    else:
        archived = [r for r in history if r["origin"] == (2_000_000 if version == LEGACY else 2_100_000)]
        require(archived and all(ticks == [e["cur_step"] for e in r["ticks"]] for r in archived),
                "V1 positive control failed to reproduce historical ticks")
    result["trace_sha256"] = sha(file.read_bytes())
    return result


def worker(directory, version, offset, repeat):
    require(version in (V2, LEGACY, HIGH), "Unknown clock")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and os.environ.get("MUJOCO_GL") == "egl"
            and os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES") == MESA
            and os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1"
            and os.environ.get("GALLIUM_DRIVER") == "llvmpipe"
            and os.environ.get("EGL_PLATFORM") == "surfaceless", "CPU-only Mesa context required")
    import mujoco
    from mujoco import egl
    from OpenGL import GL, EGL

    # MuJoCo's default EGL device enumeration explicitly asks for hardware.
    # Use the Mesa surfaceless display exclusively in this worker.
    display = EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
    require(EGL.eglInitialize(display, None, None), "Cannot initialize software EGL")
    egl.EGL_DISPLAY = display
    from ora.playground.stations import abc_da

    isolated = (Path(os.environ["ORA_RUNTIME"]) / "sim-v2-clock").resolve()
    require(Path(abc_da.__file__).resolve().is_relative_to(isolated), "Isolated station required")

    def renderer():
        return GL.glGetString(GL.GL_RENDERER).decode()

    tape, history = load_tape()
    clock = StationTime(offset)
    abc_da.time = abc_da.native.time = clock
    cls = abc_da.DaAbcStation if version == V2 else abc_da.native.DaAbcStation
    station = cls("put_plastic_bottles_in_bin", 0, "abc_crank", view=False,
                  preset="abc-sim", sim_clock="lockstep")
    try:
        device = station.cam.submit(renderer).result(timeout=60)
        require("llvmpipe" in device.lower(), f"Expected a CPU renderer, got {device}")
        station.background("studio", "white")
        results = [episode(station, version, offset, tape, history, directory / f"{i}.bin")
                   for i in range(1 + repeat)]
        require(clock.calls > 0, "Uptime override was not exercised")
        require(not getattr(station, "gl_resets", 0), "Unexpected context rebuild")
    finally:
        station.close()
        EGL.eglTerminate(display)
    with (directory / "result.json").open("xb") as output:
        output.write(canon(dict(renderer=device, mujoco=mujoco.__version__, runs=results)))


def run(out):
    require(__debug__, "Tests require Python without -O")
    require(not out.exists(), "Output already exists")
    require(Path(MESA).is_file(), "Mesa GLVND vendor file required")
    require("libEGL_mesa.so" in json.loads(Path(MESA).read_text())["ICD"]["library_path"], "Wrong EGL vendor")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
               LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
               LIBGL_DRIVERS_PATH="/usr/lib/x86_64-linux-gnu/dri",
               __EGL_VENDOR_LIBRARY_FILENAMES=MESA, LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe",
               EGL_PLATFORM="surfaceless", ABC_GL_ROBUST="0", ABC_PREFETCH="0", ABC_MJB_CACHE="0",
               LP_NUM_THREADS="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", MESA_SHADER_CACHE_DISABLE="true")
    env.pop("MUJOCO_EGL_DEVICE_ID", None)
    cases = [(V2, x) for x in OFFSETS] + [(V2, 2_200_000), (LEGACY, 2_000_000), (HIGH, 2_200_000)]
    baseline, binary, completed, controls, renderer = None, None, [], {}, None
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        env["ABC_SIM_CACHE_DIR"] = str(Path(tmp) / "cache")
        for i, (version, offset) in enumerate(cases):
            case = Path(tmp) / str(i)
            case.mkdir()
            subprocess.run([sys.executable, "-Bu", str(Path(__file__).resolve()), "--worker", str(case),
                            version, str(offset), str(int(i == 0))], check=True, env=env, timeout=240)
            record = json.loads((case / "result.json").read_text())
            renderer = renderer or record["renderer"]
            require(renderer == record["renderer"], "Unexpected renderer change")
            for j, data in enumerate(record["runs"]):
                tape_bytes = (case / f"{j}.bin").read_bytes()
                if baseline is None:
                    baseline, binary = data, tape_bytes
                require(data["tape_sha256"] == baseline["tape_sha256"], "Action tape changed")
                if version == V2:
                    require(data == baseline and binary == tape_bytes, f"V2 drift at {offset}, repetition {j}")
                    completed.append(dict(offset_s=offset, start="warm" if j else "cold",
                                          trace_sha256=data["trace_sha256"]))
                else:
                    ticks = zip(data["capture_ticks"], baseline["capture_ticks"], strict=True)
                    frames = list(zip(data["frames"][1:-1], baseline["frames"][1:-1], strict=True))
                    controls[version] = dict(
                        origin_s=offset, capture_ticks=data["capture_ticks"], end_tick=data["end_tick"],
                        trace_sha256=data["trace_sha256"], tick_minus_v2=[a - b for a, b in ticks],
                        initial_equal=data["frames"][0] == baseline["frames"][0],
                        different_chunk_frames_vs_v2={
                            key: [i for i, (a, b) in enumerate(frames, 1) if a[key] != b[key]]
                            for key in ("rgb_sha256", "jpeg_sha256", "state20_f32_hex")},
                        terminal_integration_equal=data["terminal_integration_sha256"]
                        == baseline["terminal_integration_sha256"])
                    require(controls[version]["initial_equal"], "V1 and V2 initial states differ")
                print(version, offset, j, record["renderer"], data["capture_ticks"], data["trace_sha256"], flush=True)
    require(controls[LEGACY]["capture_ticks"] != controls[HIGH]["capture_ticks"], "Missing V1 drift")
    report = dict(task=TASK, dev_seed=SEED, action_source_sha256=TRACE_SHA, historical_reference_sha256=FIXED_SHA,
                  renderer=record["renderer"], mujoco=record["mujoco"], regression_1="PASS", regression_2="PASS",
                  regression_3="PENDING", v2_byte_equal_runs=completed, v1_controls=controls, clock_v2=baseline)
    with out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        path, version, offset, repeat = args.worker
        worker(Path(path), version, int(offset), int(repeat))
    else:
        run(args.out.resolve())
