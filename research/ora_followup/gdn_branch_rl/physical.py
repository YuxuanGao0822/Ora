"""Private ABC station under the parent's run_card descriptor, without TCP.

Use Station(out, fd) in a context manager. A pipelined step returns the
phase-locked start(N) capture and the native done(N-1) result. The simulator
waits at the native last-interval gate of N; live_metrics records that state.
Call drain() on policy termination, or step(..., last=True) at the budget.

No post-reset change to control periods, IK, FOH, evaluator or simulator.
At a fork we save the native integration vector, control history and timers.
Rebuild process-local MuJoCo bindings with the same recorded physical commands,
with no policy, vision encoder or intervening camera renders. Reject the fork
if the real integration state, controller, clocks, counters, RNG, or final
policy inputs differ. No executable object is deserialized from a snapshot.
"""
from __future__ import annotations

import fcntl
from hashlib import sha256
import json
import math
from multiprocessing.connection import Connection, Pipe
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np


RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P = RT / "followup-08-gdn-branch-rl"
SIM = RT / "sim-v1"
SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[3]
TRAY = "ball_tray_balancing"
TASKS = (TRAY, "load_plates_into_dish_rack", "reasoning_pnp_a_mirror_image")


def _room():
    if shutil.disk_usage(P).free < 200 << 30:
        raise RuntimeError("Disk threshold")
    if time.time() >= float(os.environ.get("PROBE_DEADLINE", "inf")):
        raise TimeoutError("Experiment deadline")


def _owned(p):
    p = Path(p)
    assert p.is_absolute() and p.is_relative_to(P) and p.resolve() == p
    return p


def _check(fd):
    _room()
    assert __debug__ and os.geteuid() and P.resolve(strict=True) == P and ROOT.is_relative_to(P)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu in ("1", "3", "4", "5", "6") and os.environ["MUJOCO_EGL_DEVICE_ID"] == gpu
    lock = RT / f"followup-01/job-{gpu}.lock"
    assert Path(f"/proc/self/fd/{fd}").readlink() == lock
    with lock.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise RuntimeError("Expected inherited run_card lock")


class Station:
    """Launch exactly one station in a distinct interpreter on the same GPU."""

    def __init__(self, out, fd):
        self.out = _owned(out)
        self.fd = int(fd)

    def __enter__(self):
        _check(self.fd)
        assert self.out.is_dir()
        self.conn, child = Pipe()
        argv = [SIM/"station/bin/python", "-IBu", SCRIPT, self.out, str(self.fd), str(child.fileno())]
        with child, (self.out / f"station-{time.time_ns()}.log").open("x") as log:
            self.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                         cwd=RT, pass_fds=(self.fd, child.fileno()))
        try:
            self.revisions = self._reply()
            return self
        except BaseException:
            self.close()
            raise

    def _reply(self):
        if not self.conn.poll(360):
            raise TimeoutError(f"Station unresponsive in {self.out}")
        ok, row = self.conn.recv()
        if not ok:
            raise RuntimeError(f"ABC station {self.out}: {row}")
        return row

    def _rpc(self, op, *args):
        _room()
        self.conn.send((op, args))
        return self._reply()

    def reset(self, seed, task=TRAY):
        return self._rpc("reset", int(seed), task)

    def step(self, actions, last=False):
        return self._rpc("step", np.asarray(actions, dtype=np.float32), bool(last))

    def save(self, path):
        return self._rpc("save", str(_owned(path)))

    def restore(self, path):
        return self._rpc("restore", str(_owned(path)))

    def drain(self):
        return self._rpc("drain")

    def close(self):
        self.conn.close()
        self.proc.wait(timeout=120)

    def __exit__(self, typ, value, tb):
        self.close()
        if typ is None and self.proc.returncode:
            raise RuntimeError(f"Station failed, see {self.out}")


def _prepare(out, fd):
    _check(fd)
    assert Path(sys.prefix).resolve() == SIM/"station" and Path.cwd() == RT
    assert sys.flags.isolated and sys.dont_write_bytecode
    os.umask(0o077)
    for key in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "ABC_SIM_CACHE_DIR", "YAMCTL_BUILD", "MPLCONFIGDIR",
                "NUMBA_CACHE_DIR", "MESA_SHADER_CACHE_DIR", "__GL_SHADER_DISK_CACHE_PATH", "CUDA_CACHE_PATH"):
        path = _owned(out/"station-cache"/key.lower())
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(ORA_REPO=str(ROOT), ORA_RUNTIME=str(RT), PYTHONDONTWRITEBYTECODE="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                      HF_HUB_OFFLINE="1", ABC_PREFETCH="0", ABC_MJB_CACHE="0", MUJOCO_GL="egl")
    sys.path.insert(0, str(ROOT/"research/ora_sim"))
    from layout import verify
    root, rev = verify()
    assert root == SIM/"layout"
    sys.path.insert(0, str(root))
    bg = Path("agent_ui_backgrounds/v2")
    dest = Path(os.environ["ABC_SIM_CACHE_DIR"])/bg
    if not dest.exists():
        shutil.copytree(SIM/"cache"/bg, dest)
    assert (dest/"index.json").is_file()
    os.chdir(out)
    return rev


def _plain(x):
    if isinstance(x, np.ndarray):
        return _plain(x.item() if x.size == 1 else x.tolist())
    if isinstance(x, np.generic):
        return _plain(x.item())
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted(_plain(v) for v in x)
    if isinstance(x, np.random.Generator):
        return _plain(x.bit_generator.state)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (bool, int, float, str, type(None))):
        return x
    if hasattr(x, "to_info"):
        return _plain(x.to_info(squeeze=True))
    return str(x)


def _dump(item):
    return json.dumps(_plain(item), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _timers(env):
    # Include terminal latches and perturbation phase in addition to visible
    # metrics. Static handles and model-bound C objects are rebuilt by reset.
    evaluator = """nworld hold_duration_s hold_started_at last_time_s hold_complete hold_completed_at
        completed_hold_s last_table_contact completed ball_lost rest_tray_z phase air_ended_at
        handles_seen_at settle_until touch_value touch_in_window touch_air_s final_reward
        early_placement late_placement rough_placement needs_handles usable_half_extents"""
    runtime = """duration_s window_s started_at_s deadline_s grip_detected_at_s last_both_handles_contact_at_s
        remaining_s display_prompt state contacted_handles perturbation_rng next_perturbation_at_s
        active_perturbation_until_s perturbation_direction_rad perturbation_run_pulses_remaining
        active_local_force_n applied_world_force_n perturbation_count last_perturbation_force_n balance_result"""
    def values(obj, keys):
        return {k: _plain(getattr(obj, "_"+k)) for k in keys.split() if hasattr(obj, "_"+k)}
    ev = values(env._task_evaluator, evaluator)
    rt = values(env._task_runtime, runtime)
    assert {"hold_complete", "phase", "ball_lost", "completed"} <= ev.keys()
    assert {"perturbation_rng", "perturbation_count"} <= rt.keys()
    return dict(evaluator=ev, runtime=rt)


def _metrics(row):
    m = _plain(row)
    if "ball_lost_after_hold" in m:
        m["ball_lost"] = m["ball_lost_after_hold"]
    return m


def _scene(m, d, metrics):
    center = d.site("ball_tray_center_site")
    rot = center.xmat.reshape(3, 3)
    ball = m.jnt_bodyid[m.joint("ball_tray_ball_joint").id]
    h = [float(d.geom(f"ball_tray_{arm}_handle_collision").xpos[2]) for arm in ("left", "right")]
    result = {k: metrics[k] for k in ("inside_tray", "ball_dropped", "tray_table_contact", "both_handles_gripped")}
    return dict(**result, tray_center_xyz=center.xpos.tolist(), tray_tilt_deg=math.degrees(
        math.acos(float(np.clip(rot[2, 2], -1, 1)))), handle_heights_m=h,
        handle_height_diff_m=h[0]-h[1], ball_local_xyz=(rot.T @ (d.xpos[ball]-center.xpos)).tolist())


class _World:
    def __init__(self):
        import mujoco as mj
        from ora.playground.stations.abc_da import DaAbcStation, canonical
        from ora.playground.presets import JPEG_QUALITY
        from ora.robot.protocol import encode_jpeg_rgb

        class Driven(DaAbcStation):
            def _physics(self):
                # Drive the original _stream / env.step loop from this thread
                # to the native gate. No wall-clock sleeps or snapshot races.
                return

        assert JPEG_QUALITY == 85
        self.mj, self.canonical = mj, canonical
        self.jpeg = lambda im: encode_jpeg_rgb(im, JPEG_QUALITY)
        self.a = Driven("put_plastic_bottles_in_bin", 0, "abc_crank", view=False,
                        preset="abc-sim", sim_clock="lockstep")
        self.a.background("studio", "white")

    def _reset(self, seed, task, clock):
        _room()
        assert task in TASKS and (0 <= seed < 20 or task == TRAY and 20 <= seed < 60)
        a = self.a
        a.reset(seed, task)
        assert not a.running and a.strict and not a.rt and a._plain() and not a.slots
        assert a.task == task and a.seed == seed and a.observation_phase is None
        self.clock0 = a.clock = clock
        self.e = a.env
        self.work = self.mj.MjData(self.e.model)
        self.actions, self.anchors, self.identities = [], [], []
        self.job = None
        self.ended = False
        self.native_prompt = self.e.prompt
        self.initial = self._state()

    def reset(self, seed, task):
        self._reset(seed, task, self.a.clock)
        return self._observe(None)

    def _state(self):
        flag = self.mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(self.mj.mj_stateSize(self.e.model, flag), dtype=np.float64)
        self.mj.mj_getState(self.e.model, self.e.data, state, flag)
        assert np.isfinite(state).all()
        return state

    def _advance(self, terminal):
        # One native physics tick per iteration, retaining planner history and
        # the lookahead interpolation between neighboring chunks.
        a, e = self.a, self.e
        dt = float(e.model.opt.timestep)
        for i in range(int(10 / dt)):
            if i % 128 == 0:
                _room()
            now = a.clock
            gate = a._hold_world(now)
            if gate:
                assert gate == "stall" and not terminal
                return
            a._stream(now)
            t0 = e.data.time
            _, _, terminated, truncated, info = e.step(self.canonical(a.hold), render_obs=False)
            if "task_success" in info:
                a.task_success = bool(info["task_success"])
            if terminated or truncated:
                a.episode_done = True
            assert abs(e.data.time - t0 - dt) < 1e-9
            a.clock = now + dt
            if self.job.done.done():
                assert terminal
                return
        raise TimeoutError("Missing ABC command boundary")

    def _submit(self, actions, last, recorded=None):
        a = self.a
        assert not self.ended and actions.ndim == 2 and actions.shape[1] == 20
        assert 2 <= len(actions) <= 64 and np.isfinite(actions).all()
        self.anchors.append(a.anchor20.copy())
        previous = self.job
        self.job = a.submit(actions, speed=1., lookahead=not last)
        assert not self.job.skipped
        if recorded is not None:
            # Native IDs are wall times. Restore their original values before
            # enqueue, including when a worker adopts another worker's fork.
            self.job.identity = a.last_identity = float(recorded)
        self.actions.append(actions)
        self.identities.append(self.job.identity)
        self._advance(last)
        assert previous is None or previous.done.done()
        self.ended = last
        assert self.job.started.done() and self.job.done.done() == last
        return None if last else self.job.started.result()

    def step(self, actions, last):
        return self._observe(self._submit(actions, last))

    def drain(self):
        if self.job is not None and not self.ended:
            self.a.drain()
            self._advance(True)
            assert self.job.done.done()
        self.ended = True
        return self._observe(None)

    def _observe(self, snap):
        a, e = self.a, self.e
        cap = a.capture(snap, jpeg=self.jpeg)
        assert self.native_prompt == cap["prompt"]
        assert len(cap["jpegs"]) == 3 and all(im.shape == (450, 600, 3) for im in cap["images"])
        assert cap["state"].shape == (20,) and np.isfinite(cap["state"]).all()
        m = _metrics(a.metrics)
        state = self._state()
        scene, live_scene, timers, live = {}, {}, {}, m
        if a.task == TRAY:
            timers = _timers(e)
            if e._step_task_eval is not None:
                live = _metrics(e._step_task_eval.to_info(squeeze=True))
            for row in (m, live):
                assert {"success", "hold_complete", "ball_lost_after_hold", "tray_lift_m"} <= row.keys(), row.keys()
            scene = _scene(e.model, a.snap.data, m)
            self.mj.mj_copyData(self.work, e.model, e.data)
            self.mj.mj_fwdPosition(e.model, self.work)
            live_scene = _scene(e.model, self.work, live)
        n = len(self.actions)
        row = dict(seed=int(a.seed), task=a.task, chunk=n, completed=n if self.ended else max(n-1, 0),
                   prompt=a.prompt, live_prompt=cap["prompt"], metrics=m, live_metrics=live, scene=scene,
                   live_scene=live_scene, sim_time_s=float(e.data.time), captured_time_s=float(a.snap.data.time),
                   image_hashes=[sha256(im).hexdigest() for im in cap["jpegs"]],
                   integration_sha256=sha256(state.tobytes()).hexdigest(), tick=int(e.cur_step))
        control = dict(clock=a.clock, tail=a.tail, prev=a.prev, hold=a.hold, anchor=a.anchor20,
                       speed=a.speed, started=a.had_started, episode_done=a.episode_done)
        row["signature"] = sha256(_dump([row, timers, control])).hexdigest()
        row.update(images=tuple(cap["jpegs"]), state=cap["state"])
        self.snapshot = row, state, timers, control
        return row

    def save(self, path):
        target = _owned(path)
        _room()
        row, state, timers, control = self.snapshot
        a = self.a
        assert 20 <= row["seed"] < 60 and a.task == TRAY and not self.ended
        assert self.job and a._hold_world(a.clock) == "stall" and not a.pending
        assert self._state().tobytes() == state.tobytes()
        assert self.job.identity == a.engine.active_identity and len(a.jobs) == 1
        target.parent.mkdir(exist_ok=True, parents=True)
        meta = dict(seed=row["seed"], chunk=row["chunk"], signature=row["signature"],
                    task=TRAY, clock0=self.clock0, timers=timers, controls=control)
        with target.open("xb") as stream:
            np.savez(stream, metadata=np.frombuffer(_dump(meta), np.uint8), integration=state, initial=self.initial,
                     playback=np.frombuffer(bytes(a.engine._p), np.uint8), actions=np.stack(self.actions),
                     identities=np.array(self.identities), anchors=np.stack(self.anchors))
        return dict(sha256=sha256(target.read_bytes()).hexdigest(), **{k: meta[k] for k in ("seed","chunk","signature")})

    def restore(self, path):
        source = _owned(path)
        assert source.is_file() and source.stat().st_uid == os.geteuid()
        with np.load(source, allow_pickle=False) as f:
            meta = json.loads(f["metadata"].tobytes())
            assert meta["task"] == TRAY and 20 <= meta["seed"] < 60
            assert 1 <= meta["chunk"] <= 200 and len(f["actions"]) == meta["chunk"]
            self._reset(meta["seed"], TRAY, meta["clock0"])
            assert self.initial.tobytes() == f["initial"].tobytes(), "Reset integration mismatch"
            for act, anchor, ident in zip(f["actions"], f["anchors"], f["identities"], strict=True):
                self.a.anchor20 = anchor.copy()
                snap = self._submit(act, False, ident)
            row = self._observe(snap)
            integration_error = float(np.abs(self._state()-f["integration"]).max())
            assert self._state().tobytes() == f["integration"].tobytes(), integration_error
            assert _dump(meta["timers"]) == _dump(self.snapshot[2]), "Evaluator or runtime mismatch"
            assert _dump(meta["controls"]) == _dump(self.snapshot[3]), "Controller mismatch"
            assert f["playback"].tobytes() == bytes(self.a.engine._p), "FOH state mismatch"
            assert row["signature"] == meta["signature"], "Restored frame or state mismatch"
            row["restore_max_abs"] = integration_error
            return row


def _serve(out, fd, pipe):
    with Connection(pipe) as conn:
        world = None
        try:
            rev = _prepare(_owned(out), fd)
            world = _World()
            conn.send((True, rev))
            while True:
                try:
                    op, args = conn.recv()
                except EOFError:
                    break
                _room()
                assert op in ("reset", "step", "save", "restore", "drain")
                conn.send((True, getattr(world, op)(*args)))
        except Exception:
            conn.send((False, traceback.format_exc()))
            raise
        finally:
            if world is not None:
                world.a.close()


if __name__ == "__main__":
    _serve(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
