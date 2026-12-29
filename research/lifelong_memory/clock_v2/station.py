"""Lockstep ABC station installed as ora.playground.stations.abc_da by build.py.

Keep the native scene, reset, renderer, perception, IK, job and scoring code.
Clock decisions and every player call use integer physics ticks. In particular
the timestamp on a camera frame belongs to the snapshot, not the GL worker.
"""
from __future__ import annotations

import hashlib
import struct
import time
from pathlib import Path

import numpy as np

from ora.playground.stations import _native_abc_da as native
from ora.robot.yamctl import TickChunkPlayback

canonical = native.canonical
base = native.base
CLOCK_VERSION = "clock_v2"
HZ = 500
SIMULATOR_REVISION = (Path(__file__).resolve().parents[4] / "revision").read_text().strip()


class DaAbcStation(native.DaAbcStation):
    clock_version = CLOCK_VERSION
    simulator_revision = SIMULATOR_REVISION

    @property
    def clock(self):
        """Compatibility seconds for the existing Arena timing callback."""
        return self.physics_tick / HZ

    @clock.setter
    def clock(self, _wall_epoch):
        # Discard the legacy constructor's initial assignment before its _open.
        # Never accept clock_v1 absolute timestamps on an initialized station.
        if hasattr(self, "physics_tick"):
            raise AttributeError("clock_v2 starts each episode at tick zero")
        self.physics_tick = 0

    def _check_clock(self, clock):
        if super()._check_clock(clock) != "lockstep":
            raise ValueError("clock_v2 requires lockstep")
        return "lockstep"

    def _reset(self, seed):
        with self.lock:
            self.running = False
            self.fault = self._phase = None
            self.physics_tick = 0
            self.control_events = []
            self.control_boundaries_thirds = []
            self.capture_ticks = []
            self._schedule = hashlib.sha256(b"clock_v2:500:30\0")
            self.Playback = TickChunkPlayback
        super()._reset(seed)
        with self.lock:
            if self.rt or self.env.model.opt.timestep != 1 / HZ:
                raise ValueError("clock_v2 requires one 2 ms physics step per tick")
            self.last_identity = 0

    def _clock_fields(self):
        return dict(clock_version=self.clock_version, start_tick=0, end_tick=self.physics_tick,
                    control_schedule_hash=self._schedule.hexdigest(),
                    simulator_revision=self.simulator_revision)

    def clock_metadata(self):
        """Read after the final capture to include the last native integration."""
        with self.lock:
            if self.fault:
                raise RuntimeError(self.fault)
            return self._clock_fields()

    def _evaluate(self):
        # Job completion retains the native pre-integration score boundary.
        return {**super()._evaluate(), **self._clock_fields()}

    def _copy(self):
        # _copy executes with the native lock held. Keep the original wall
        # timestamp in field 3 for profiling and append the observation tick.
        return (*super()._copy(), self.physics_tick)

    def _observe(self, snapshot, jpeg=None):
        if snapshot is None:
            with self.lock:
                snapshot = self._copy()
        capture_tick = snapshot[7]
        result = super()._observe(snapshot, jpeg)
        result["capture_tick"] = capture_tick
        self.capture_ticks.append(capture_tick)
        return result

    def _now(self):
        return self.physics_tick

    def home(self, *args, **kwargs):
        raise NotImplementedError("Use episode reset for the clock_v2 evaluation station")

    def submit(self, actions, speed=1.0, lookahead=True):
        if speed != 1.0:
            raise ValueError("clock_v2 is calibrated for 30 Hz at speed=1")
        actions = np.asarray(actions, np.float64).reshape(-1, 20)
        with self.lock:
            if self.fault:
                raise RuntimeError(self.fault)
            if self.anchor20 is None:
                raise RuntimeError("A current observation is required before submit")
            idle = self.idle_since
            # The plan tail is committed at submission. The engine is created
            # later by physics, so checking it here would make the second
            # plan's IK velocity prior depend on thread scheduling.
            rest = self.tail is None or (idle is not None and self.physics_tick - idle > HZ)
            seed = canonical(self.env.get_state()) if self.tail is None else self.tail
            previous = None if rest else self.prev
            anchor = self.anchor20
            phase, token = self.observation_phase, self.observation_token
            episode = self._schedule
        start = time.monotonic()
        knots, stationary = self.kin.plan(actions, anchor, seed, previous)
        self.timing = {"plan_ms": (time.monotonic() - start) * 1e3, "fast_ik": self.kin._fast is not None}
        with self.lock:
            if episode is not self._schedule or self.fault:
                raise RuntimeError("Station reset or fault during IK")
            if phase is self.observation_phase and phase is not None and token is not None:
                phase.acknowledge_observation(self.env.data, token)
                if token == self.observation_token:
                    self.observation_token = None
            self.last_identity += 1
            job = native.Job(self.last_identity, np.asarray(knots, np.float64), stationary)
            job.lookahead, job.prepared_at = bool(lookahead), self.physics_tick
            self.tail, self.prev = job.knots[-1].copy(), job.knots[-2].copy()
            e = self.engine
            # A fast caller may submit the successor before physics picks up
            # the first job. Only the first queued job captures at bootstrap.
            if not self.pending and (e is None or (e.active_identity is None and not e.nq)):
                # Native bootstrap capture is before the ramp, including tick 0.
                job.started.set_result(self._copy())
            self.pending.append(job)
            self.running = True
        return job

    def _stream(self, tick):
        if self.engine is None:
            self.engine = self.Playback(native.CONTROL_DT, self.bounds, self.hold, tick,
                                        recovery=self.had_started, speed=1.0)
        player = self.engine
        if self.pending and not player.nq:
            job = self.pending[0]
            # A stalled sample has not executed. Its next knot is available
            # at the preceding sample, just as in the native lockstep gate.
            ready = min(job.prepared_at, player.last_time)
            player.enqueue(job.identity, job.knots, ready, stationary_arms=np.asarray(job.stationary, bool))
            self.jobs[job.identity] = self.pending.popleft()
        before = player.underflows
        self.hold = player.sample(tick)
        self.underflows += player.underflows - before
        self.had_started = player.started_once
        self._schedule.update(struct.pack("<cqqq", b"P", tick, player.phase_num, player.phase_den))
        for identity, row, count, thirds in player.events:
            if tick != (thirds + 2) // 3:
                raise RuntimeError("Missed a tick_player control event")
            event = (tick, identity, row, count)
            self.control_events.append(event)
            self.control_boundaries_thirds.append(thirds)
            self._schedule.update(struct.pack("<cqqiiq", b"E", *event, thirds))
            job = self.jobs[identity]
            if row == 0 and not job.started.done():
                job.started.set_result(self._copy())
            if row == count:
                self.metrics = self._evaluate()
                job.done.set_result(self.metrics)
                del self.jobs[identity]
        player.events.clear()
        idle = player.active_identity is None and not player.nq and not self.pending
        self.idle_since = (tick if self.idle_since is None else self.idle_since) if idle else None

    def _step(self, tick):
        self._stream(tick)
        env = self.env
        t0 = env.data.time
        _, _, terminated, truncated, info = env.step(canonical(self.hold), render_obs=False)
        if "task_success" in info:
            self.task_success = bool(info["task_success"])
        if terminated or truncated:
            self.episode_done = True
        # This is a diagnostic only. No MuJoCo time value enters the player.
        if abs(env.data.time - t0 - 1 / HZ) > 1e-9:
            raise RuntimeError("Expected exactly one 500 Hz MuJoCo step")
        if self.rec_tap is not None:
            self.rec_tap(time.monotonic(), env.data.time, canonical(env.get_state()), self.hold)
            if self.sim_tap is not None:
                self.sim_tap(env.data)
        self.physics_tick = tick + 1

    def _physics(self):
        base.pin("physics")
        wake, stalled = time.monotonic(), None
        while not self.stop:
            # Gate, sample and integrate atomically, also across resets.
            with self.lock:
                try:
                    tick = self.physics_tick
                    hold = self._hold_world(tick) if self.running else "idle"
                    if not hold:
                        self._step(tick)
                except Exception as exc:
                    self.running = False
                    self.fault = f"clock_v2 tick {self.physics_tick}: {exc}"
                    for job in list(self.jobs.values()) + list(self.pending):
                        for f in (job.started, job.done):
                            if not f.done():
                                f.set_exception(RuntimeError(self.fault))
                    continue
            # Wall time only paces the host and measures wait duration.
            if hold:
                wall = time.monotonic()
                if hold == "stall":
                    self.stalls += stalled is None
                    self.stall_s += wall - (wall if stalled is None else stalled)
                    stalled = wall
                else:
                    stalled = None
                time.sleep(0.0005 if hold == "stall" else 0.005)
                wake = time.monotonic()
            else:
                stalled = None
                wake += 1 / HZ
                delay = wake - time.monotonic()
                if delay > 0:
                    time.sleep(delay)


def make(args):
    return DaAbcStation(args.task, args.seed, args.variant or "abc_crank", view=args.view,
                        preset=args.preset or "abc-sim", sim_clock=args.sim_clock,
                        view_port=getattr(args, "view_port", None))
