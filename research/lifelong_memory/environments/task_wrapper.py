"""One ABC lockstep station per episode. All oracle products stay on this side of IPC."""
import json
from pathlib import Path

import numpy as np
from ora.playground.stations.abc_da import DaAbcStation
from ora.robot.protocol import encode_jpeg_rgb

from .diagnostics import Diagnostics
from .physics_randomization import FingerBottle, TASK, REQUEST


def encode(image):
    return encode_jpeg_rgb(image, 85)


class BottleEpisode:
    def __init__(self, spec, out: Path):
        self.out = out
        self.oracle = out / "oracle"
        self.oracle.mkdir(parents=True)
        self.seed = spec["seed"]
        self.friction = spec["friction"]
        self.jobs, self.rows, self.ticks = [], [], []

    def __enter__(self):
        station = self.station = DaAbcStation(TASK, self.seed, "abc_crank", view=False,
                                               preset="abc-sim", sim_clock="lockstep")
        if (station.room, station.table) != ("studio", "white"):
            station.background("studio", "white")
        station.reset(self.seed, TASK, randomization=REQUEST.copy())
        station.clock = 1024.0  # fixed epoch for the lockstep clock, same 2 ms increments
        env = station.env
        self.profile = FingerBottle(env, self.friction)
        self.diag = Diagnostics(env.model, env.data)
        station.rec_tap = self._record
        self.prompt = station.prompt
        self.capture = station.capture(jpeg=encode)
        self.observation_tick = 0
        np.savez_compressed(self.out / "first.npz", rgb=self.capture["images"], state=self.capture["state"],
                            **{f"jpeg{i}": np.frombuffer(x, np.uint8) for i, x in enumerate(self.capture["jpegs"])})
        return self

    def _record(self, wall, sim_time, measured, hold):
        env = self.station.env
        self.ticks.append((sim_time, hold.copy(), measured.copy(), env.data.ctrl.copy(), env.data.qvel.copy()))
        self.diag.sample(env.model, env.data)

    def submit(self, command, last):
        job = self.station.submit(command["actions"], speed=1., lookahead=not last)
        self.jobs.append(job)
        self.rows.append(dict(chunk=len(self.jobs), observation_tick=self.observation_tick,
                              ik=job.knots.tolist(), **command))
        if not last:
            self.capture = self.station.capture_started(job, encode).result()
            self.observation_tick = int(job.started.result()[1])

    def finish(self):
        station = self.station
        station.drain()
        metrics = [job.done.result() for job in self.jobs]
        with station.lock:
            station.running = False
            final = metrics[-1] if metrics else station._evaluate()
            end = station._evaluate()
        self.profile.save(self.oracle)
        self.diag.save(self.oracle, end)
        execution = dict(zip(("time_s", "hold", "measured", "ctrl", "qvel"), zip(*self.ticks)))
        np.savez_compressed(self.oracle / "execution.npz", qpos=self.diag.qpos, **execution)
        outcomes = [dict(chunk=i, success=bool(m["success"]), in_bin=int(m["num_bottles_in_bin"]))
                    for i, m in enumerate(metrics, 1)]
        (self.oracle / "chunks.json").write_text(json.dumps(outcomes))
        with (self.out / "commands.jsonl").open("w") as f:
            for row in self.rows:
                print(json.dumps(row, allow_nan=False), file=f)
        return dict(chunks=len(metrics), ticks=len(self.ticks), success=bool(final["success"]),
                    in_bin=int(final["num_bottles_in_bin"]), post_step_success=bool(end["success"]),
                    post_step_in_bin=int(end["num_bottles_in_bin"]), underflows=int(end["underflows"]),
                    first_success_chunk=next((r["chunk"] for r in outcomes if r["success"]), None))

    def __exit__(self, *args):
        self.station.close()
        self.station.cam.shutdown()
        self.station.post.shutdown()
