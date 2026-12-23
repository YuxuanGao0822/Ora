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


class CampaignStation(DaAbcStation):
    """Apply the requested object layout even during the station's construction reset."""

    def __init__(self, task, seed, request):
        self.randomization = request
        super().__init__(task, seed, "abc_crank", view=False, preset="abc-sim", sim_clock="lockstep")


class BottleEpisode:
    def __init__(self, spec, out: Path):
        self.out = out
        self.oracle = out / "oracle"
        self.oracle.mkdir(parents=True)
        self.seed = spec["seed"]
        self.spec = spec
        self.task = spec["task"]
        self.played = {}
        self.jobs, self.rows, self.ticks = [], [], []

    def __enter__(self):
        station = self.station = CampaignStation(self.task, self.seed, self.spec.get("request"))
        if (station.room, station.table) != ("studio", "white"):
            station.background("studio", "white")
        station.reset(self.seed, self.task, randomization=self.spec.get("request", REQUEST.copy()))
        station.clock = 1024.0  # fixed epoch for the lockstep clock, same 2 ms increments
        env = station.env
        if "profile" in self.spec:
            from .physics_randomization import apply_profile

            self.profile = apply_profile(env, self.task, self.spec["profile"], self.spec["appearance"])
            self.diag = Diagnostics(env.model, env.data, self.profile.objects, self.profile.centers)
            np.savez(self.oracle / "frames.npz", centers=self.profile.centers, axes=self.profile.axes)
        else:
            self.profile = FingerBottle(env, self.spec["friction"])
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
        identity = self.station.engine.active_identity
        if identity is not None:
            self.played.setdefault(identity, len(self.played) + 1)
        self.ticks.append((sim_time, hold.copy(), measured.copy(), env.data.ctrl.copy(), env.data.qvel.copy(),
                           max(len(self.played), 1)))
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
        score, mask = "num_bottles_in_bin", "bottle_in_bin_mask"
        if "num_upright_mugs" in end:
            score, mask = "num_upright_mugs", "mug_upright_mask"
        elif "num_upright_plates_in_rack" in end:
            score, mask = "num_upright_plates_in_rack", "plate_upright_in_rack_mask"
        self.diag.save(self.oracle, dict(end, bottle_in_bin_mask=end[mask]))
        execution = dict(zip(("time_s", "hold", "measured", "ctrl", "qvel", "chunk"), zip(*self.ticks)))
        np.savez_compressed(self.oracle / "execution.npz", qpos=self.diag.qpos, **execution)
        outcomes = [dict(chunk=i, success=bool(m["success"]), in_bin=int(m[score]))
                    for i, m in enumerate(metrics, 1)]
        (self.oracle / "chunks.json").write_text(json.dumps(outcomes))
        with (self.out / "commands.jsonl").open("w") as f:
            for row in self.rows:
                print(json.dumps(row, allow_nan=False), file=f)
        return dict(chunks=len(metrics), ticks=len(self.ticks), success=bool(final["success"]),
                    in_bin=int(final[score]), post_step_success=bool(end["success"]),
                    post_step_in_bin=int(end[score]), underflows=int(end["underflows"]),
                    first_success_chunk=next((r["chunk"] for r in outcomes if r["success"]), None))

    def __exit__(self, *args):
        self.station.close()
        self.station.cam.shutdown()
        self.station.post.shutdown()
