"""One frozen Ora episode inside a lane. No changes to the simulator or suite files."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "probes")]
import trace_text as prior
from trace_text import ARM, ACTIVE, ground, simtrace, worker

ROOT = Path("/data1/workspace/gaoyuxuan2/ora-runtime/followup-03-micro")
prior.OUT = ROOT


def native(x):
    if isinstance(x, (np.generic, np.ndarray)):
        return x.tolist()
    raise TypeError(type(x))


class Trace(prior.Trace):
    live = None

    def capture(self, m, phase, chunk):
        super().capture(m, phase, chunk)
        if phase != "initial":
            return
        # The Suite has not sent start_episode. Read geometry synchronously at reset.
        from poses import Recorder
        from micro import Micro
        a = self.adapter
        g = ground.geometry(a, self.task, self.seed)
        if ARM.endswith("_spatial") or ARM == "prefill":
            self.info["grounding"] = g["prompt"]
        if ARM == "prefill":
            self.info["geometry"] = g
        self.activate()
        self.count = self.scored = 0
        self.raw_plan = a.kin.plan
        self.raw_eval = a._evaluate
        self.control = Micro(a, g, ARM in ("micro", "micro_spatial"))
        self.rec = Recorder(a, g, self.path)
        self.out = (self.path / "plans.jsonl").open("x", buffering=1)
        self.rec.start()
        Trace.live = self
        a.kin.plan = self.plan
        a._evaluate = self.score

    def plan(self, actions, anchor, seed, previous):
        self.count += 1
        # Physics is held by the stock lockstep gate. Do not infer gripper state
        # from an earlier captured image or advance the sim to inspect a release.
        with self.adapter.lock:
            snapshot = self.rec.sample("plan", chunk=self.count)
        original = actions.copy()
        new, info = self.control.plan(actions.copy(), anchor.copy(), seed.copy(),
                                      None if previous is None else previous.copy(), snapshot)
        new = np.asarray(new, dtype=np.float64)
        assert new.shape == original.shape and np.isfinite(new).all()
        changed = not np.array_equal(new, original)
        if ARM not in ("micro", "micro_spatial"):
            assert not changed
        knots, stationary = self.raw_plan(new if changed else actions, anchor, seed, previous)
        self.control.observe(knots, info)
        record = dict(chunk=self.count, sim_s=snapshot["sim_s"], anchor=anchor, seed=seed,
                      before=original, sent=new, changed=changed, diagnostics=info,
                      knots=knots, stationary=stationary)
        print(json.dumps(record, default=native, allow_nan=False, separators=(",", ":")), file=self.out)
        return knots, stationary

    def score(self):
        # abc_da._stream calls this under the physics lock, on the final row.
        m = self.raw_eval()
        self.scored += 1
        self.rec.sample("chunk_end", chunk=self.scored)
        return m

    def detach(self):
        self.adapter._evaluate = self.raw_eval
        self.adapter.kin.plan = self.raw_plan
        self.rec.close()
        self.out.close()
        Trace.live = None

    def finish(self, row):
        super().finish(row)
        row.update(micro_sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(HERE.glob("*.py"))},
                   changed_policy_input=ARM == "prefill" or ARM.endswith("_spatial"),
                   privileged=ARM not in ("zero",))


def main():
    assert Path.cwd() == ROOT.parent and ACTIVE.is_relative_to(ROOT)
    assert ARM in ("zero", "zero_spatial", "prefill", "micro", "micro_spatial")
    assert hashlib.sha256(Path(simtrace.__file__).read_bytes()).hexdigest() == (
        "1a0b035bc670cc3fdf6e17373d2d9c6e1f706497bfc68bf32bddc61dd52627d1")
    simtrace.TASKS = dict.fromkeys(ground.TASKS, "v1")
    simtrace.Trace = Trace
    original = simtrace.wrap
    startup = worker._startup

    def start(args):
        assert args.out == ROOT / ARM and args.max_trials == 1
        result = startup(args)
        worker.HERE = HERE
        return result

    def install(w, stride):
        assert stride == 16
        original(w, stride)
        traced = w._one

        async def one(args, item, server, suite_cls, revisions):
            suite, task, seed, path = item
            a = Trace.adapter = server.adapter
            Trace.budget = 1152
            restore = ground.attach(a, task, seed)
            try:
                row = await traced(args, item, server, suite_cls, revisions)
            finally:
                live = Trace.live
                if live is not None:
                    live.detach()
                geo = restore()
            if geo is not None:
                with (path / "episode_trace.jsonl").open("a") as f:
                    print(json.dumps(dict(task=task, suite=suite, seed=seed, arm=ARM,
                          turn_type="geometry", phase="terminal", geometry=geo), allow_nan=False), file=f)
            if row.get("status") == "complete":
                assert live is not None and live.scored == live.count == row["chunks"]
                assert row["revisions"]["ora"] == os.environ["PROBE_SHA"]
            return row

        w._one = one

    worker._startup = start
    simtrace.wrap = install
    simtrace.main()


if __name__ == "__main__":
    main()
