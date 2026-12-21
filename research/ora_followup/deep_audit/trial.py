"""One independent attempt. Recording taps are installed only after reset/c0."""
from pathlib import Path
import json
import os
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import ROOT, HERE, PRIV, CONTROL, ARMS, ABC, V1, BAG, sha, suite
import trace_text as prior
from trace_text import ARM, ACTIVE, ground, simtrace, worker
from stimuli import prepare
prior.OUT = ACTIVE.parent


def native(x):
    if isinstance(x, (np.generic, np.ndarray)):
        return x.tolist()
    raise TypeError(type(x))


def record(f, **data):
    print(json.dumps(data, default=native, allow_nan=False, separators=(",", ":")), file=f)


class Trace(prior.Trace):
    live = None
    edge = 0
    score_key = None

    def capture(self, m, phase, chunk):
        super().capture(m, phase, chunk)
        if phase in ("initial","start"):
            with (self.path / "captures_public.jsonl").open("a") as f:
                record(f, chunk=chunk, rgb_sha256=self.rgb, state20=simtrace.array(m["state"]).reshape(20))
        if phase != "initial":
            if self.rec.edges != self.edge:
                self.edge = self.rec.edges
                self.save("contact_change", 3)
                self.keep_next = True
            return
        from physics import Recorder
        a = self.adapter
        g = ground.geometry(a, self.task, self.seed)
        self.info.update(prepare(ARM, self.task, g, m, a), privileged=ARM in PRIV)
        self.activate()
        self.count = self.scored = 0
        self.raw_plan = a.kin.plan
        self.raw_eval = a._evaluate
        self.control = None
        if ARM in CONTROL:
            from align import Micro
            self.control = Micro(a, g, ARM != "zero", macro=ARM in {"combined","pregrasp"},
                                 pregrasp=ARM == "pregrasp")
        self.rec = Recorder(a, g, self.path)
        self.out = (self.path / "plans.jsonl").open("x", buffering=1)
        self.outcomes = (self.path / "outcomes.jsonl").open("x", buffering=1)
        self.rec.start()
        Trace.live = self
        a.kin.plan = self.plan
        a._evaluate = self.score

    def station(self,m):
        super().station(m)
        if m.get("type") != "reply" or not str(m.get("id","")).startswith("pilot-"):
            return
        x = m.get("exec_metrics") or m.get("metrics") or {}
        now = tuple(str(x.get(k)) for k in ("num_grasped","num_placed","connected_mm","num_upright_plates_in_rack",
                    "num_plates_in_rack","num_mugs_hanging","ball_lost_after_hold","inside_tray","both_handles_gripped",
                    "selected_score","chain_ok","released","tray_table_contact","episode_done"))
        if now != self.score_key:
            self.save("progress_transition", 3)
            self.keep_next = True
            self.score_key = now

    def plan(self, actions, anchor, seed, previous):
        self.count += 1
        with self.adapter.lock:
            snapshot = self.rec.sample("plan", chunk=self.count)
        original, new, info = actions.copy(), actions, {}
        if self.control is not None:
            new, info = self.control.plan(actions.copy(), anchor.copy(), seed.copy(),
                                          None if previous is None else previous.copy(), snapshot)
            new = np.asarray(new,dtype=np.float64)
            assert new.shape == original.shape and np.isfinite(new).all()
        changed = not np.array_equal(new, original)
        assert not changed or ARM in {"micro","combined","pregrasp"}
        knots, stationary = self.raw_plan(new if changed else actions, anchor, seed, previous)
        if self.control is not None:
            if changed and not self.control.accept(knots, info):
                new, changed = original, False
                knots, stationary = self.raw_plan(actions, anchor, seed, previous)
            self.control.observe(knots,info)
        record(self.out, chunk=self.count, sim_s=snapshot["sim_s"], anchor=anchor, seed=seed,
               before=original, sent=new, changed=changed, diagnostics=info, knots=knots, stationary=stationary)
        return knots, stationary

    def score(self):
        m = self.raw_eval()
        self.scored += 1
        snap = self.rec.sample("chunk_end", chunk=self.scored, metrics=simtrace.finite(m))
        if self.control is not None:
            record(self.outcomes, **self.control.outcome(snap,self.scored))
        return m

    def detach(self):
        self.adapter._evaluate = self.raw_eval
        self.adapter.kin.plan = self.raw_plan
        self.rec.close()
        self.out.close()
        self.outcomes.close()
        Trace.live = None

    def finish(self,row):
        super().finish(row)
        row.update(deep_sources={p.name:sha(p) for p in sorted(HERE.glob("*.py"))},
                   privileged=ARM in PRIV, split="exploratory" if self.seed < 5 else "held_out",
                   route=self.info.get("route"),reset_trigger=self.info.get("reset_trigger"))


def main():
    assert Path.cwd() == ROOT.parent and ACTIVE.is_relative_to(ROOT / "attempts") and ARM in ARMS
    assert sha(Path(simtrace.__file__)) == "1a0b035bc670cc3fdf6e17373d2d9c6e1f706497bfc68bf32bddc61dd52627d1"
    simtrace.TASKS = {t:suite(t) for t in (*V1,*ABC,BAG)}
    simtrace.Trace = Trace
    original, startup = simtrace.wrap, worker._startup

    def start(args):
        assert args.out == prior.OUT / ARM and args.max_trials == 1
        result = startup(args)
        worker.HERE = HERE
        return result

    def install(w,stride):
        assert stride == 16
        original(w,stride)
        traced = w._one

        async def one(args,item,server,suite_cls,revisions):
            s, task, seed, path = item
            a = Trace.adapter = server.adapter
            Trace.budget = 1152 if s == "v1" else 768
            restore = ground.attach(a,task,seed)
            try:
                row = await traced(args,item,server,suite_cls,revisions)
            finally:
                live = Trace.live
                if live is not None:
                    live.detach()
                geo = restore()
            if geo is not None:
                with (path / "episode_trace.jsonl").open("a") as f:
                    record(f,task=task,suite=s,seed=seed,arm=ARM,turn_type="geometry",phase="terminal",geometry=geo)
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
