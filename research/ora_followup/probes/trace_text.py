"""Passive observation taps for the fixed ABC probe. All sends belong to Suite.

The intervention policy can read only the current capture from the sidecar at
decision time. A start capture does not contain that chunk's eventual score.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
RT = Path.cwd()
F = RT / "followup-01"
OUT = RT / "followup-02-probes"
SIM = Path(os.environ["ORA_REPO"]) / "research/ora_sim"
sys.path[:0] = [str(HERE), str(F), str(SIM)]
import simtrace
import worker
import ground

ARM = os.environ["ORA_PROBE_ARM"]
ACTIVE = Path(os.environ["ORA_PROBE_ACTIVE"])
REV = "88b958391af7f29bcbbd166727d104d45391b713"


class Trace(simtrace.Trace):
    adapter = None
    hello = False
    seen_bytes = 0

    def write(self, turn_type, **fields):
        if turn_type == "capture":
            fields["rgb_sha256"] = self.rgb
        self.events[turn_type] += 1
        row = dict(task=self.task, suite=self.suite, seed=self.seed, arm=ARM, turn_type=turn_type,
                   timestamp_s=round(time.monotonic()-self.origin, 6), **fields)
        self.stream.write(json.dumps(simtrace.finite(row), separators=(",", ":"), ensure_ascii=False,
                                     allow_nan=False) + "\n")

    def activate(self):
        # A different pointer per worker. Atomic publish before Suite sends start_episode.
        tmp = ACTIVE.with_suffix(f".{time.time_ns()}.tmp")
        simtrace.publish(tmp, self.info)
        os.replace(tmp, ACTIVE)

    def begin(self):
        assert self.path == OUT / ARM / self.suite / self.task / f"seed-{self.seed:03d}"
        super().begin()
        self.info = dict(task=self.task, suite=self.suite, seed=self.seed, arm=ARM,
                         path=str(self.path), budget=self.budget)
        self.activate()
        self.by_turn = {}
        self.side = self.path / "interventions.jsonl"

    def capture(self, m, phase, chunk):
        self.rgb = [sha256(x).hexdigest() for x in m["images"]]
        super().capture(m, phase, chunk)
        if phase not in ("initial", "start"):
            return
        with (self.path / "captures.jsonl").open("a") as f:
            print(json.dumps(simtrace.finite(dict(chunk=chunk, metrics=m.get("metrics") or {},
                                                  rgb_sha256=self.rgb)), allow_nan=False), file=f)
        if phase == "initial":
            geo = ground.geometry(self.adapter, self.task, self.seed)
            if geo:
                self.write("geometry", phase="initial", geometry=geo)
                if ARM == "spatial":
                    self.info["grounding"] = geo["prompt"]
                if ARM == "oracle" and self.task in ground.GRIDS:
                    self.info["colors"] = [v["label"].removesuffix(" cube") for v in geo["objects"]]
                self.activate()

    def model(self, m):
        if m["type"] == "server_hello":
            assert m["checkpoint_sha256"] == "ora-bf16-" + REV
            self.hello = True
            self.write("verified", model=m["checkpoint_sha256"], config=m.get("config_sha256"))
        if m["type"] == "text_delta":
            ids = list(m.get("token_ids") or ())
            text = m["text"]
            key = m.get("turn_id"), m.get("observation_seq")
            self.write("text_delta", turn_id=key[0], observation_seq=key[1], frame_id=self.anchor,
                       chunk_idx=self.latest_chunk, text=text, token_ids=ids)
            entry = self.by_turn.setdefault(key, dict(turn_id=key[0], observation_seq=key[1],
                frame_id=self.anchor, chunk_idx=self.latest_chunk, text="", token_ids=[]))
            entry["text"] += text
            entry["token_ids"].extend(ids)
        if m["type"] in ("text_done","action_chunk","episode_closed") and self.side.exists():
            n = self.side.stat().st_size
            if n != self.seen_bytes:
                self.save("policy_event", 2)
                self.keep_next = True
                self.seen_bytes = n
        super().model(m)

    def finish(self, row):
        super().finish(row)
        simtrace.publish(self.path / "text_turns.json", list(self.by_turn.values()))
        row.update(arm=ARM, base_revision=REV, commit=os.environ["PROBE_SHA"],
                   hello_verified=self.hello, intervention_log=self.side.exists(),
                   probe_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in
                                 [Path(__file__), HERE/"policy.py", HERE/"serve.py", HERE/"ground.py"]})
        row["trace_matches_worker"] &= self.hello


def main():
    assert ARM in ("base","force","neutral","oracle","spatial") and ACTIVE.is_relative_to(OUT)
    assert sha256(Path(simtrace.__file__).read_bytes()).hexdigest() == (
        "1a0b035bc670cc3fdf6e17373d2d9c6e1f706497bfc68bf32bddc61dd52627d1")
    assert Path(worker.__file__) == SIM / "worker.py"
    simtrace.TASKS = {t:"v1" for t in (*ground.TASKS, "reasoning_pnp_d_knapsack")}
    simtrace.TASKS["load_plates_into_dish_rack"] = "abc_crank"
    simtrace.Trace = Trace
    original = simtrace.wrap
    startup = worker._startup

    def start(args):
        result = startup(args)
        worker.HERE = HERE
        return result

    def install(w, stride):
        assert stride == 16
        original(w, stride)
        traced = w._one

        async def one(args, item, server, suite_cls, revisions):
            suite, task, seed, path = item
            assert seed in range(5)
            Trace.adapter = server.adapter
            Trace.budget = 768 if suite == "abc_crank" else 1152
            restore = ground.attach(server.adapter, task, seed)
            try:
                row = await traced(args, item, server, suite_cls, revisions)
            finally:
                geo = restore()
            if geo is not None:
                with (path / "episode_trace.jsonl").open("a") as f:
                    print(json.dumps(dict(task=task, suite=suite, seed=seed, arm=ARM,
                          turn_type="geometry", phase="terminal", geometry=geo), allow_nan=False), file=f)
            if row.get("status") == "complete":
                assert row["chunk_budget"] == Trace.budget and row["image_quality"] == 85
                assert row["preset"] == "abc-sim" and row["sim_clock"] == "lockstep"
                assert row["revisions"]["ora"] == os.environ["PROBE_SHA"]
            return row
        w._one = one

    worker._startup = start
    simtrace.wrap = install
    simtrace.main()

if __name__ == "__main__":
    main()
