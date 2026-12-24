"""Pipe-based station and resident native policy. Only a terminal bit crosses back as reward."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from multiprocessing.connection import Connection, Pipe
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

from ..policy import FreshOra, policy_input
from .bank import Bank, Hit, make_entry, make_key
from .protocol import (ABC, EXPLORATION, NATIVE, PACKAGE, REPO, STATION, write_json)


class Policy(FreshOra):
    """FreshOra owns episode teardown and verifies 24 recurrent and 8 KV layer lifetimes."""

    def __init__(self):
        import numpy as np
        import torch
        from ora.inference.streaming.backend import StreamingObservation
        from ora.playground.presets import PRESETS, SIM
        from research.ora_sim.hf_session import HFSession
        from serving.sglang.serve import EMBODIMENT, SglangSession
        from .trainer import load_model

        class TracedHF(HFSession):
            async def generate(self, prepared, *args, **kw):
                kind, ids, fired = await super().generate(prepared, *args, **kw)
                self.trace.append(dict(kind=kind, ids=ids, fired=fired, n_input=prepared.input_ids.numel(),
                                       resident_after=self.resident_tokens))
                return kind, ids, fired

        class Backend:
            force_opening_reasoning = prevent_repeats = True
            action_temperature_max = 1.
            processor = None
            station_id = "pg8893"

            async def open_session(self, context):
                stream = SglangSession(self, context)
                p = self.policy
                stream.session = TracedHF(self.engine, self.session_cfg, p.protocol, None,
                                          (p.terminal_id, p.terminal_b_id), stream.session.session_id, context.seed)
                return stream

            async def decode(self, ids):
                with torch.inference_mode():
                    return self.policy.decoder.decode(ids)

        self.stream = self.loaded = None
        shapes = tuple((*map(int, s.split("x")), 3) for s in PRESETS["abc-sim"]["camera_shapes"])
        self.native = SimpleNamespace(SHAPES=shapes, SIM=SIM, EMBODIMENT=EMBODIMENT, torch=torch,
                                      np=np, GIB=1 << 30, StreamingObservation=StreamingObservation)
        self.backend = b = Backend()
        b.engine, b.policy, b.session_cfg = load_model()
        b.fsq = b

    async def relay(self, text, frame):
        """Suite.trial delivers a changed task instruction as grounded chat on this capture."""
        from ora.inference.streaming.backend import StreamingChat
        from ora.robot.protocol import decode_jpeg_rgb

        n = self.native
        images = tuple(decode_jpeg_rgb(im, shape) for im, shape in zip(frame["images"], n.SHAPES, strict=True))
        obs = n.StreamingObservation(self.stream.turns, 0, 2000., images, n.np.array(frame["state"], n.np.float32))
        async for _ in self.stream.infer_chat(StreamingChat(text, obs)):
            pass

    async def run(self, wire, prompt, frame, seed, explore, checkpoint, snapshot, save_to, positive_only):
        from .trainer import hotload

        b = self.backend
        if checkpoint != self.loaded:
            b.engine = hotload(b.engine, Path(checkpoint) if checkpoint else None)
            self.loaded = checkpoint
        tok = b.policy.tokenizer
        hit, key, history, retrieval = Hit(), None, 0, 0.
        if snapshot:
            start = perf_counter()
            bank = Bank.load(snapshot, positive_only)
            history = bank.episodes
            key = make_key(self, prompt, frame["images"])
            hit = bank.retrieve(key, tok)
            retrieval = 1000 * (perf_counter() - start)
        initial = await self.start(hit.prefix + prompt, seed, explore=explore)
        if explore:
            b.default_sampling = EXPLORATION
        records, thoughts, states, ms = [], [], [], []
        update = None
        chunks = updates = 0
        limit = False
        try:
            while True:
                t0 = perf_counter()
                trace = self.stream.session.trace = []
                try:
                    if update:
                        await self.relay(update, frame)
                        updates += 1
                    step = await self.step(**frame)
                except RuntimeError as exc:
                    if "context budget exhausted" not in str(exc):
                        raise
                    limit = True
                    step = {"actions": None}
                ms.append((perf_counter() - t0) * 1000)
                states.append(frame["state"])
                if save_to:
                    records.append(dict(**frame, turns=trace))
                for turn in trace:
                    if turn["kind"] != "action" and len(turn["ids"]) > 1:
                        thoughts.append(tok.decode(turn["ids"], skip_special_tokens=True))
                chunks += int(step["actions"] is not None)
                wire.send(step["actions"])
                reply = wire.recv()
                if "success" in reply:
                    break
                frame, update = reply["frame"], reply["update"]
        finally:
            final = await self.close_episode()
        success = reply["success"] and not limit
        entry = None
        if key and (success or not positive_only):
            entry = make_entry(key, tok, thoughts, states, success, self.done, chunks)
            if limit:
                entry["failure_mode"] = "token_limit"
        info = dict(prefix=hit.prefix, history_size=history, prompt=prompt, success=success,
                    done=self.done, policy_seed=seed, chunks=chunks, token_limit=limit)
        if save_to:
            path = Path(save_to)
            path.mkdir(parents=True, exist_ok=True)
            self.native.torch.save(records, path / "episode.pt")
        wire.send(dict(**info, entry=entry, retrieval_ms=retrieval, hit_ids=hit.ids, hit_scores=hit.scores,
                       prefix_tokens=hit.tokens, hits_pos=hit.polarities.count("success"),
                       hits_neg=hit.polarities.count("failure"), model_ms=sum(ms),
                       model_after_open_ms=sum(ms[1:chunks]), model_after_open_chunks=max(chunks-1, 0),
                       prompt_updates=updates, reset=initial["fresh"] and final["released"],
                       kv_layers=initial["kv_layers"], gdn_layers=initial["gdn_layers"],
                       tokens=final["tokens"], peak_gib=final["peak_allocated_gib"]))


async def serve(fd):
    ora = Policy()
    with Connection(fd) as wire:
        wire.send("ready")
        while args := wire.recv():
            await ora.run(wire, **args)
    ora.shutdown()


@contextmanager
def policy_worker():
    parent, child = Pipe()
    env = dict(os.environ, PYTHONPATH=str(REPO))
    proc = subprocess.Popen([NATIVE, "-Bu", "-m", PACKAGE + ".rollout", "policy", str(child.fileno())],
                            env=env, pass_fds=(child.fileno(),))
    child.close()
    try:
        parent.recv()
        yield parent
        parent.send(None)
    finally:
        parent.close()
        proc.wait()
    if proc.returncode:
        raise RuntimeError(f"Policy process exited with {proc.returncode}")


class Station:
    def __init__(self):
        import abc_sim
        from ora.playground.presets import JPEG_QUALITY
        from ora.playground.stations.abc_da import DaAbcStation
        from ora.playground.suite import Suite
        from ora.robot.protocol import encode_jpeg_rgb

        if Path(abc_sim.__file__).resolve().parents[1] != ABC:
            raise RuntimeError(f"Unexpected ABC import: {abc_sim.__file__}")
        self.suites = {name: Suite(SimpleNamespace(suite=name)) for name in ("abc_crank", "v1", "puzzles_v1")}
        self.jpeg = lambda rgb: encode_jpeg_rgb(rgb, JPEG_QUALITY)
        self.station = DaAbcStation("put_plastic_bottles_in_bin", 0, "abc_crank",
                                    view=False, preset="abc-sim", sim_clock="lockstep")
        self.station.background("studio", "white")

    def trial(self, wire, row, snapshot, save_to, check=False):
        """Use the native physics thread, chunk-start capture and final FOH drain."""
        t0 = perf_counter()
        suite = self.suites[row["suite"]]
        task = row["name"]
        a = self.station
        info = a.reset(row["seed"], task)
        cap = a.capture(jpeg=self.jpeg)
        live = cap.get("prompt") or info["prompt"]
        prompt = suite.resolve_prompt(task, info["prompt"], suite.cfg.get("prompt_overrides", {}).get(task))
        budget = 2 if check else suite.budget(task)
        wire.send(dict(prompt=prompt, frame=policy_input(cap), seed=row["policy_seed"],
                       explore=row["split"] == "collect", checkpoint=row["checkpoint"],
                       snapshot=snapshot, save_to=save_to, positive_only=row["arm"] == "A3"))
        job = None
        for chunk in range(1, budget + 1):
            actions = wire.recv()
            if actions is None:
                a.drain()
                break
            job = a.submit(actions, speed=1., lookahead=chunk < budget)
            if chunk < budget:
                cap = a.capture_started(job, self.jpeg).result()
                new = cap.get("prompt") or live
                wire.send(dict(frame=policy_input(cap), update=new if new != live else None))
                live = new
            if chunk % 100 == 0:
                print(row["arm"], task, row["seed"], chunk, round(perf_counter()-t0, 1), flush=True)
        metrics = job.done.result() if job else cap["metrics"]
        wire.send(dict(success=bool(metrics.get("success"))))
        result = wire.recv()
        result.update(**{k: v for k, v in row.items() if k not in result}, budget=budget,
                      abc=suite.cfg["abc_rigor"], wall_s=perf_counter() - t0)
        if save_to:
            if result["prompt_updates"]:
                raise ValueError("Training data requires replaying a native prompt update")
            write_json(Path(save_to) / "episode.json", {k: v for k, v in result.items() if k != "entry"})
        return result


def lane(fd):
    with Connection(fd) as ctl, policy_worker() as wire:
        world = Station()
        try:
            ctl.send("ready")
            while job := ctl.recv():
                print("start", job["row"], flush=True)
                result = world.trial(wire, **job)
                ctl.send(result)
        finally:
            world.station.close()


def card(fds):
    """Parent retains the run_card lease until all assigned stations exit."""
    children = []
    for fd in fds:
        child = subprocess.Popen([STATION, "-Bu", "-m", PACKAGE + ".rollout", "lane", str(fd)],
                                 pass_fds=(fd,))
        os.close(fd)
        children.append(child)
    codes = [p.wait() for p in children]
    if any(codes):
        raise RuntimeError(f"Station failures {codes}")


if __name__ == "__main__":
    mode, *fds = sys.argv[1:]
    if mode == "card":
        card(list(map(int, fds)))
    elif mode == "lane":
        lane(int(fds[0]))
    else:
        asyncio.run(serve(int(fds[0])))
