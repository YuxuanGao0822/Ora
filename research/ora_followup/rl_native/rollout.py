"""Phase 1N. Frozen on-policy knapsack rollouts, one private station on locked GPU 1.

From ora-runtime, use run_card.py 1, the station Python -IBu, this file, the
checkout SHA, then one or more scenario:policy pairs, e.g. 20:20000 20:20001.
The generated CPU tensors are for the separate replay audit. No model updates.
"""
import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parent))
import workers as w

REV = "88b958391af7f29bcbbd166727d104d45391b713"
ABC = "254140d84269579b9fda112be17b36b846449931"
DECODE = dict(text_temperature=0.6, text_top_k=20, action_temperature=0.5, action_top_k=25)
SAMPLING = list(DECODE.values())
ROUTE = dict(temperature=0.5, top_k=25, sampled=True)


def check(sha):
    fd = w.check_lock()
    assert SCRIPT.parents[3] == w.REPO == w.ROOT / "src"
    git = ["git", "--no-optional-locks", "-C", w.REPO]
    assert subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == sha
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "ora", "serving",
                    "research/ora_sim", "research/ora_baseline", "research/ora_followup/rl_native"], check=True)
    return fd


def room():
    # Stop before a new file, leaving a margin for one full observation + metadata.
    if shutil.disk_usage(w.ROOT).free < 201 * w.GIB:
        raise RuntimeError("Insufficient disk space for new rollout records")


def directory(out, seed, policy_seed):
    return out / f"seed-{seed}-policy-{policy_seed}"


async def policy(out, sport, mport, config):
    """Reuse the real HF session loop, cache commitment, model loading and FSQ."""
    assert Path(sys.prefix).resolve() == w.VENV
    sys.path.insert(0, str(w.REPO))
    import torch
    import hf_session
    from importlib import metadata
    from distribution import Kernel, RULE, audit_turn
    from ora.inference.streaming import server

    assert list(RULE) == SAMPLING and list(RULE[2:]) == [ROUTE["temperature"], ROUTE["top_k"]]
    assert [metadata.version(k) for k in ("fla-core", "causal-conv1d", "peft")] == ["0.6.2", "1.7.0", "0.22.0"]
    assigned = {p: seed for seed, p in config["queue"]}
    opened = set()

    class TrainRPC(server.StreamingInferenceServer):
        def __init__(self, backend, *args, **kwargs):
            backend.prevent_repeats = backend.adaptive_action_temperature = False
            backend.action_temperature_max = None
            backend.default_sampling = SAMPLING.copy()
            backend.engine.requires_grad_(False)
            assert backend.force_opening_reasoning
            super().__init__(backend, *args, **kwargs)

    class Recorder(hf_session.HFSession):
        collecting = False

        async def open(self):
            await super().open()
            if self.session_id == "warm":
                return
            assert self.seed in assigned and self.seed not in opened
            opened.add(self.seed)
            self.path = directory(out, assigned[self.seed], self.seed)
            assert self.path.is_dir() and self.path.resolve() == self.path
            self.kernel = Kernel(self.protocol, self.terminal_b_id,
                                 newline_token_id=self.cfg.newline_token_id, terminal_id=self.terminal_id)
            assert self.n_slots == 5 and self.protocol.done_token_id == 252173

        def _sample(self, logits, ids, rule, *, chat, guard):
            if not self.collecting:
                return super()._sample(logits, ids, rule, chat=chat, guard=guard)
            assert not chat and guard is None and rule == SAMPLING
            assert len(ids) == len(self.records)
            token, rec = self.kernel.sample(logits, ids, self._rng)
            assert token == rec["token"]
            self.records.append(rec)
            return token, False

        def _forward(self, ids, positions, **media):
            if self.collecting:
                assert bool(media) == (not self.inputs)
                # The arguments to each real forward include the forced suffix,
                # but never include the last (unconsumed) output of the turn.
                self.inputs.append(ids.detach())
                self.positions.append(positions.detach())
            return super()._forward(ids, positions, **media)

        @torch.inference_mode()
        def _generate(self, prepared, rule, force, chat, guard, prefill, base, evict):
            if self.session_id == "warm":
                return super()._generate(prepared, rule, force, chat, guard, prefill, base, evict)
            room()
            assert not chat and guard is None and not prefill and base is None and not evict
            assert force == (self.protocol.think_token_id if self.turn == 0 else None)
            assert rule == SAMPLING and prepared.image_grid_thw.shape == (3, 3)
            start = w.now()
            prev, pos0 = self.resident_tokens, self.next_position
            previous_outputs = self.tokens["engine_completion"]
            self.inputs, self.positions, self.records = [], [], []
            if force is not None:
                self.records.append(self.kernel.forced(force, "opening"))
            features = []
            model = self.engine.model
            original = model.get_image_features

            def capture(*args, **kwargs):
                output = original(*args, **kwargs)
                pooled = output.pooler_output
                if not torch.is_tensor(pooled):
                    pooled = torch.cat(tuple(pooled), dim=0)
                features.append(pooled.detach())
                return output

            self.collecting = True
            try:
                with patch.object(model, "get_image_features", capture):
                    kind, returned, fired = super()._generate(
                        prepared, rule, force, chat, guard, prefill, base, evict)
            finally:
                self.collecting = False
            assert not fired and len(features) == 1
            # HFSession emits newline and the synthetic terminal directly,
            # bypassing _sample. A truncated text may end before either one.
            length = self.tokens["engine_completion"] - previous_outputs
            extra = length - len(self.records)
            assert extra in (0, 1, 2)
            if extra:
                assert self.records[-1]["token"] == self.protocol.stop_token_id
                self.records.append(self.kernel.forced(self.cfg.newline_token_id, "newline"))
                if extra == 2:
                    self.records.append(self.kernel.forced(self.terminal_id, "terminal"))
            produced = [r["token"] for r in self.records]
            assert len(produced) == length == len(self.inputs)
            assert returned == (produced[:5] if kind == "action" else
                                produced[:-2] if kind == "text" else produced)
            n = prepared.input_ids.numel()
            ids = torch.cat(self.inputs).cpu()
            positions = torch.cat(self.positions, dim=1).cpu()
            assert ids.dtype == positions.dtype == torch.long
            assert positions.shape == (3, n + length - 1)
            assert torch.equal(ids[:n], prepared.input_ids.cpu().reshape(-1))
            assert ids[n:].tolist() == produced[:-1]
            assert torch.equal(positions[:, :n], prepared.position_ids.cpu().reshape(3, n) + pos0)
            first = int(positions[:, :n].max()) + 1
            assert torch.equal(positions[:, n:], torch.arange(first, first + length - 1).expand(3, -1))
            visual = features[0].to(device="cpu", dtype=self.engine.get_input_embeddings().weight.dtype,
                                    copy=True).contiguous()
            assert visual.shape == (int((ids[:n] == self.cfg.image_token_id).sum()), self.cfg.hidden_size)
            assert visual.dtype == torch.bfloat16 and torch.isfinite(visual).all()
            evicted = kind == "action"
            assert self.resident_tokens == (prev if evicted else prev + ids.numel())
            assert self.next_position == (pos0 if evicted else first + length - 1)
            mask = audit_turn(self.kernel, self.records, n, force, kind)
            assert len(mask) == ids.numel()+1 and not any(mask[:n])
            assert list(mask[n:]) == [r["mask"] for r in self.records]
            # Scope is a single real turn, without pixel values or a model cache.
            packet = dict(turn=self.turn, kind=kind, seed=assigned[self.seed], policy_seed=self.seed,
                          ids=ids, positions=positions, n_input=n, force=force, steps=self.records,
                          image_token_id=self.cfg.image_token_id, visual_features=visual,
                          image_grid_thw=prepared.image_grid_thw.detach().to("cpu", copy=True),
                          policy_token_mask=mask, evicted=evicted, resident_before=prev,
                          resident_after=self.resident_tokens, next_position_before=pos0,
                          next_position_after=self.next_position)
            target = self.path / f"turn-{self.turn:04d}.pt"
            assert not target.exists()
            tmp = target.with_suffix(".part")
            with tmp.open("xb") as stream:
                torch.save(packet, stream)
            tmp.rename(target)
            stats = {}
            for channel in ("think", "action", "done"):
                rows = [r for r in self.records if r["mask"] and r["channel"] == channel]
                stats[channel] = dict(token_count=len(rows), entropy_sum=sum(float(r["entropy"]) for r in rows),
                                      logprob_sum=sum(float(r["lp"]) for r in rows))
            assert sum(x["token_count"] for x in stats.values()) == sum(mask)
            row = dict(turn=self.turn, kind=kind, returned_ids=returned, n_input=n, consumed_ids=ids.numel(),
                       new_ids=length, policy_tokens=sum(mask), resident=self.resident_tokens,
                       visual_shape=list(visual.shape), channels=stats, seconds=w.now()-start)
            with (self.path / "turns.jsonl").open("a") as stream:
                print(json.dumps(row, allow_nan=False), file=stream)
            self.inputs.clear()
            self.positions.clear()
            return kind, returned, fired

    # workers.policy checks policy_seed - 10000 against its seed whitelist.
    # The real environment seed is validated separately at the station below.
    with patch.object(w, "SEEDS", tuple(p - 10000 for p in assigned)), \
            patch.object(hf_session, "HFSession", Recorder), \
            patch.object(server, "StreamingInferenceServer", TrainRPC):
        await w.policy(out, sport, mport)
    assert opened == set(assigned)


def verify_table(out):
    from ora.sim.abc.tasks.reasoning_pnp.group_d import task_061_knapsack as task

    assert Path(task.__file__).resolve().is_relative_to(w.SIM / "layout")
    table = task._PROBLEMS
    assert task.NAME == w.TASK and len(table) == len(set(table)) == 120
    train, evaluation = set(table[20:120]), set(table[:20])
    assert not train.intersection(evaluation)
    w.write(out / "split.json", dict(train=[20, 119], evaluation=[0, 19], overlap=0,
                                     problem_table_sha256=sha256(json.dumps(table).encode()).hexdigest(),
                                     task_source_sha256=sha256(Path(task.__file__).read_bytes()).hexdigest()))
    return table


def finish(path, r, config, problem, policy_seed):
    w.write(path / "result.json", r)
    assert r["status"] == "complete" and r["task"] == w.TASK and r["suite"] == "v1"
    assert r["policy_seed"] == policy_seed and r["chunk_budget"] == 300
    assert r["success_trace_complete"] and len(r["model_ms"]) == r["chunks"]
    assert r["decode_options"] == DECODE and not r["prompt_updates"]
    assert r["sim_clock"] == "lockstep" and r["preset"] == "abc-sim" and r["image_quality"] == 85
    assert r["camera_shapes"] == [[450, 600, 3]] * 3
    weights, scores, capacity = problem
    pairs = re.findall(r"weight (\d+), score (\d+)", r["prompt"])
    assert sorted((int(x), int(y)) for x, y in pairs) == sorted(zip(weights, scores, strict=True))
    assert f"capacity is {capacity}." in r["prompt"]
    turns = [json.loads(line) for line in (path / "turns.jsonl").read_text().splitlines()]
    assert all(t["turn"] == i for i, t in enumerate(turns, 1))
    actions = [t["returned_ids"] for t in turns if t["kind"] == "action"]
    assert len(actions) == r["chunks"] and all(len(a) == 5 for a in actions)
    assert sum(t["kind"] in ("text", "truncated") for t in turns) == r["reasoning_turns"]
    stopped = bool(turns[-1]["kind"] == "done" and turns[-1]["returned_ids"][-1] == 252173)
    assert stopped == (r["chunks"] < 300)
    assert r["termination_reason"] == ("task_done" if stopped else "chunk_budget")
    channels = {}
    for c in ("think", "action", "done"):
        rows = [t["channels"][c] for t in turns]
        n = sum(x["token_count"] for x in rows)
        channels[c] = dict(token_count=n, logprob_sum=sum(x["logprob_sum"] for x in rows),
                           mean_entropy=sum(x["entropy_sum"] for x in rows)/n if n else None)
    summary = {k: r[k] for k in ("task", "seed", "policy_seed", "success", "ever_success", "status",
                                  "chunks", "reasoning_turns", "termination_reason", "elapsed_seconds", "revisions")}
    summary.update(sha=config["sha"], revision=REV, turns=len(turns), channels=channels,
                   max_chunks=300, sampling=DECODE, route=ROUTE, guard=False, adaptive=False,
                   capacity=capacity, terminal_success=r["success"], emitted_done_252173=stopped,
                   repeated_chunk_rate=(sum(x == y for x, y in zip(actions, actions[1:])) / (len(actions)-1)
                                        if len(actions) > 1 else None))
    for key in ("selected_weight", "selected_score", "placed_score", "optimum"):
        summary[key] = r["metrics"].get(key)
    w.write(path / "summary.json", summary)
    files = sorted(path.glob("turn-*.pt"))
    assert [f.name for f in files] == [f"turn-{i:04d}.pt" for i in range(1, len(turns) + 1)]
    files.extend(path / f for f in ("summary.json", "result.json", "physical.jsonl",
                                    "chunk_success.jsonl", "turns.jsonl"))
    w.write(path / "shas.json", {f.name: sha256(f.read_bytes()).hexdigest() for f in files})
    print("ROLLOUT_EPISODE", path, json.dumps(summary), flush=True)
    return summary


async def station(out, config, fd):
    import worker

    bg = Path("agent_ui_backgrounds/v2")
    shutil.copytree(w.SIM / "cache" / bg, Path(os.environ["ABC_SIM_CACHE_DIR"]) / bg)
    startup, one, observe = worker._startup, worker._one, worker._observe
    sport, mport = config["ports"]
    queue = config["queue"]
    completed = []

    def setup(args):
        result = startup(args)
        os.environ["ABC_SIM_CACHE_DIR"] = str(out / "cache/abc")
        os.chdir(out)
        return result

    async def trial(args, item, server, suite_cls, revisions):
        from ora.playground import suite

        seed, pseed = queue[len(completed)]
        assert revisions == dict(ora=config["sha"], abc_rigor_pinned=ABC, abc_rigor=ABC)
        assert item == ("v1", w.TASK, seed, directory(out, seed, pseed))
        preset = suite.PRESETS["abc-sim"]
        assert preset["decode"] == w.DEFAULTS

        class TrainTrial(suite_cls):
            def __init__(self, options):
                super().__init__(options)
                assert self.budget(w.TASK) == 1152 and self.cfg["seeds"] == list(range(20))
                assert self.cfg["abc_rigor"] == ABC
                self.a.num_chunks = w.BUDGET
                # The stock client sends policy_seed_base + scene seed.
                self.cfg.update(seeds=[seed], policy_seed_base=pseed-seed, request_timeout=600)

            def check_revisions(self):
                assert self.rev == revisions
                super().check_revisions()

        # Suite.trial reads this value at the beginning of the RPC. The server
        # independently checks every actual rule before running the HF decoder.
        with patch.dict(suite.PRESETS, {"abc-sim": dict(preset, decode=DECODE.copy())}):
            result = await one(args, item, server, TrainTrial, revisions)
        if result["status"] == "complete":
            assert server.adapter.seed == result["seed"] == seed and server.adapter.task == w.TASK
        return result

    def physical(jobs, result, path):
        observe(jobs, result, path)
        with (path / "physical.jsonl").open("x") as f:
            for i, job in enumerate(jobs, 1):
                m = job.result() if job.done() and not job.cancelled() and not job.exception() else None
                print(json.dumps(dict(chunk=i, metrics=m), default=str), file=f)

    @asynccontextmanager
    async def service(args, sim):
        nonlocal table
        table = verify_table(out)
        cmd = [w.VENV / "bin/python", "-IBu", SCRIPT, "--policy", out, config["sha"]]
        with (out / "policy.log").open("x") as log:
            p = await asyncio.create_subprocess_exec(
                *cmd, stdin=asyncio.subprocess.PIPE, stdout=log, stderr=asyncio.subprocess.STDOUT,
                pass_fds=(fd,), cwd=w.RT)
            w.write(out / "pid.json", dict(pid=p.pid))
            try:
                deadline = w.now() + 900
                while not (out / "policy.json").exists():
                    if p.returncode is not None or w.now() > deadline:
                        raise RuntimeError(f"Native policy did not start. See {out}/policy.log")
                    await asyncio.sleep(.1)
                assert w.read(out / "policy.json")["pid"] == p.pid
                print("ROLLOUT_READY", out, flush=True)
                yield p
            finally:
                p.stdin.close()
                code = await p.wait()
                w.write(out / "policy_exit.json", dict(code=code))
                if code:
                    raise RuntimeError(f"Policy exited {code}. See {out}/policy.log")

    def reserve():
        room()
        seed, policy_seed = queue[len(completed)]
        path = directory(out, seed, policy_seed)
        path.mkdir()
        return "v1", w.TASK, seed, path

    def complete(suite, task, seed, path, result):
        s, p = queue[len(completed)]
        assert seed == s and task == w.TASK and suite == "v1" and path == directory(out, s, p)
        completed.append(finish(path, result, config, table[seed], p))

    table = None
    args = SimpleNamespace(station_port=sport, model_port=mport, max_trials=len(queue))
    with patch.multiple(worker, _startup=setup, _one=trial, _observe=physical, _policy=service):
        count = await worker.run_worker(args, reserve, complete)
    assert count == len(completed) == len(queue)
    w.write(out / "summary.json", dict(**config, completed=completed, memory=w.read(out / "memory.json")))
    print("ROLLOUT_COMPLETE", out, count, flush=True)


def main(sha, specs):
    fd = check(sha)
    assert Path(sys.prefix).resolve() == w.SIM / "station"
    assert 1 <= len(specs) <= 4
    queue = []
    for spec in specs:
        seed, pseed = map(int, spec.split(":"))
        assert 20 <= seed <= 119 and 0 < pseed < (1 << 31)
        queue.append((seed, pseed))
    assert len({p for _, p in queue}) == len(queue)
    room()
    out = w.ROOT / f"workers-rl-{time.time_ns()}" / "worker-0"
    out.mkdir(parents=True)
    w.prepare(out)
    sys.path.insert(0, str(w.REPO / "research/ora_baseline"))
    from verify import verify
    verify()
    with socket.socket() as a, socket.socket() as b:
        for s in (a, b):
            s.bind(("127.0.0.1", 0))
        ports = [s.getsockname()[1] for s in (a, b)]
    config = dict(sha=sha, revision=REV, ports=ports, queue=queue, route=ROUTE, decode=DECODE,
                  task=w.TASK, max_chunks=w.BUDGET, prevent_repeats=False, adaptive_action_temperature=False)
    w.write(out / "config.json", config)
    print("ROLLOUT_DIR", out, queue, flush=True)
    asyncio.run(station(out, config, fd))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "--policy":
        dest, commit = Path(sys.argv[2]), sys.argv[3]
        check(commit)
        w.prepare(dest)
        cfg = w.read(dest / "config.json")
        assert cfg["sha"] == commit and cfg["revision"] == REV
        asyncio.run(policy(dest, *cfg["ports"], cfg))
    else:
        main(sys.argv[1], sys.argv[2:])
