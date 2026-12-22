"""Stage C. Three resident native policy/simulator pairs on ONE locked rollout GPU.

Run from ora-runtime through followup-01/run_card.py <3|4|5|6>, with the
absolute sim-v1/station/bin/python -IBu canary_pool.py SHA RUN_DIR DEADLINE.
The CPU coordinator publishes immutable queue/*.json files atomically. A hard
link in claimed/ assigns each to just one station. Only done/ commits results.
"""
import asyncio
from contextlib import asynccontextmanager
import ctypes
import fcntl
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parent))
import workers as w
import rollout as rl

GPU = os.environ.get("CUDA_VISIBLE_DEVICES")
GIB = 1 << 30
MIRROR = "reasoning_pnp_a_mirror_image"
DISH = "load_plates_into_dish_rack"
TRAIN = dict(text_temperature=0.6, text_top_k=20, action_temperature=0.5, action_top_k=0)
ROUTE = dict(temperature=0.5, top_k=0, sampled=True)
NOW = time.monotonic
MAX_S = 12600
N = 3


def check(sha, run, deadline):
    assert __debug__ and sys.flags.isolated and os.geteuid() != 0
    assert Path.cwd() == w.RT and w.REPO == w.ROOT / "src" and w.ROOT.resolve() == w.ROOT
    assert run.parent == w.ROOT and run.resolve(strict=True) == run
    assert re.fullmatch(r"canary-c-[0-9]+", run.name)
    assert GPU in ("3", "4", "5", "6") and GPU == os.environ["MUJOCO_EGL_DEVICE_ID"]
    assert os.environ["MUJOCO_GL"] == "egl" and os.environ["HF_HUB_OFFLINE"] == "1"
    assert shutil.disk_usage(w.ROOT).free >= 200 * GIB
    lock = w.RT / f"followup-01/job-{GPU}.lock"
    fd, = (int(p.name) for p in Path("/proc/self/fd").iterdir() if p.is_symlink() and p.readlink() == lock)
    assert os.get_inheritable(fd)
    with lock.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError(f"Missing GPU {GPU} lock")
    start = w.read(run / "start.json")
    assert start["sha"] == sha and abs(start["deadline"] - deadline) <= 0.01
    assert math.isfinite(deadline) and 0 < deadline - start["started"] <= MAX_S + 0.01
    assert start["started"] <= time.time() < deadline
    assert re.fullmatch("[0-9a-f]{40}", sha)
    git = ["git", "--no-optional-locks", "-C", w.REPO]
    assert subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == sha
    assert not subprocess.check_output([*git, "status", "--porcelain"])
    return fd


def die_with_parent(expected):
    # A private station is a session leader. Its policy inherits that group
    # and the job lock. Neither process may outlive an unexpectedly lost parent.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() != expected:
        raise RuntimeError("Parent-death guard failed")


def prepare(out):
    for env, name in {
        "HOME": "home", "XDG_CACHE_HOME": "xdg", "TMPDIR": "tmp", "ABC_SIM_CACHE_DIR": "abc",
        "YAMCTL_BUILD": "yamctl", "HF_HOME": "hf", "TORCH_HOME": "torch",
        "TRITON_CACHE_DIR": "triton", "TORCHINDUCTOR_CACHE_DIR": "inductor", "CUDA_CACHE_PATH": "cuda",
        "TORCH_EXTENSIONS_DIR": "ext", "__GL_SHADER_DISK_CACHE_PATH": "gl", "MPLCONFIGDIR": "mpl",
        "MESA_SHADER_CACHE_DIR": "mesa", "NUMBA_CACHE_DIR": "numba", "TORCH_COMPILE_DEBUG_DIR": "debug",
    }.items():
        cache = out / "cache" / name
        cache.mkdir(exist_ok=True, parents=True)
        os.environ[env] = str(cache)
    os.environ.update(ORA_RUNTIME=str(w.RT), ORA_REPO=str(w.REPO), TORCHINDUCTOR_COMPILE_THREADS="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", MKL_NUM_THREADS="1", ABC_MJB_CACHE="0", ABC_PREFETCH="0")
    sys.path.insert(0, str(w.REPO / "research/ora_sim"))


def job(run, key):
    assert re.fullmatch(r"[A-Za-z0-9_-]+", key)
    marker = run / "claimed" / f"{key}.json"
    assert marker.is_file() and not marker.is_symlink()
    j = w.read(marker)
    assert type(j["train"]) is bool and type(j["seed"]) is type(j["policy_seed"]) is int
    if j["train"]:
        assert j["task"] == w.TASK and 20 <= j["seed"] < 120 and 0 < j["policy_seed"] < 2**31
    else:
        assert j["task"] in (w.TASK, MIRROR, DISH) and j["policy_seed"] == 10000 + j["seed"]
        assert 0 <= j["seed"] < (10 if j["task"] == w.TASK else 5)
    if j["adapter"] is not None:
        assert re.fullmatch(r"adapter-[0-9]{2}\.pt", j["adapter"])
        assert re.fullmatch(r"[a-f0-9]{64}", j["digest"])
    else:
        assert j["digest"] is None
    return j


def activate_kernel():
    """Only called inside a private venv-native policy. No top-k on route or FSQ."""
    import torch
    import distribution as d
    from canary_train import audit_v2

    base = d.Kernel._supports

    def supports(self, logits, rows, kind, slot):
        if kind == "text":
            yield from base(self, logits, rows, kind, slot)
        else:
            assert kind in ("route", "action") and self._rule(kind) == (0.5, 0)
            allowed = self._indices(kind, slot, logits.device)
            index = torch.tensor(rows, device=logits.device)
            if not torch.isfinite(logits[index[:, None], allowed[None, :]]).all():
                raise FloatingPointError("Non-finite logits on the legal support")
            yield rows, allowed.expand(len(rows), -1)

    d.RULE = tuple(TRAIN.values())
    d.Kernel._supports = supports
    d.audit_turn = audit_v2


class Adapter:
    """One wrapper for the process lifetime. No merges or base-parameter writes."""
    def __init__(self, engine):
        from adapters import attach
        self.model = attach(engine.requires_grad_(False), "all_lm")
        assert self.model.get_base_model() is engine
        self.params = {k: v for k, v in self.model.named_parameters() if v.requires_grad}
        assert len(self.params) == 304 and all(".lora_" in k for k in self.params)
        self.model.requires_grad_(False).eval()
        self.model.base_model.disable_adapter_layers()
        self.digest = None
        self.active = False

    def switch(self, run, spec):
        import torch
        digest = spec["digest"]
        start = NOW()
        copied = 0
        if digest is None:
            self.model.base_model.disable_adapter_layers()
            self.active = False
        else:
            if self.digest != digest:
                path = run / spec["adapter"]
                assert path.resolve(strict=True) == path and path.stat().st_size < 128 * 2**20
                raw = path.read_bytes()
                assert sha256(raw).hexdigest() == digest
                state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
                assert state.keys() == self.params.keys()
                for k, v in state.items():
                    assert v.shape == self.params[k].shape and v.dtype == self.params[k].dtype == torch.float32
                    if not torch.isfinite(v).all():
                        raise FloatingPointError(f"Adapter nonfinite {k}")
                with torch.no_grad():
                    for k, p in self.params.items():
                        p.copy_(state[k])
                copied = len(raw)
                self.digest = digest
            self.model.base_model.enable_adapter_layers()
            self.model.requires_grad_(False).eval()
            self.active = True
        switches = [m for m in self.model.modules() if hasattr(m, "lora_A") and hasattr(m, "lora_B")]
        assert len(switches) == 152 and all(m.disable_adapters == (not self.active) for m in switches)
        assert all(not m.merged for m in switches)
        assert (self.digest if self.active else None) == digest
        torch.cuda.synchronize()
        return dict(adapter=spec["adapter"], digest=digest, enabled=self.active,
                    bytes_copied=copied, load_s=NOW()-start, policy_pid=os.getpid(), gpu=int(GPU))


async def policy(run, out, ports):
    """Use workers.policy for verified load, FSQ, clocks, preflight and the socket server."""
    sys.path.insert(0, str(w.REPO))
    import torch
    from ora.inference.streaming import server
    from hf_session import HFSession
    from serving.sglang.serve import EMBODIMENT, SglangSession

    activate_kernel()
    from distribution import Kernel, audit_turn

    class Recorder(HFSession):
        def _sample(self, logits, ids, rule, *, chat, guard):
            if not self.train:
                return super()._sample(logits, ids, rule, chat=chat, guard=guard)
            assert not chat and guard is None and rule == list(TRAIN.values())
            assert len(ids) == len(self.records)
            token, record = self.kernel.sample(logits, ids, self._rng)
            self.records.append(record)
            return token, False

        def _forward(self, ids, positions, **media):
            if self.train:
                assert bool(media) == (not self.inputs)
                self.inputs.append(ids.detach())
                self.positions.append(positions.detach())
            return super()._forward(ids, positions, **media)

        @torch.inference_mode()
        def _generate(self, prepared, rule, force, chat, guard, prefill, base, evict):
            rl.room()
            start = NOW()
            args = (prepared, rule, force, chat, guard, prefill, base, evict)
            assert not chat and not prefill and base is None and not evict
            assert force == (self.protocol.think_token_id if self.turn == 0 else None)
            if self.train:
                result, details = self.capture(*args)
            else:
                assert rule[:2] == [0., 10] and .05 <= rule[2] <= 1. and rule[3] == 25
                result = super()._generate(*args)
                details = {}
            kind, returned, fired = result
            hidden = {self.protocol.think_token_id, self.protocol.stop_token_id, self.protocol.done_token_id}
            shown = [x for x in returned[1:] if x not in hidden] if kind != "action" else []
            row = dict(turn=self.turn, kind=kind, returned_ids=returned,
                       text=self.tokenizer.decode(shown, skip_special_tokens=False) if shown else "",
                       resident=self.resident_tokens, seconds=NOW()-start, guarded=fired, sampling=rule, **details)
            with (self.path / "turns.jsonl").open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
            return result

        def capture(self, prepared, rule, force, chat, guard, prefill, base, evict):
            assert rule == list(TRAIN.values()) and guard is None and prepared.image_grid_thw.shape == (3, 3)
            prev, pos0 = self.resident_tokens, self.next_position
            outputs = self.tokens["engine_completion"]
            self.inputs, self.positions, self.records = [], [], []
            if force is not None:
                self.records.append(self.kernel.forced(force, "opening"))
            features = []
            model = self.engine.model
            get_features = model.get_image_features

            def intercepted(*a, **kw):
                output = get_features(*a, **kw)
                v = output.pooler_output
                features.append(v.detach() if torch.is_tensor(v) else torch.cat(tuple(v), dim=0).detach())
                return output

            with patch.object(model, "get_image_features", intercepted):
                result = super()._generate(prepared, rule, force, chat, guard, prefill, base, evict)
            kind, returned, fired = result
            assert not fired and len(features) == 1
            length = self.tokens["engine_completion"] - outputs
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
            ids, positions = torch.cat(self.inputs).cpu(), torch.cat(self.positions, dim=1).cpu()
            assert positions.shape == (3, n+length-1) and ids.dtype == positions.dtype == torch.long
            assert torch.equal(ids[:n], prepared.input_ids.cpu().reshape(-1))
            assert ids[n:].tolist() == produced[:-1]
            assert torch.equal(positions[:, :n], prepared.position_ids.cpu().reshape(3, n) + pos0)
            first = int(positions[:, :n].max()) + 1
            assert torch.equal(positions[:, n:], torch.arange(first, first+length-1).expand(3, -1))
            visual = features[0].to(device="cpu", dtype=torch.bfloat16, copy=True).contiguous()
            assert visual.shape == (int((ids[:n] == self.cfg.image_token_id).sum()), self.cfg.hidden_size)
            assert torch.isfinite(visual).all()
            evicted = kind == "action"
            assert self.resident_tokens == (prev if evicted else prev + ids.numel())
            assert self.next_position == (pos0 if evicted else first + length - 1)
            mask = audit_turn(self.kernel, self.records, n, force, kind)
            assert len(mask) == ids.numel()+1 and not any(mask[:n])
            assert list(mask[n:]) == [r["mask"] for r in self.records]
            record = dict(turn=self.turn, kind=kind, seed=self.scenario, policy_seed=self.seed,
                          ids=ids, positions=positions, n_input=n, force=force, steps=self.records,
                          image_token_id=self.cfg.image_token_id, visual_features=visual,
                          image_grid_thw=prepared.image_grid_thw.detach().to("cpu", copy=True),
                          policy_token_mask=mask, evicted=evicted, resident_before=prev,
                          resident_after=self.resident_tokens, next_position_before=pos0,
                          next_position_after=self.next_position)
            target = self.path / f"turn-{self.turn:04d}.pt"
            assert not target.exists()
            tmp = target.with_suffix(".partial")
            with tmp.open("xb") as f:
                torch.save(record, f)
            tmp.rename(target)
            stats = {}
            for channel in ("think", "action", "done"):
                rows = [r for r in self.records if r["mask"] and r["channel"] == channel]
                stats[channel] = dict(token_count=len(rows), entropy_sum=sum(r["entropy"] for r in rows),
                                      logprob_sum=sum(r["lp"] for r in rows))
            assert sum(x["token_count"] for x in stats.values()) == sum(mask)
            self.inputs.clear()
            self.positions.clear()
            return result, dict(n_input=n, consumed_ids=ids.numel(), new_ids=length,
                                policy_tokens=sum(mask), visual_shape=list(visual.shape), channels=stats)

    class LiveRPC(server.StreamingInferenceServer):
        def __init__(self, backend, *a, **kw):
            super().__init__(backend, *a, **kw)
            adapter = Adapter(backend.engine)
            p = backend.policy
            sessions = 0

            async def begin(context):
                nonlocal sessions
                assert context.robot_id == f"pg{ports[0]}" and context.action_space_id == EMBODIMENT
                sessions += 1
                key = w.read(out / f"assignment-{sessions}.json")["id"]
                spec = job(run, key)
                assert context.seed == spec["policy_seed"]
                path = run / "episodes" / key
                assert path.is_dir() and path.resolve() == path
                loaded = adapter.switch(run, spec)
                w.write(path / "loaded.json", loaded)
                print("LOADED", key, loaded, flush=True)
                train = spec["train"]
                backend.prevent_repeats = backend.adaptive_action_temperature = not train
                backend.action_temperature_max = None if train else 1.0
                backend.default_sampling = list((TRAIN if train else w.DEFAULTS).values())
                assert backend.force_opening_reasoning
                session = SglangSession(backend, context)
                engine = Recorder(backend.engine, backend.session_cfg, p.protocol, None,
                                  (p.terminal_id, p.terminal_b_id), session.session.session_id, context.seed)
                engine.path, engine.train, engine.scenario = path, train, spec["seed"]
                engine.tokenizer = p.tokenizer
                engine.kernel = Kernel(p.protocol, p.terminal_b_id, p.newline_token_id, p.terminal_id)
                session.session = engine
                return session

            backend.open_session = begin

    with patch.object(server, "StreamingInferenceServer", LiveRPC):
        await w.policy(out, *ports)


def finish_episode(path, row, sha, train, table):
    """Retain rollout.finish fields for training, also handle eval and token_limit."""
    budget, decode = (300, TRAIN) if train else (1152, w.DEFAULTS)
    w.write(path / "result.json", row)
    assert row["status"] == "complete" and row["success_trace_complete"]
    assert row["decode_options"] == decode and row["chunk_budget"] == budget
    assert row["preset"] == "abc-sim" and row["sim_clock"] == "lockstep" and row["image_quality"] == 85
    assert row["camera_shapes"] == [[450, 600, 3]] * 3 and not row["prompt_updates"]
    turns = [json.loads(line) for line in (path / "turns.jsonl").read_bytes().splitlines()]
    assert all(t["turn"] == i for i, t in enumerate(turns, 1))
    actions = [t["returned_ids"] for t in turns if t["kind"] == "action"]
    assert len(actions) == row["chunks"] == len(row["model_ms"]) and all(len(a) == 5 for a in actions)
    assert sum(t["kind"] in ("text", "truncated") for t in turns) == row["reasoning_turns"]
    done = turns[-1]["kind"] == "done" and turns[-1]["returned_ids"][-1] == 252173
    if row["termination_reason"] == "token_limit":
        assert row.get("token_limit") and not done and not row["success"] and row["chunks"] < budget
    else:
        assert row["termination_reason"] == ("task_done" if done else "chunk_budget")
        assert done == (row["chunks"] < budget)
    summary = {k: row[k] for k in ("task", "seed", "policy_seed", "success", "ever_success", "status",
                                   "chunks", "reasoning_turns", "termination_reason", "elapsed_seconds", "revisions")}
    summary.update(sha=sha, revision=rl.REV, turns=len(turns), max_chunks=budget, sampling=decode,
                   guard=not train, adaptive=not train, terminal_success=row["success"], emitted_done_252173=done,
                   guard_hits=sum(t["guarded"] for t in turns))
    files = ["summary.json", "result.json", "turns.jsonl", "physical.jsonl", "chunk_success.jsonl", "loaded.json"]
    if train:
        assert row["task"] == w.TASK and row["suite"] == "v1" and summary["guard_hits"] == 0
        weights, scores, capacity = table[row["seed"]]
        pairs = re.findall(r"weight (\d+), score (\d+)", row["prompt"])
        assert sorted((int(x), int(y)) for x, y in pairs) == sorted(zip(weights, scores, strict=True))
        assert f"capacity is {capacity}." in row["prompt"]
        channels = {}
        for c in ("think", "action", "done"):
            entries = [t["channels"][c] for t in turns]
            n = sum(x["token_count"] for x in entries)
            channels[c] = dict(token_count=n, logprob_sum=sum(x["logprob_sum"] for x in entries),
                               mean_entropy=sum(x["entropy_sum"] for x in entries)/n if n else None)
        summary.update(channels=channels, route=ROUTE, capacity=capacity,
                       repeated_chunk_rate=(sum(x == y for x, y in zip(actions, actions[1:])) / (len(actions)-1)
                                            if len(actions) > 1 else None))
        for key in ("selected_weight", "selected_score", "placed_score", "optimum"):
            summary[key] = row["metrics"].get(key)
        packets = [f"turn-{i:04d}.pt" for i in range(1,len(turns)+1)]
        assert packets == sorted(p.name for p in path.glob("turn-*.pt"))
        files.extend(packets)
    w.write(path / "summary.json", summary)
    w.write(path / "shas.json", {name: sha256((path / name).read_bytes()).hexdigest() for name in files})
    return summary


async def station(run, out, ports, sha, deadline, fd):
    import worker
    import websockets
    sport, mport = ports
    bg = Path("agent_ui_backgrounds/v2")
    shutil.copytree(w.SIM / "cache" / bg, Path(os.environ["ABC_SIM_CACHE_DIR"]) / bg)
    startup, one, observe = worker._startup, worker._one, worker._observe
    table = current = None
    count = 0

    def setup(args):
        result = startup(args)
        os.environ["ABC_SIM_CACHE_DIR"] = str(out / "cache/abc")
        os.chdir(out)
        return result

    @asynccontextmanager
    async def service(args, sim):
        nonlocal table
        table = rl.verify_table(out)
        w.write(out / "station.json", dict(pid=os.getpid(), ports=ports, ready=time.time()))
        if sys.stdin.readline().strip() != "load":
            raise RuntimeError("Stopped while waiting to load")
        cmd = [w.VENV / "bin/python", "-IBu", SCRIPT, sha, run, str(deadline),
               "policy", out, str(sport), str(mport), str(os.getpid())]
        with (out / "policy.log").open("x") as log:
            p = await asyncio.create_subprocess_exec(
                *cmd, stdin=asyncio.subprocess.PIPE, stdout=log, stderr=asyncio.subprocess.STDOUT,
                pass_fds=(fd,), cwd=w.RT)
            w.write(out / "pid.json", dict(pid=p.pid))
            try:
                while not (out / "policy.json").exists():
                    if p.returncode is not None:
                        raise RuntimeError(f"Policy exited {p.returncode} during startup. See {out}/policy.log")
                    await asyncio.sleep(.1)
                assert w.read(out / "policy.json")["pid"] == p.pid
                yield p
            finally:
                p.stdin.close()
                code = await p.wait()
                w.write(out / "policy_exit.json", dict(code=code))
                if code:
                    raise RuntimeError(f"Policy exited {code}. See {out}/policy.log")

    def reserve():
        nonlocal current
        if count == 0:
            w.write(out / "ready.json", dict(ready=time.time()))
        key = sys.stdin.readline().strip()
        if not key:
            return None
        rl.room()
        spec = job(run, key)
        current = key, spec, NOW()
        w.write(out / f"assignment-{count+1}.json", dict(id=key, request=spec))
        path = run / "episodes" / key
        path.mkdir()
        assert path.resolve() == path
        suite = "abc_crank" if spec["task"] == DISH else "v1"
        return suite, spec["task"], spec["seed"], path

    async def trial(args, item, server, suite_cls, revisions):
        from ora.playground import suite
        _, spec, _ = current
        seed, pseed, task = spec["seed"], spec["policy_seed"], spec["task"]
        assert revisions == dict(ora=sha, abc_rigor_pinned=rl.ABC, abc_rigor=rl.ABC)
        preset = suite.PRESETS["abc-sim"]
        assert preset["decode"] == w.DEFAULTS

        class Trial(suite_cls):
            def __init__(self, options):
                super().__init__(options)
                assert self.cfg["seeds"] == list(range(20)) and self.cfg["abc_rigor"] == rl.ABC
                assert self.budget(task) == (768 if task == DISH else 1152)
                # Explicitly override the dish task's stock 768 for this protocol.
                self.a.num_chunks = 300 if spec["train"] else 1152
                self.cfg.update(seeds=[seed], policy_seed_base=pseed-seed, request_timeout=600)

        override = dict(preset, decode=(TRAIN if spec["train"] else w.DEFAULTS).copy())
        with patch.dict(suite.PRESETS, {"abc-sim":override}):
            r = await one(args, item, server, Trial, revisions)
        if r.get("termination_reason") == "token_limit":
            # Suite counts the model's exhaustion as a failure. Preserve both
            # the stock status and measured scene success, never retry this seed.
            assert r["status"] == "error" and not r["success"] and "scene_success" in r
            r.update(raw_status=r["status"], token_limit=True, status="complete")
        if r["status"] == "complete":
            assert server.adapter.seed == r["seed"] == seed and server.adapter.task == task
        return r

    def physical(jobs, result, path):
        observe(jobs, result, path)
        with (path / "physical.jsonl").open("x") as file:
            for i, fut in enumerate(jobs, 1):
                metrics = fut.result() if fut.done() and not fut.cancelled() and not fut.exception() else None
                print(json.dumps(dict(chunk=i, metrics=metrics), default=str), file=file)

    def complete(suite, task, seed, path, result):
        nonlocal count
        key, spec, start = current
        assert path == run / "episodes" / key and seed == spec["seed"] and task == spec["task"]
        if result.get("status") != "complete":
            w.write(path / "failed.json", result)
            if not spec["train"] and "ConnectionClosedError" in result.get("error",""):
                # A disconnected station is not a measured model outcome. _one
                # drains the websocket before returning. Never score this trial.
                w.write(run/"missing"/(key+".json"),dict(gpu=int(GPU),worker=out.name,
                        job_id=key,sha=sha,reason=result["error"],chunks=None,success=None))
                count += 1
                return
            raise RuntimeError(f"Episode failed, see {path}/failed.json")
        assert result["policy_seed"] == spec["policy_seed"]
        loaded = w.read(path / "loaded.json")
        assert loaded["digest"] == spec["digest"] and loaded["adapter"] == spec["adapter"]
        assert loaded["enabled"] == (spec["adapter"] is not None) and loaded["gpu"] == int(GPU)
        result.update(worker=out.name, job_id=key, adapter_load=loaded, episode_wall_s=NOW()-start)
        summary = finish_episode(path, result, sha, spec["train"], table)
        count += 1
        w.write(run / "done" / f"{key}.json", dict(**summary, job_id=key, gpu=int(GPU), worker=out.name,
                                                 adapter_load=loaded, completed=time.time()))

    args = SimpleNamespace(station_port=sport, model_port=mport, max_trials=512)
    old_serve, old_connect = websockets.serve, websockets.connect

    def serve(*args,**kw):
        kw["ping_timeout"] = 600
        return old_serve(*args,**kw)

    def connect(*args,**kw):
        # Avoid pausing the private station's receive queue (including
        # keepalives) while the same client waits for a long model response.
        kw["max_queue"] = 512
        return old_connect(*args,**kw)

    with patch.multiple(websockets, serve=serve, connect=connect), \
            patch.multiple(worker, _startup=setup, _one=trial, _observe=physical, _policy=service):
        completed = await worker.run_worker(args, reserve, complete)
    assert completed == count
    w.write(out / "exit.json", dict(completed=completed, time=time.time()))


def ports(run):
    # Reserve unique candidate ports across sibling pools during startup.
    result = []
    while len(result) < 2*N:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            try:
                (run / "ports" / str(port)).touch(exist_ok=False)
            except FileExistsError:
                continue
            result.append(port)
    return result


def cleanup(children, deadline, busy):
    # The coordinator created this pool under one run_card lock. Each direct
    # child was spawned as a private session leader. Gracefully close idle RPCs.
    for p in children.values():
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass
    forced = []
    for sec, sig in ((1 if busy else 12, signal.SIGTERM), (3, signal.SIGKILL)):
        until = NOW() + max(0., min(sec, deadline-time.time()-4))
        while NOW() < until and any(p.poll() is None for p in children.values()):
            time.sleep(.1)
        for p in children.values():
            if p.poll() is None:
                try:
                    if os.getpgid(p.pid) == p.pid:
                        os.killpg(p.pid, sig)
                        forced.append([p.pid, int(sig)])
                except ProcessLookupError:
                    pass
    return dict(codes={d.name:p.wait(timeout=3) for d,p in children.items()}, forced=forced)


def sample(directory):
    mem, util = map(int, subprocess.check_output(
        ["nvidia-smi", "-i", GPU, "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=4).strip().split(","))
    row = dict(t=time.time(), gpu=int(GPU), used_mib=mem, util_pct=util, disk_free=shutil.disk_usage(w.ROOT).free)
    with (directory / "resources.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    if mem >= 74 * 1024 or row["disk_free"] < 200 * GIB:
        raise RuntimeError(f"Resource stop {row}")
    return row


class Halt(RuntimeError):
    pass


def supervise(run, sha, fd, deadline):
    directory = run / f"pool-{GPU}"
    directory.mkdir()
    for name in ("queue","done","episodes"):
        assert (run/name).resolve(strict=True) == run/name and (run/name).is_dir()
    for name in ("claimed","ports"):
        (run/name).mkdir(exist_ok=True)
        assert (run/name).resolve(strict=True) == run/name
    children, active, served, claimed = {}, {}, [], set()
    start, stop_at, last = NOW(), NOW()+deadline-time.time()-15, -math.inf
    signal_stop = []

    def interrupt(sig, frame):
        signal_stop.append(sig)

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)

    def guard():
        nonlocal last
        if signal_stop or (run / "STOP").exists():
            raise Halt("STOP")
        if time.time() >= deadline-15 or NOW() >= stop_at:
            raise Halt("deadline")
        if shutil.disk_usage(w.ROOT).free < 200 * GIB:
            raise RuntimeError("Disk reserve")
        for d,p in children.items():
            if p.poll() is not None:
                raise RuntimeError(f"Station exited {p.returncode}: {d}/station.log")
        if NOW()-last >= 1.5:
            sample(directory)
            last = NOW()
            for d in children:
                if (d / "pid.json").is_file():
                    pid = w.read(d / "pid.json")["pid"]
                    proc = Path(f"/proc/{pid}/stat")
                    if not proc.exists() or proc.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                        raise RuntimeError(f"Policy stopped unexpectedly: {d}/policy.log")

    def barrier(marker, timeout):
        end = NOW()+timeout
        while not all((d / marker).exists() for d in children):
            guard()
            if NOW() >= end:
                raise TimeoutError(f"Awaiting {marker}")
            time.sleep(.1)

    def send(d, msg):
        print(msg, file=children[d].stdin, flush=True)

    def assign():
        free = [d for d in children if d not in active]
        if not free:
            return
        for f in sorted((run/"queue").glob("*.json")):
            key = f.stem
            if key in claimed:
                continue
            assert re.fullmatch("[A-Za-z0-9_-]+", key)
            assert f.resolve(strict=True) == f and f.is_file()
            claimed.add(key)
            try:
                os.link(f, run / "claimed" / f.name)
            except FileExistsError:
                continue
            spec = job(run, key)
            d = free.pop(0)
            active[d] = key
            print("CLAIM", GPU, d.name, key, spec["adapter"], time.time(), flush=True)
            send(d, key)
            if not free:
                break

    reason = "startup"
    try:
        sys.path.insert(0, str(w.REPO / "research/ora_baseline"))
        from verify import verify
        guard()
        verify()
        guard()
        pool_ports = ports(run)
        for i in range(N):
            out = directory / f"worker-{i}"
            out.mkdir()
            cmd = [w.SIM / "station/bin/python", "-IBu", SCRIPT, sha, run, str(deadline),
                   "station", out, str(pool_ports[2*i]), str(pool_ports[2*i+1]), str(os.getpid())]
            with (out / "station.log").open("x") as log:
                children[out] = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                    cwd=w.RT, text=True, start_new_session=True, pass_fds=(fd,))
        barrier("station.json", 300)
        for d in children:
            send(d, "load")
        barrier("ready.json", 900)
        w.write(run / f"ready-{GPU}.json", dict(sha=sha, gpu=int(GPU), startup_s=NOW()-start,
                                               workers=[w.read(d/"pid.json")["pid"] for d in children]))
        print("POOL_READY", GPU, time.time(), flush=True)
        while True:
            guard()
            for d, key in list(active.items()):
                marker = run / "done" / f"{key}.json"
                if (run/"missing"/marker.name).exists():
                    marker = run/"missing"/marker.name
                if marker.is_file():
                    summary = w.read(marker)
                    assert summary["gpu"] == int(GPU) and summary["worker"] == d.name and summary["sha"] == sha
                    served.append(key)
                    print("COMPLETE", GPU, d.name, key, summary["chunks"], summary["success"], flush=True)
                    del active[d]
            assign()
            time.sleep(.2)
    except Halt as e:
        reason = str(e)
    except BaseException as e:
        reason = "failure"
        w.write(run/f"error-{GPU}.json", dict(error=repr(e), active={d.name:k for d,k in active.items()},
                                             gpu=int(GPU), t=time.time()))
        raise
    finally:
        # The coordinator may issue STOP immediately after the last done/ commit.
        for d, key in list(active.items()):
            if (run / "done" / f"{key}.json").is_file():
                served.append(key)
                del active[d]
        status = cleanup(children, deadline, bool(active) or reason == "failure")
        w.write(directory / "exit.json", dict(**status, reason=reason, served=served, time=time.time(),
                                             outstanding={d.name:k for d,k in active.items()}))
        print("POOL_EXIT", GPU, reason, status, flush=True)


def main():
    os.umask(0o077)
    sha, run, deadline = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])
    if len(sys.argv) != 4:
        die_with_parent(int(sys.argv[8]))
    fd = check(sha, run, deadline)
    if len(sys.argv) == 4:
        assert Path(sys.prefix).resolve() == w.SIM / "station"
        supervise(run, sha, fd, deadline)
        return
    role, out, ports = sys.argv[4], Path(sys.argv[5]), [int(sys.argv[6]),int(sys.argv[7])]
    assert out.resolve(strict=True) == out and out.parent == run / f"pool-{GPU}"
    assert re.fullmatch(r"worker-[0-2]", out.name) and len(sys.argv) == 9
    prepare(out)
    if role == "station":
        assert Path(sys.prefix).resolve() == w.SIM / "station"
        asyncio.run(station(run, out, ports, sha, deadline, fd))
    else:
        assert role == "policy" and Path(sys.prefix).resolve() == w.VENV
        asyncio.run(policy(run, out, ports))


if __name__ == "__main__":
    main()
