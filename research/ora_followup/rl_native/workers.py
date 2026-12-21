"""Phase 0N.3. Run one group (1, 2 or 3 processes) on the locked GPU 1.

From ora-runtime, use python3 followup-01/run_card.py 1 followed by the
absolute station Python -IBu, this script, the expected commit and group size.
One station and one native HF service per worker, re-used for all its trials.
No training, batching, modified sampling, SGLang engine, or precomputed vision.
"""
import asyncio
from contextlib import asynccontextmanager, ExitStack
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
ROOT = RT / "followup-05-rl-native"
VENV = ROOT / "venv-native"
SIM = RT / "sim-v1"
SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[3]
TASK = "reasoning_pnp_d_knapsack"
SEEDS = (0, 1, 2, 3)
BUDGET = 300
GIB = 1 << 30
DEFAULTS = dict(text_temperature=0.0, text_top_k=10, action_temperature=0.05, action_top_k=25)
now = time.monotonic


def write(path, data):
    tmp = path.with_suffix(".part")
    with tmp.open("x") as f:
        print(json.dumps(data, allow_nan=False, ensure_ascii=False), file=f)
    if path.exists():
        raise FileExistsError(path)
    tmp.rename(path)


def read(path):
    return json.loads(path.read_text())


def check_lock():
    assert __debug__ and os.geteuid() and Path.cwd() == RT and sys.flags.isolated
    assert REPO.is_relative_to(ROOT) and ROOT.resolve() == ROOT
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"
    assert shutil.disk_usage(ROOT).free >= 200 * GIB
    lock = RT / "followup-01/job-1.lock"
    fd, = [int(p.name) for p in Path("/proc/self/fd").iterdir() if p.is_symlink() and p.readlink() == lock]
    assert os.get_inheritable(fd)
    with lock.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return fd
        raise RuntimeError("No exclusive GPU 1 lock")


def prepare(out):
    assert out.parent.parent == ROOT and out.resolve() == out and out.parent.name.startswith("workers-")
    for key, folder in {
        "HOME": "home", "XDG_CACHE_HOME": "xdg", "TMPDIR": "tmp", "ABC_SIM_CACHE_DIR": "abc",
        "YAMCTL_BUILD": "yamctl", "HF_HOME": "hf", "TORCH_HOME": "torch",
        "TRITON_CACHE_DIR": "triton", "TORCHINDUCTOR_CACHE_DIR": "inductor", "CUDA_CACHE_PATH": "cuda",
        "TORCH_EXTENSIONS_DIR": "ext", "__GL_SHADER_DISK_CACHE_PATH": "gl", "MPLCONFIGDIR": "mpl",
        "MESA_SHADER_CACHE_DIR": "mesa", "NUMBA_CACHE_DIR": "numba", "TORCH_COMPILE_DEBUG_DIR": "debug",
    }.items():
        cache = out / "cache" / folder
        cache.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(cache)
    os.environ.update(ORA_RUNTIME=str(RT), ORA_REPO=str(REPO), TORCHINDUCTOR_COMPILE_THREADS="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", MKL_NUM_THREADS="1", ABC_MJB_CACHE="0", ABC_PREFETCH="0")
    sys.path.insert(0, str(REPO / "research/ora_sim"))


async def policy(out, sport, mport):
    """Native equivalent of ora_sim/serve.py for this dedicated venv."""
    assert Path(sys.prefix).resolve() == VENV and sys.prefix != sys.base_prefix
    os.chdir(out)
    sys.path.insert(0, str(REPO))
    import numpy as np
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    from hf_session import HFSession
    from ora.inference.checkpoint import policy_precision
    from ora.inference.streaming.backend import StreamingObservation
    from ora.inference.streaming.server import StreamingInferenceServer, StreamingServerCfg
    from ora.playground.presets import PRESETS, SIM as sampling
    from ora.rl.rollout.sglang_session import Qwen35SglangSessionCfg
    # These classes implement the protocol and FSQ. Replace the engine session
    # before opening it, exactly as in research/ora_sim/serve.py.
    from serving.sglang.serve import CAMERAS, EMBODIMENT, Policy, SglangSession

    versions = {}
    for key in ("torch", "transformers", "torchvision", "triton", "peft",
                "flash-linear-attention", "fla-core", "causal-conv1d", "flash-attn"):
        try:
            versions[key] = metadata.version(key)
        except metadata.PackageNotFoundError:
            versions[key] = None
    print("NATIVE", versions)
    assert torch.__version__ == "2.14.1+cu126" and versions["transformers"] == "5.19.0"
    assert versions["torchvision"] == "0.29.1+cu126" and versions["triton"] == "3.8.0"
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 0)
    _, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(23 * GIB / total, 0)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    checkpoint = RT / "models/bf16-88b95839"
    assert checkpoint.resolve() == checkpoint and policy_precision(checkpoint) in ("bf16", None)
    preset = PRESETS["abc-sim"]
    shapes = tuple((*map(int, s.split("x")), 3) for s in preset["camera_shapes"])
    context_len = preset["serving"]["context"]
    p = Policy(checkpoint, max_input_tokens=context_len)
    cfg = Qwen35SglangSessionCfg(
        protocol=p.protocol, temperature=1.0, max_context_tokens=context_len,
        max_text_tokens=preset["serving"]["max_text_tokens"], newline_token_id=p.newline_token_id,
        image_token_id=p.image_token_id, hidden_size=p.hidden_size, capture_visual_features=False)
    terminals = (p.terminal_id, p.terminal_b_id)
    state = p.norm_stats.state
    config = StreamingServerCfg(
        checkpoint_sha256="ora-bf16-88b958391af7f29bcbbd166727d104d45391b713",
        config_sha256=hashlib.sha256((checkpoint / "ora_config.json").read_bytes()).hexdigest(),
        server_id="ora-abc-transformers-bf16", camera_keys=CAMERAS, camera_shapes=shapes,
        state_dim=len(state["q01"] if "q01" in state else state["mean"]),
        action_space_id=EMBODIMENT, action_horizon=p.model_cfg.emitted_action_horizon, action_dim=20,
        replan_stride=p.model_cfg.trained_replan_stride,
        action_start_offset_steps=p.model_cfg.trained_action_start_offset_steps,
        max_context_tokens=context_len, host="127.0.0.1", port=mport, max_image_tokens=4096)

    def image_tokens(shape):
        assert shape in shapes
        proc = p.adapter.processor.image_processor
        return proc.get_number_of_image_patches(shape[0], shape[1], {}) // proc.merge_size**2

    class Trace(HFSession):
        def _generate(self, prepared, rule, *args, **kwargs):
            t = now()
            kind, ids, fired = super()._generate(prepared, rule, *args, **kwargs)
            row = dict(turn=self.turn, kind=kind, ids=ids, guarded=fired, sampling=rule,
                       resident=self.resident_tokens, seconds=now()-t)
            with (out / f"turns-{self.seed-10000}.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            return kind, ids, fired

    class Session(SglangSession):
        def __init__(self, backend, context):
            super().__init__(backend, context)
            self.session = Trace(backend.engine, cfg, p.protocol, None, terminals, self.session.session_id,
                                 context.seed)

    class Backend:
        supports_decode_options_override = True
        supports_chat_attachments = False
        supports_proprioception_options = True
        force_opening_reasoning = prevent_repeats = adaptive_action_temperature = True
        action_temperature_max = 1.0
        default_sampling = sampling
        session_cfg, policy, processor = cfg, p, None

        async def open_session(self, context):
            assert context.robot_id == f"pg{sport}" and context.action_space_id == EMBODIMENT
            assert context.seed - 10000 in SEEDS
            return Session(self, context)

        async def decode(self, ids):
            with torch.inference_mode():
                actions = p.decoder.decode(ids)
            assert actions.shape == (p.model_cfg.emitted_action_horizon, 20) and np.isfinite(actions).all()
            return actions

    b = Backend()
    b.fsq = b
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(checkpoint), local_files_only=True, token=False, trust_remote_code=False,
        use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        use_kernels=False, output_loading_info=True)
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors"):
        if info.get(k):
            raise RuntimeError(f"Loading {k}: {str(info[k])[:240]}")
    b.engine = model.eval().to("cuda:0")
    assert b.engine.config.text_config.vocab_size >= p.protocol.vocabulary_size
    server = StreamingInferenceServer(b, config, image_tokens=image_tokens)
    try:
        # A synthetic prefill and one cached token absorb first-use Triton JIT.
        # No simulated trial, benchmark observation or sampling state is consumed.
        warm = HFSession(b.engine, cfg, p.protocol, None, terminals, "warm", 42)
        await warm.open()
        rng = np.random.default_rng(42)
        obs = StreamingObservation(
            observation_seq=0, capture_time_ns=0, deadline_budget_ms=2000,
            images=tuple(rng.integers(0, 256, s, dtype=np.uint8) for s in shapes),
            state=np.zeros(config.state_dim, dtype=np.float32))
        prepared = await asyncio.to_thread(p.prepare_gpu, obs, "Put the plastic bottles in the bin.")
        await warm.generate(prepared, list(sampling), force=p.protocol.think_token_id, prefill=True)
        with torch.inference_mode():
            logits = warm._forward(torch.tensor([p.protocol.think_token_id], device="cuda"),
                                   torch.full((3, 1), warm.next_position, dtype=torch.long, device="cuda"))
            assert torch.isfinite(logits).all()
        await warm.close()
        await b.decode([slot[0] for slot in p.protocol.action_schedule])
        del warm, logits, prepared
        torch.cuda.synchronize()
        async with server.serve():
            loop = asyncio.get_running_loop()
            eof = asyncio.Event()
            loop.add_reader(sys.stdin.fileno(), eof.set)
            try:
                write(out / "policy.json", dict(pid=os.getpid(), versions=versions,
                                                ready=now(), attention="sdpa"))
                await eof.wait()
            finally:
                loop.remove_reader(sys.stdin.fileno())
    finally:
        p.encoder.close()
        write(out / "memory.json", dict(allocated_bytes=torch.cuda.max_memory_allocated(),
                                        reserved_bytes=torch.cuda.max_memory_reserved()))


async def station(out, sport, mport, fd):
    import worker

    bg = Path("agent_ui_backgrounds/v2")
    shutil.copytree(SIM / "cache" / bg, Path(os.environ["ABC_SIM_CACHE_DIR"]) / bg)
    startup, one, observe = worker._startup, worker._one, worker._observe

    def setup(args):
        result = startup(args)  # Verifies pinned station layout read-only.
        os.environ["ABC_SIM_CACHE_DIR"] = str(out / "cache/abc")
        os.chdir(out)
        return result

    async def limited(args, item, server, suite_cls, revisions):
        class Trial(suite_cls):
            def __init__(self, options):
                super().__init__(options)
                assert self.budget(TASK) == 1152
                self.a.num_chunks = BUDGET
                # RPC watchdog only. An opening text turn may span 2,048 tokens.
                self.cfg["request_timeout"] = 600
        return await one(args, item, server, Trial, revisions)

    def physical(jobs, result, path):
        observe(jobs, result, path)
        with (path / "physical.jsonl").open("x") as stream:
            for i, job in enumerate(jobs, 1):
                metrics = job.result() if job.done() and not job.cancelled() and not job.exception() else None
                print(json.dumps(dict(chunk=i, metrics=metrics), default=str), file=stream)

    @asynccontextmanager
    async def engine(args, sim):
        # All stations must complete the original 43,008 MiB pre-model check
        # before any one of them starts loading weights.
        write(out / "station.json", dict(pid=os.getpid(), ready=now(), sport=sport, mport=mport))
        if sys.stdin.readline().strip() != "load":
            raise RuntimeError("Missing model load signal")
        cmd = [VENV / "bin/python", "-IBu", SCRIPT, "--policy", out, str(sport), str(mport)]
        with (out / "policy.log").open("x") as log:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdin=asyncio.subprocess.PIPE, stdout=log, stderr=asyncio.subprocess.STDOUT,
                pass_fds=(fd,), cwd=RT)
            write(out / "pid.json", dict(pid=proc.pid))
            try:
                while not (out / "policy.json").exists():
                    if proc.returncode is not None:
                        raise RuntimeError(f"Policy startup failed in {out}")
                    await asyncio.sleep(.1)
                yield proc
            finally:
                proc.stdin.close()
                if await proc.wait():
                    raise RuntimeError(f"Policy exited {proc.returncode}, see {out}/policy.log")

    worker._startup, worker._one, worker._observe, worker._policy = setup, limited, physical, engine
    args = SimpleNamespace(station_port=sport, model_port=mport, max_trials=len(SEEDS)+1)
    assigned = {}

    def reserve():
        if not assigned:
            write(out / "ready.json", dict(ready=now()))
        line = sys.stdin.readline()
        if not line:
            return None
        seed = int(line)
        assert seed in SEEDS and seed not in assigned
        assigned[seed] = now()
        path = out / f"seed-{seed}"
        path.mkdir()
        return "v1", TASK, seed, path

    def complete(suite, task, seed, path, result):
        result.update(wall_s=now()-assigned[seed], started=assigned[seed], ended=now())
        write(path / "result.json", result)
        assert result["status"] == "complete" and result["task"] == TASK and result["seed"] == seed
        assert result["success_trace_complete"] and len(result["model_ms"]) == result["chunks"]
        assert result["policy_seed"] == 10000+seed and result["chunk_budget"] == BUDGET
        assert result["decode_options"] == DEFAULTS and result["image_quality"] == 85
        assert result["preset"] == "abc-sim" and result["sim_clock"] == "lockstep"
        assert result["camera_shapes"] == [[450, 600, 3]] * 3
        with (out / f"turns-{seed}.jsonl").open() as f:
            turns = [json.loads(line) for line in f]
        actions = [r["ids"] for r in turns if r["kind"] == "action"]
        assert len(actions) == result["chunks"] and all(len(x) == 5 for x in actions)
        assert sum(t["kind"] in ("text", "truncated") for t in turns) == result["reasoning_turns"]
        done = turns[-1]["kind"] == "done" and turns[-1]["ids"][-1] == 252173
        if result["termination_reason"] == "task_done":
            assert done and len(actions) < BUDGET
        else:
            assert result["termination_reason"] == "chunk_budget" and len(actions) == BUDGET and not done
        record = {k: result[k] for k in ("seed", "policy_seed", "chunks", "reasoning_turns", "wall_s",
                                          "elapsed_seconds", "termination_reason", "success", "ever_success",
                                          "started", "ended", "revisions")}
        record.update(emitted_done_252173=done, worker=out.name, turns=len(turns),
                      actions_sha256=hashlib.sha256(json.dumps(actions).encode()).hexdigest(),
                      turns_sha256=hashlib.sha256(json.dumps([t["ids"] for t in turns]).encode()).hexdigest())
        write(path / "complete.json", record)

    count = await worker.run_worker(args, reserve, complete)
    assert count == len(assigned)
    write(out / "exit.json", dict(count=count, seeds=list(assigned)))


def sample(out, children):
    mem, util = map(int, subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=10).strip().split(","))
    pids = [os.getpid()] + [p.pid for p in children.values()]
    pids.extend(read(d / "pid.json")["pid"] for d in children if (d / "pid.json").exists())
    pages = ticks = 0
    for pid in pids:
        proc = Path("/proc") / str(pid)
        try:
            pages += int((proc / "statm").read_text().split()[1])
            cpu = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            ticks += int(cpu[11]) + int(cpu[12])
        except FileNotFoundError:
            pass
    row = dict(t=now(), used_mib=mem, util_pct=util, rss_mib=pages*os.sysconf("SC_PAGE_SIZE")/(1 << 20),
               cpu_seconds=ticks/os.sysconf("SC_CLK_TCK"), disk_free=shutil.disk_usage(out).free)
    with (out / "resources.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    if mem >= 74 * 1024 or row["disk_free"] < 200 * GIB:
        raise RuntimeError(f"Resource stop {row}")
    return row


def cleanup(children):
    # Each child is a fresh session leader. Normally EOF alone closes both
    # the station and its private policy. Only handle this launch's groups.
    for child in children.values():
        try:
            child.stdin.close()
        except BrokenPipeError:
            pass
    for delay, sig in ((45, signal.SIGTERM), (8, signal.SIGKILL)):
        until = now() + delay
        while any(p.poll() is None for p in children.values()) and now() < until:
            time.sleep(.1)
        for p in children.values():
            if p.poll() is None:
                try:
                    if os.getpgid(p.pid) == p.pid:
                        os.killpg(p.pid, sig)
                except ProcessLookupError:
                    pass
    return {d.name: p.wait(timeout=15) for d,p in children.items()}


def benchmark(sha, n, fd):
    assert n in (1, 2, 3)
    assert subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip() == sha
    subprocess.run(["git", "-C", REPO, "diff", "--quiet", "HEAD", "--", "ora", "serving",
                    "research/ora_sim", "research/ora_baseline", str(SCRIPT)], check=True)
    directory = ROOT / f"workers-{n}-{time.time_ns()}"
    directory.mkdir()
    print("GROUP_DIR", directory, flush=True)
    sys.path.insert(0, str(REPO / "research/ora_baseline"))
    from verify import verify
    before_verify = now()
    verify()
    cold = now()
    children, records, samples = {}, [], []

    def check():
        for d,p in children.items():
            if p.poll() is not None:
                raise RuntimeError(f"Worker {d} exited {p.returncode}")
        if not samples or now() - samples[-1]["t"] >= 1:
            samples.append(sample(directory, children))

    def barrier(marker, seconds):
        deadline = now() + seconds
        while not all((d / marker).exists() for d in children):
            check()
            if now() > deadline:
                raise TimeoutError(f"Awaiting {marker}")
            time.sleep(.05)

    def send(d, msg):
        print(msg, file=children[d].stdin, flush=True)

    try:
        with ExitStack() as stack:
            sockets = [stack.enter_context(socket.socket()) for _ in range(2*n)]
            for sock in sockets:
                sock.bind(("127.0.0.1", 0))
            ports = [s.getsockname()[1] for s in sockets]
        for i in range(n):
            d = directory / f"worker-{i}"
            d.mkdir()
            cmd = [SIM / "station/bin/python", "-IBu", SCRIPT, "--station", d,
                   str(ports[2*i]), str(ports[2*i+1])]
            with (d / "station.log").open("x") as log:
                children[d] = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                    cwd=RT, text=True, start_new_session=True, pass_fds=(fd,))
        barrier("station.json", 300)
        for d in children:
            send(d, "load")
        barrier("ready.json", 900)
        initial = sample(directory, children)
        samples.append(initial)
        pending = list(SEEDS)
        active = {}
        start = now()
        print("ALL_READY", n, "startup_s", start-cold, flush=True)
        for d in children:
            active[d] = pending.pop(0)
            send(d, active[d])
        while active:
            check()
            for d,seed in list(active.items()):
                marker = d / f"seed-{seed}/complete.json"
                if not marker.exists():
                    continue
                r = read(marker)
                assert r["seed"] == seed and r["revisions"]["ora"] == sha
                records.append(r)
                print("COMPLETE", d.name, seed, r["chunks"], r["success"], r["wall_s"], flush=True)
                del active[d]
                if pending:
                    active[d] = pending.pop(0)
                    send(d, active[d])
            if active:
                time.sleep(.05)
        elapsed = now() - start
        final = sample(directory, children)
        samples.append(final)
    finally:
        codes = cleanup(children)
        write(directory / "exit.json", codes)
    total = now() - cold
    assert all(x == 0 for x in codes.values()) and sorted(r["seed"] for r in records) == list(SEEDS)
    assert sum(read(d/"exit.json")["count"] for d in children) == len(SEEDS)
    steady = [s for s in samples if s["t"] >= initial["t"]]
    per = elapsed / len(SEEDS)
    result = dict(
        sha=sha, workers=n, task=TASK, seeds=list(SEEDS), max_chunks=BUDGET, sampling=DEFAULTS,
        request_timeout=600, verified_s=cold-before_verify, startup_s=start-cold,
        timed_s=elapsed, cold_s=total, cold_with_verify_s=total+cold-before_verify,
        seconds_per_episode=per, cold_seconds_per_episode=total/len(SEEDS),
        projected_five_seconds_per_episode=per/5, projected_five_episodes_per_hour=18000/per,
        peak_gpu_mib=max(s["used_mib"] for s in samples), peak_rss_mib=max(s["rss_mib"] for s in samples),
        timed_mean_gpu_pct=statistics.mean(s["util_pct"] for s in steady),
        timed_peak_rss_mib=max(s["rss_mib"] for s in steady),
        timed_mean_cores=(final["cpu_seconds"]-initial["cpu_seconds"])/(final["t"]-initial["t"]),
        timed_samples=len(steady), free_bytes=shutil.disk_usage(directory).free,
        processes=codes, episodes=sorted(records, key=lambda r:r["seed"]))
    write(directory / "summary.json", result)
    print("GROUP_COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    lock_fd = check_lock()
    if sys.argv[1] in ("--station", "--policy"):
        dest, a, b = Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        prepare(dest)
        if sys.argv[1] == "--station":
            assert Path(sys.prefix).resolve() == SIM / "station"
            asyncio.run(station(dest, a, b, lock_fd))
        else:
            asyncio.run(policy(dest, a, b))
    else:
        assert Path(sys.prefix).resolve() == SIM / "station" and len(sys.argv) == 3
        benchmark(sys.argv[1], int(sys.argv[2]), lock_fd)
