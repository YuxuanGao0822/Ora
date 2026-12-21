"""Gate 0 fallback. From ora-runtime, run through followup-01/run_card.py 1
with the absolute station Python -IBu, this file and the expected checkout SHA.
One complete seed, no warmup episode, no policy update.
"""
import asyncio
from contextlib import asynccontextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

RUNTIME = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
ROOT = RUNTIME / "followup-04-rl-pilot"
SIM = RUNTIME / "sim-v1"
SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[3]
TASK = "reasoning_pnp_d_knapsack"
GIB = 1 << 30


def save(path, obj):
    with path.open("x") as f:
        print(json.dumps(obj, allow_nan=False, ensure_ascii=False), file=f)


def check_lock():
    assert __debug__ and os.geteuid() and Path.cwd() == RUNTIME
    assert REPO.is_relative_to(ROOT) and ROOT.resolve() == ROOT
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"
    assert shutil.disk_usage(ROOT).free >= 200 * GIB
    lock = RUNTIME / "followup-01/job-1.lock"
    fd, = [int(p.name) for p in Path("/proc/self/fd").iterdir() if p.is_symlink() and p.readlink() == lock]
    assert os.get_inheritable(fd)
    with lock.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return fd
        raise RuntimeError("No exclusive lock")


def private_cache(out):
    paths = {
        "HOME": "home", "XDG_CACHE_HOME": "xdg", "TMPDIR": "tmp",
        "ABC_SIM_CACHE_DIR": "abc", "YAMCTL_BUILD": "yamctl", "HF_HOME": "hf",
        "TORCH_HOME": "torch", "TRITON_CACHE_DIR": "triton", "TORCHINDUCTOR_CACHE_DIR": "inductor",
        "TORCH_EXTENSIONS_DIR": "ext", "CUDA_CACHE_PATH": "cuda", "__GL_SHADER_DISK_CACHE_PATH": "gl",
        "TORCH_COMPILE_DEBUG_DIR": "debug", "MPLCONFIGDIR": "mpl",
    }
    for key, folder in paths.items():
        path = out / "cache" / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(ORA_RUNTIME=str(RUNTIME), ORA_REPO=str(REPO), TORCHINDUCTOR_COMPILE_THREADS="1",
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", ABC_MJB_CACHE="0", ABC_PREFETCH="0")
    sys.path.insert(0, str(REPO / "research/ora_sim"))


def policy(out):
    import torch
    from torch._dynamo import lookup_backend
    import transformers
    # The original service sets sim-v1/policy-cache just before its imports.
    # Keep all cache locations private even while those modules initialize.
    update = os.environ.update

    def isolated(*args, **kw):
        for key in ("XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            if kw.get(key, "").startswith(str(SIM / "policy-cache")):
                kw[key] = os.environ[key]
        update(*args, **kw)

    with patch.object(os.environ, "update", isolated):
        import serve
    from hf_session import HFSession
    assert Path(serve.__file__).resolve() == REPO / "research/ora_sim/serve.py"
    assert Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).is_relative_to(out)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 0)
    assert not torch._dynamo.config.suppress_errors
    loader, generate = serve.load_model, HFSession._generate
    counters = dict(torch=torch.__version__, transformers=transformers.__version__,
                    scope="decoder MLP, batch=1 sequence=1 only", backend="inductor",
                    graphs=0, real_compiled_calls=0, real_eager_mlp_calls=0, turns=0, actions=0)
    inductor = lookup_backend("inductor")

    def backend(graph, inputs):
        fn = inductor(graph, inputs)
        counters["graphs"] += 1
        return fn

    def load(checkpoint, limit):
        model = loader(checkpoint, limit)
        mlps = [m for n, m in model.named_modules()
                if n.endswith(".mlp") and hasattr(m, "gate_proj") and hasattr(m, "down_proj")]
        assert len(mlps) == 32 and len({type(m) for m in mlps}) == 1
        raw = type(mlps[0]).forward
        compiled = torch.compile(raw, backend=backend, fullgraph=True, dynamic=False)

        def dispatch(module, x):
            if x.ndim == 3 and x.shape[:2] == (1, 1):
                y = compiled(module, x)
                counters["real_compiled_calls"] += 1
                return y
            counters["real_eager_mlp_calls"] += 1
            return raw(module, x)

        # Warm only the pure fixed-shape function, not a simulator or policy turn.
        # A dedicated generator leaves the policy RNG unchanged.
        torch.cuda.synchronize()
        t = time.monotonic()
        with torch.inference_mode():
            width = mlps[0].gate_proj.in_features
            x = torch.randn((1, 1, width), device="cuda", dtype=torch.bfloat16,
                            generator=torch.Generator(device="cuda").manual_seed(11))
            diffs = []
            for m in mlps:
                m.forward = dispatch.__get__(m, type(m))
                ref, y = raw(m, x), m(x)
                diff = (y.float() - ref.float()).abs().max().item()
                assert math.isfinite(diff)
                diffs.append(diff)
        torch.cuda.synchronize()
        assert counters["graphs"] and counters["real_compiled_calls"] == 32
        counters.update(warm_seconds=time.monotonic() - t, warm_graphs=counters["graphs"],
                        warm_max_abs_diff=max(diffs), real_compiled_calls=0)
        save(out / "warm.json", counters)
        print("INDUCTOR_READY", counters, flush=True)
        return model

    def trace(session, *args, **kwargs):
        start = time.monotonic()
        kind, ids, fired = generate(session, *args, **kwargs)
        counters["turns"] += 1
        counters["actions"] += int(kind == "action")
        print(json.dumps(dict(turn=session.turn, kind=kind, ids=ids, guarded=fired,
                              resident=session.resident_tokens, seconds=time.monotonic()-start,
                              calls=counters["real_compiled_calls"], graphs=counters["graphs"])), file=turns)
        return kind, ids, fired

    serve.load_model, HFSession._generate = load, trace
    with (out / "turns.jsonl").open("x", buffering=1) as turns:
        try:
            serve.main()
        finally:
            counters.update(allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                            reserved_peak_bytes=torch.cuda.max_memory_reserved())
            save(out / "compile.json", counters)


async def benchmark(out, fd, sha):
    import worker
    from verify import verify
    verify()
    assert subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip() == sha
    subprocess.run(["git", "-C", REPO, "diff", "--quiet", "HEAD", "--", "ora", "serving",
                    "research/ora_sim", str(SCRIPT)], check=True)
    bg = Path("agent_ui_backgrounds/v2")
    shutil.copytree(SIM / "cache" / bg, Path(os.environ["ABC_SIM_CACHE_DIR"]) / bg)
    start, times, peak = time.monotonic(), {}, dict(gpu_mib=0, rss_mib=0)
    startup, observe = worker._startup, worker._observe
    row = {}
    policy_pid = None

    def setup(args):
        result = startup(args)  # layout verification is read-only
        os.environ["ABC_SIM_CACHE_DIR"] = str(out / "cache/abc")
        os.chdir(out)
        return result

    def record(jobs, data, path):
        observe(jobs, data, path)
        with (path / "physical.jsonl").open("x") as stream:
            for i, job in enumerate(jobs, 1):
                m = job.result() if job.done() and not job.cancelled() and not job.exception() else None
                print(json.dumps(dict(chunk=i, metrics=m), default=str), file=stream)

    def sample():
        gpu, util = map(int, subprocess.check_output([
            "nvidia-smi", "-i", "1", "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits"], text=True, timeout=10).strip().split(","))
        pages, ticks = 0, 0
        for pid in (os.getpid(), policy_pid):
            if pid:
                try:
                    proc = Path("/proc") / str(pid)
                    pages += int((proc / "statm").read_text().split()[1])
                    cpu = (proc / "stat").read_text().rsplit(")", 1)[1].split()
                    ticks += int(cpu[11]) + int(cpu[12])
                except FileNotFoundError:
                    pass
        rss = pages * os.sysconf("SC_PAGE_SIZE") / (1 << 20)
        peak.update(gpu_mib=max(peak["gpu_mib"], gpu), rss_mib=max(peak["rss_mib"], rss))
        return dict(seconds=time.monotonic()-start, gpu_mib=gpu, gpu_pct=util,
                    rss_mib=rss, live_process_cpu_seconds=ticks/os.sysconf("SC_CLK_TCK"))

    async def monitor():
        with (out / "resources.jsonl").open("x", buffering=1) as log:
            while True:
                print(json.dumps(await asyncio.to_thread(sample)), file=log)
                await asyncio.sleep(2)

    @asynccontextmanager
    async def engine(args, sim):
        nonlocal policy_pid
        cmd = [sim / "policy/bin/python", "-IBu", SCRIPT, "--policy", out,
               "--episodes", "1", "--port", str(args.model_port), "--station-port", str(args.station_port),
               "--memory-gib", "40", "--exit-on-stdin-eof"]
        with (out / "policy.log").open("x") as log:
            proc = await asyncio.create_subprocess_exec(*cmd, stdin=asyncio.subprocess.PIPE,
                stdout=log, stderr=asyncio.subprocess.STDOUT, pass_fds=(fd,), cwd=RUNTIME)
            policy_pid = proc.pid
            try:
                for _ in range(480):
                    if proc.returncode is not None:
                        raise RuntimeError("Policy startup failed, inspect policy.log")
                    if f"OMNI_READY 127.0.0.1 {args.model_port} " in (out / "policy.log").read_text(errors="replace"):
                        break
                    await asyncio.sleep(1)
                else:
                    raise TimeoutError("HF policy readiness")
                times["startup_s"] = time.monotonic() - start
                yield proc
            finally:
                proc.stdin.close()
                code = await proc.wait()
                if code:
                    raise RuntimeError(f"HF exit {code}, inspect policy.log")

    worker._startup, worker._policy, worker._observe = setup, engine, record
    with socket.socket() as a, socket.socket() as b:
        a.bind(("127.0.0.1", 0))
        b.bind(("127.0.0.1", 0))
        args = SimpleNamespace(station_port=a.getsockname()[1], model_port=b.getsockname()[1], max_trials=1)
    trial = out / "trial"
    trial.mkdir()

    def reserve():
        times["trial_start_s"] = time.monotonic() - start
        return "v1", TASK, 0, trial

    def complete(suite, task, seed, path, result):
        times["trial_wall_s"] = time.monotonic() - start - times["trial_start_s"]
        row.update(result)
        save(out / "result.json", row)

    sampler = asyncio.create_task(monitor())
    try:
        count = await worker.run_worker(args, reserve, complete)
    finally:
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)
        times.update(cold_wall_s=time.monotonic()-start, disk_free_bytes=shutil.disk_usage(ROOT).free)
        save(out / "timing.json", times)
    stats = json.loads((out / "compile.json").read_text())
    assert count == 1 and row["status"] == "complete" and row["chunks"] == stats["actions"] > 0
    assert row["policy_seed"] == 10000 and row["chunk_budget"] == 1152 and row["revisions"]["ora"] == sha
    assert stats["real_compiled_calls"] > 0 and stats["graphs"] > 0 and peak["gpu_mib"] > 0
    summary = {k: row[k] for k in ("task", "seed", "success", "ever_success", "termination_reason",
                                    "elapsed_seconds", "reasoning_turns", "chunks", "decode_options")}
    summary.update(sha=sha, peak_sampled=peak, compile=stats, **times)
    save(out / "summary.json", summary)
    print("HF_FALLBACK_DONE", json.dumps(summary))


if __name__ == "__main__":
    os.umask(0o077)
    lock_fd = check_lock()
    if sys.argv[1] == "--policy":
        dest = Path(sys.argv[2])
        assert dest.parent == ROOT and dest.resolve() == dest and dest.name.startswith("hf-")
        del sys.argv[1:3]
        private_cache(dest)
        os.chdir(dest)
        policy(dest)
    else:
        assert len(sys.argv) == 2 and Path(sys.prefix).resolve() == SIM / "station"
        dest = ROOT / f"hf-{time.time_ns()}"
        dest.mkdir()
        print("HF_FALLBACK_DIR", dest)
        private_cache(dest)
        sys.path.insert(0, str(REPO / "research/ora_baseline"))
        asyncio.run(benchmark(dest, lock_fd, sys.argv[1]))
