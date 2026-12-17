"""Run the official ABC suite one trial at a time on a worker's selected GPU.

The caller owns task reservations, durable JSON results, retries and reporting.
Use the station Python interpreter. Do not import Ora or trial before run_worker.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
HOST = "127.0.0.1"
FIRST_TASK = "put_plastic_bottles_in_bin"
SUITES = {"abc_crank", "v1", "games_v4", "puzzles_v1"}


def _startup(args):
    if sys.platform != "linux" or os.geteuid() == 0 or not __debug__:
        raise RuntimeError("Use Linux station Python as a regular user with checks enabled")
    root = Path(os.environ.get("ORA_RUNTIME") or Path.cwd()).resolve(strict=True)
    sim = root / "sim-v1"
    if root != Path.cwd() or Path(sys.prefix).resolve() != sim / "station":
        raise RuntimeError("Use the station virtual environment in ORA_RUNTIME")
    if any(name == "ora" or name.startswith("ora.") for name in sys.modules):
        raise RuntimeError("Start the worker before importing Ora")
    ports = (args.station_port, args.model_port)
    if args.max_trials < 1 or len(set(ports)) != 2 or not all(1024 <= p <= 65535 for p in ports):
        raise ValueError("Specify a positive trial limit and two distinct nonprivileged ports")
    for port in ports:
        with socket.socket() as probe:
            probe.bind((HOST, port))
    os.umask(0o077)
    os.environ.update(MUJOCO_GL="egl", ABC_PREFETCH="0", ABC_MJB_CACHE="0",
                      ABC_SIM_CACHE_DIR=str(sim / "cache"), HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.path.insert(0, str(HERE))
    from layout import verify

    station_root, revisions = verify()
    sys.path.insert(0, str(station_root))
    return sim, station_root, revisions


def _gpu(min_free):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if not gpu.isdecimal() or os.environ["MUJOCO_EGL_DEVICE_ID"] != gpu:
        raise RuntimeError("Expected one selected GPU, shared by policy and EGL")
    data = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    free, util = map(int, data.strip().split(","))
    print("GPU", gpu, "free MiB", free, "utilization", util, flush=True)
    if free < min_free:
        raise RuntimeError(f"Insufficient free memory on GPU {gpu}")


@asynccontextmanager
async def _policy(args, sim):
    """Only this child receives the private input pipe. EOF closes its server."""
    cmd = [sim / "policy/bin/python", "-IBu", HERE / "serve.py", "--episodes", str(args.max_trials),
           "--port", str(args.model_port), "--station-port", str(args.station_port),
           "--idle-timeout", "150", "--memory-gib", "32", "--exit-on-stdin-eof"]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        limit=1 << 20,
    )
    ready = asyncio.get_running_loop().create_future()

    async def log():
        async for raw in proc.stdout:
            line = raw.decode(errors="replace").rstrip()
            print("policy", line, flush=True)
            if not ready.done() and line.startswith(f"OMNI_READY {HOST} {args.model_port} "):
                ready.set_result(True)
        if not ready.done():
            ready.set_result(False)

    reader = asyncio.create_task(log())
    try:
        if not await asyncio.wait_for(ready, 210):
            raise RuntimeError("Private policy service exited during startup")
        yield proc
    finally:
        proc.stdin.close()
        code = await asyncio.wait_for(proc.wait(), 180)
        await reader
        if code:
            raise RuntimeError(f"Private policy service exited with status {code}")


def _observe(jobs, row, path):
    """Read the existing physics completion futures, never request extra frames."""
    hits = []
    valid = 0
    with (path / "chunk_success.jsonl").open("x") as stream:
        for i, future in enumerate(jobs, 1):
            metrics = None
            if future.done() and not future.cancelled() and not future.exception():
                metrics = future.result()
            success = None
            if metrics is not None and "success" in metrics and not metrics.get("skipped"):
                success = bool(metrics["success"])
                valid += 1
                if success:
                    hits.append(i)
            stream.write(json.dumps({"chunk": i, "success": success}) + "\n")
    final = row.get("scene_success", row["success"]) if "chunks" in row else None
    observed = len(jobs) == valid == row.get("chunks")
    ever = True if hits else (False if observed else None)
    row.update(first_success_chunk=hits[0] if hits else None, last_success_chunk=hits[-1] if hits else None,
               success_chunks=len(hits), observed_chunks=valid, success_trace_complete=observed,
               ever_success=ever, final_success=final,
               lost_success=bool(ever and not final) if ever is not None and final is not None else None)


async def _one(args, item, server, suite_cls, revisions):
    suite, task, seed, path = item
    if suite not in SUITES or path.is_symlink() or not path.is_dir() or any(path.iterdir()):
        raise ValueError("Expected a built-in suite and an empty, private trial directory")
    runner = suite_cls(SimpleNamespace(out=path, suite=suite, record=None, num_chunks=None))
    runner.rev.update(revisions)
    runner.check_revisions()
    if task not in runner.cfg["tasks"] or seed not in runner.cfg["seeds"] or Path(task).name != task:
        raise ValueError(f"Unexpected {suite} task or seed {task} {seed}")
    (path / task).mkdir()
    server.jobs = []
    print("ABC_BEGIN", suite, task, seed, path, flush=True)
    try:
        try:
            row = await asyncio.wait_for(
                runner.trial(args.station_port, args.model_port, task, seed), runner.cfg["trial_timeout_seconds"]
            )
        except Exception as exc:
            traceback.print_exc(file=sys.stdout)
            row = dict(task=task, seed=seed, status="error", success=False, error=f"{type(exc).__name__}: {exc}"[:500])
        # The station receives a normal disconnect at the end of each Suite.trial.
        # Wait for that handler to finish before resetting the same EGL context.
        await asyncio.wait_for(server.disconnected.wait(), 30)
        row.update(station=args.station_port, model=args.model_port, backend="Transformers BF16 SDPA",
                   suite=suite, chunk_budget=runner.budget(task), gpu=int(os.environ["CUDA_VISIBLE_DEVICES"]),
                   smoke=False)
        _observe(server.jobs, row, path)
        return row
    finally:
        server.jobs = None


async def run_worker(args, reserve, complete):
    """Run up to max_trials synchronous reservations, returning their count.

    reserve() returns (suite_name, task, seed, trial_dir: Path) or None.
    complete(suite_name, task, seed, trial_dir, row) should commit each result.
    """
    sim, station_root, revisions = _startup(args)
    import abc_sim
    import websockets
    from ora.playground import station_server as station
    from ora.playground.suite import Suite
    from ora.sim.abc.assets import missing_for_scene

    if Path(station.__file__).resolve() != (station_root / "ora/playground/station_server.py").resolve():
        raise RuntimeError("Station is not running the verified source")
    if Path(abc_sim.__file__).resolve().parents[1] != sim / "abc-rigor" or missing_for_scene("put_bottles"):
        raise RuntimeError("Missing or mismatched ABC runtime")

    class ObservedStation(station.StationServer):
        jobs = None

        async def _run(self, fn, *values, **kwargs):
            # Capture handles in submission order, not the asynchronous order of replies.
            jobs = self.jobs
            value = await super()._run(fn, *values, **kwargs)
            if jobs is not None and fn == self.adapter.submit:
                jobs.append(value.done)
            return value

        async def handle(self, ws):
            if self.jobs is None or not self.disconnected.is_set() or ws.remote_address[0] != HOST:
                await ws.close(1008, "Private ABC station")
                return
            self.disconnected.clear()
            try:
                await super().handle(ws)
            finally:
                self.disconnected.set()

    count = 0
    opts = SimpleNamespace(task=FIRST_TASK, seed=0, variant="abc_crank", view=False,
                           preset="abc-sim", sim_clock="lockstep", view_port=None)
    _gpu(43008)
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(1, thread_name_prefix="physics") as physics:
        adapter = await loop.run_in_executor(physics, station.load_adapter, "abc_da", opts)
        server = ObservedStation(adapter, 10.0, 1.0, physics, None)
        server.disconnected = asyncio.Event()
        server.disconnected.set()
        try:
            await loop.run_in_executor(physics, server._hello)
            print("STATION_READY", args.station_port, FIRST_TASK, flush=True)
            async with websockets.serve(server.handle, HOST, args.station_port, max_size=None,
                                        compression=None, ping_timeout=120, origins=[None]):
                _gpu(43008)
                async with _policy(args, sim) as proc:
                    while count < args.max_trials:
                        if proc.returncode is not None:
                            raise RuntimeError("Private policy service unavailable")
                        _gpu(10240)
                        item = reserve()
                        if item is None:
                            break
                        try:
                            row = await _one(args, item, server, Suite, revisions)
                        except Exception as exc:
                            traceback.print_exc(file=sys.stdout)
                            row = dict(suite=item[0], task=item[1], seed=item[2], status="error",
                                       success=False, error=f"{type(exc).__name__}: {exc}"[:500])
                        complete(*item, row)
                        count += 1
                        print("ABC_END", *item[:3], row["status"], row.get("chunks"), row["success"], flush=True)
                        del item, row
        finally:
            await loop.run_in_executor(physics, adapter.close)
            for pool in (server.display_pool, server.view_pool, server.preview_pool,
                         server.view_jpeg_pool, adapter.cam, getattr(adapter, "post", None)):
                if pool is not None:
                    pool.shutdown(wait=True)
    return count
