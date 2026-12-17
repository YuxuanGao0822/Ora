"""One headless ABC trial with the Ora preset. No real hardware support."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import websockets

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("ORA_REPO", HERE.parents[1])).resolve(strict=True)
ROOT = Path(os.environ.get("ORA_RUNTIME", Path.cwd())).resolve(strict=True)
SIM = ROOT / "sim-v1"
TASK = "put_plastic_bottles_in_bin"
ABC = "254140d84269579b9fda112be17b36b846449931"
assert __debug__ and not os.geteuid() == 0 and sys.platform == "linux"
assert Path(sys.prefix).resolve() == SIM / "station" and ROOT == Path.cwd()
sys.path.insert(0, str(REPO))
os.environ.update(MUJOCO_GL="egl", ABC_PREFETCH="0", ABC_MJB_CACHE="0",
                  ABC_SIM_CACHE_DIR=str(SIM / "cache"), ORA_REPO=str(REPO),
                  HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
from ora.playground import station_server as station
from ora.playground.suite import Suite
from ora.sim.abc.assets import missing_for_scene
import abc_sim


def check_gpu():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu.isdecimal() and os.environ["MUJOCO_EGL_DEVICE_ID"] == gpu
    row = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True)
    free, util = map(int, row.strip().split(","))
    print("GPU", gpu, "free MiB", free, "utilization", util)
    if free < 43008:
        raise RuntimeError("Insufficient headroom for a second model and EGL")


async def trial(args, out):
    check_gpu()
    assert not missing_for_scene("put_bottles")
    assert Path(abc_sim.__file__).resolve().parents[1] == SIM / "abc-rigor"
    opts = SimpleNamespace(out=out, suite="abc_crank", num_chunks=args.num_chunks, record=None)
    runner = Suite(opts)
    assert runner.rev["abc_rigor_pinned"] == runner.cfg["abc_rigor"] == ABC
    # The sibling source tarball was verified against the pinned Git tree by setup.py.
    runner.rev["abc_rigor"] = ABC
    runner.tasks, runner.seeds = [TASK], [0]
    runner.check_revisions()
    port = args.station_port
    for p in (port, args.model_port):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", p))
    opts = SimpleNamespace(task=TASK, seed=0, variant="abc_crank", view=False,
                           preset="abc-sim", sim_clock="lockstep", view_port=None)
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(1, thread_name_prefix="physics") as physics:
        adapter = await loop.run_in_executor(physics, station.load_adapter, "abc_da", opts)
        try:
            server = station.StationServer(adapter, 10.0, 1.0, physics, None)
            await loop.run_in_executor(physics, server._hello)
            print("STATION_READY", port, TASK, flush=True)
            if args.station_only:
                return
            async with websockets.serve(server.handle, "127.0.0.1", port, max_size=None,
                                        compression=None, ping_timeout=120):
                check_gpu()
                log = out / "policy.log"
                cmd = [SIM / "policy/bin/python", "-IBu", HERE / "serve.py", "--episodes", "1",
                       "--port", str(args.model_port), "--station-port", str(port),
                       "--idle-timeout", "150", "--memory-gib", "32"]
                with log.open("x") as stream:
                    worker = await asyncio.create_subprocess_exec(*cmd, stdout=stream, stderr=stream)
                    for _ in range(180):
                        if worker.returncode is not None:
                            raise RuntimeError(f"Policy exited at startup. See {log}")
                        if "OMNI_READY" in log.read_text(errors="replace"):
                            break
                        await asyncio.sleep(1)
                    else:
                        raise TimeoutError(f"No ready message. See {log}")
                    (out / TASK).mkdir()
                    row = await asyncio.wait_for(runner.trial(port, args.model_port, TASK, 0),
                                                 timeout=runner.cfg["trial_timeout_seconds"])
                    row.update(station=port, model=args.model_port, backend="Transformers BF16 SDPA",
                               chunk_budget=runner.budget(TASK), smoke=bool(args.num_chunks))
                    with (out / TASK / "seed-000.json").open("x") as result:
                        json.dump(row, result, indent=2)
                    print("Trial ended", row["status"], row["chunks"], row.get("termination_reason"),
                          "success", row["success"], flush=True)
                    if not args.num_chunks:
                        runner.report()
                    code = await asyncio.wait_for(worker.wait(), timeout=180)
                    if code or row["status"] != "complete" or row["chunks"] < 1:
                        raise RuntimeError(f"Invalid rollout or policy error. See {log}")
        finally:
            await loop.run_in_executor(physics, adapter.close)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-port", type=int, default=18393)
    parser.add_argument("--station-port", type=int, default=8893)
    parser.add_argument("--station-only", action="store_true")
    parser.add_argument("--num-chunks", type=int, choices=range(1, 9))
    args = parser.parse_args()
    assert 1024 <= args.model_port <= 65535 and 1024 <= args.station_port <= 65535
    assert args.model_port != args.station_port
    out = Path(tempfile.mkdtemp(prefix="bottle-test-" if args.num_chunks or args.station_only
                               else "bottle-full-", dir=ROOT / "results"))
    print(out, flush=True)
    asyncio.run(trial(args, out))
