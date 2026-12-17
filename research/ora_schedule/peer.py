"""Measure a second independent, unmodified ABC rollout on a dedicated GPU.

Requires the first worker to own the same queue and to be the only compute job
on this card. The default is one scored trial. Both workers use the same job
locks, source hashes, trial budgets and durable completion protocol.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SIM = Path(__file__).resolve().parents[1] / "ora_sim"
sys.path.insert(0, str(SIM))
from suite_queue import Queue, ROOT, available_lock
from worker import run_worker


def inspect_gpu(args):
    gpu = str(args.gpu)
    owner = Path("/proc") / str(args.primary_pid)
    assert owner.stat().st_uid == os.geteuid()
    lock = args.out / f"gpu-{gpu}.lock"
    held = False
    for f in (owner / "fd").iterdir():
        try:
            if os.readlink(f) == str(lock):
                info = (owner / "fdinfo" / f.name).read_text()
                held = any(line.startswith("lock:") and f"WRITE {args.primary_pid} " in line
                           for line in info.splitlines())
                break
        except FileNotFoundError:
            continue
    if not held:
        raise RuntimeError("The specified worker does not own this queue on this GPU")

    def smi(*params):
        return subprocess.check_output(["nvidia-smi", *params], text=True, timeout=10)

    mem, util = map(int, smi("-i", gpu, "--query-gpu=memory.free,utilization.gpu",
                             "--format=csv,noheader,nounits").strip().split(","))
    print("GPU", gpu, "free MiB", mem, "utilization", util, flush=True)
    if mem < 53248:
        raise RuntimeError("Insufficient headroom for an independent policy and EGL")
    pid = int(smi("-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits").strip())
    policy = Path("/proc") / str(pid)
    assert policy.stat().st_uid == os.geteuid()
    assert int((policy / "stat").read_text().rsplit(")", 1)[1].split()[1]) == args.primary_pid
    assert (policy / "cwd").resolve() == ROOT
    for line in smi("pmon", "-c", "1", "-i", gpu).splitlines():
        fields = line.split()
        if not fields or fields[0] != gpu:
            continue
        if fields[2] == "G" and fields[-1] == "Xorg":
            continue
        if int(fields[1]) not in {args.primary_pid, pid}:
            raise RuntimeError("Unrelated graphics or compute process found")
    return pid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--primary-pid", required=True, type=int)
    parser.add_argument("--max-trials", type=int, default=1)
    args = parser.parse_args()
    assert __debug__ and sys.platform == "linux" and os.geteuid() != 0
    args.out = args.out.resolve(strict=True)
    assert ROOT == Path.cwd() and args.out.is_relative_to(ROOT / "results")
    assert 0 <= args.gpu < 128 and 0 < args.max_trials <= 2080 and args.primary_pid > 1
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == str(args.gpu)
    assert os.environ.get("YAMCTL_BUILD")
    args.station_port = 10180 + args.gpu
    args.model_port = 20480 + args.gpu
    plan = json.loads((args.out / "plan.json").read_text())
    for name, digest in plan["hashes"].items():
        assert hashlib.sha256((SIM / name).read_bytes()).hexdigest() == digest
    slot = available_lock(args.out / f"gpu-{args.gpu}-peer.lock")
    if not slot:
        raise SystemExit("This GPU already has a second worker")
    primary = inspect_gpu(args)
    for i in range(4):
        time.sleep(1)
        assert primary == inspect_gpu(args)
    queue = Queue(args, plan)
    asyncio.run(run_worker(args, queue.reserve, queue.complete))
    if queue.errors:
        raise SystemExit("Worker ended with infrastructure errors")


if __name__ == "__main__":
    main()
