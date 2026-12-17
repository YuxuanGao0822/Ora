"""Select a GPU from an explicit allow-list and run the image benchmarks offline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
TASKS = json.loads((HERE / "sources.json").read_text())


def select(gpus, shared):
    samples = {}
    for i in range(7):
        out = subprocess.check_output([
            "nvidia-smi", "-i", gpus, "--query-gpu=index,uuid,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits"], text=True)
        for row in out.splitlines():
            idx, uuid, mib, util = map(str.strip, row.split(","))
            assert idx in gpus.split(",")
            samples.setdefault((idx, uuid), []).append((int(mib)/1024, int(util)))
        if i < 6:
            time.sleep(1)
    candidates = []
    for (idx, uuid), rows in samples.items():
        free = min(m for m, _ in rows)
        mean_util = sum(u for _, u in rows)/len(rows)
        peak = max(u for _, u in rows)
        drop = rows[0][0] - rows[-1][0]
        print("GPU", idx, "min free GiB", round(free, 2), "mean busy", round(mean_util, 1), flush=True)
        min_free, max_util = (25, 25) if shared else (36, 55)
        if len(rows) == 7 and free >= min_free and mean_util < max_util and drop < 1.0:
            candidates.append((free - 0.52*mean_util - 0.05*peak - max(drop, 0), idx, uuid))
    if not candidates:
        raise SystemExit("No permitted GPU with sufficient headroom")
    _, index, uid = max(candidates)
    return index, uid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, help="Comma-separated physical GPU indices")
    parser.add_argument("--shared", action="store_true", help="Use a capped allocator on a low-utilization GPU")
    parser.add_argument("tasks", nargs="+", choices=sorted(TASKS))
    args = parser.parse_args()
    assert __debug__ and sys.platform == "linux" and os.geteuid() != 0
    assert all(i.isdecimal() for i in args.gpus.split(","))
    root = Path.cwd()
    prefix = root / "envs/ora-bf16"
    if Path(sys.prefix).resolve() != prefix.resolve():
        raise SystemExit("Use the dedicated BF16 interpreter from its runtime directory")
    if not (root / "bin/mcq_extract.py").is_file() or not (root / "data/erqa.parquet").is_file():
        raise SystemExit("Prepare the pinned MCQ extractor and ERQA regression input first")
    sys.path.insert(0, str(HERE))
    from verify import verify
    verify()
    gpu, uid = select(args.gpus, args.shared)
    env = dict(PATH=f"{prefix}/bin:/usr/bin:/bin", LANG="C.UTF-8", HOME=str(root / "home"),
               TMPDIR=str(root / "tmp"), XDG_CACHE_HOME=str(root / "home/.cache"),
               ORA_PHYSICAL_GPU=gpu, CUDA_VISIBLE_DEVICES=uid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.shared:
        env.update(ORA_SHARED="1", PYTORCH_ALLOC_CONF="expandable_segments:True")
    for var in ("ORA_REPO", "ORA_RESULTS", "HF_ENDPOINT"):
        if var in os.environ:
            env[var] = os.environ[var]
    os.execve(sys.executable, [sys.executable, "-IBu", str(HERE / "run.py"), *args.tasks], env)
