"""Shared constants, file-locking and atomic receipt utilities for followup-10-agentic-probe."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P = RT / "followup-10-agentic-probe"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REV = "88b958391af7f29bcbbd166727d104d45391b713"
GPUS = ("1", "3", "4", "5", "6")
BUDGET = 1152
MAX_FOLDS = 2

TASKS = (
    "reasoning_pnp_d_knapsack",
    "reasoning_pnp_c_balance_two_totals",
    "reasoning_pnp_e_fix_sequence_error",
    "reasoning_pnp_f_two_towers",
)
ARMS = ("base", "no_done", "fold", "fold_tool")
SEEDS = tuple(range(10))

sys.path.insert(0, str(ROOT))


def check(sha: str) -> None:
    assert __debug__ and sys.flags.isolated and os.geteuid() and Path.cwd() == RT
    assert ROOT == P / "src" and ROOT.resolve() == ROOT
    assert Path(sys.prefix).resolve() == RT / "followup-05-rl-native/venv-native"
    git = ["git", "--no-optional-locks", "-C", str(ROOT)]
    assert subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() == sha
    assert not subprocess.check_output(git + ["status", "--porcelain"])
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["ORA_REPO"] == str(ROOT)


def owned(path: Path) -> Path:
    path = Path(path)
    assert path.is_relative_to(P) and path.resolve() == path
    return path


def write(path: Path, data: object) -> None:
    path = owned(path)
    tmp = path.with_name(f".{path.name}-{os.getpid()}-{time.time_ns()}")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, ensure_ascii=False)
    os.link(tmp, path)
    tmp.unlink()


def read(path: Path) -> dict:
    return json.loads(owned(path).read_bytes())


def digest(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_fd() -> int:
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu in GPUS and os.environ["MUJOCO_EGL_DEVICE_ID"] == gpu
    lock = RT / f"followup-01/job-{gpu}.lock"
    fd, = [
        int(p.name)
        for p in Path("/proc/self/fd").iterdir()
        if p.is_symlink() and p.readlink() == lock
    ]
    assert os.get_inheritable(fd)
    with lock.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return fd
    raise RuntimeError("No run_card lock")


def prepare(path: Path) -> None:
    for key in (
        "HOME", "XDG_CACHE_HOME", "TMPDIR", "ABC_SIM_CACHE_DIR", "YAMCTL_BUILD",
        "HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
        "CUDA_CACHE_PATH", "TORCH_EXTENSIONS_DIR", "__GL_SHADER_DISK_CACHE_PATH",
        "MPLCONFIGDIR", "MESA_SHADER_CACHE_DIR", "NUMBA_CACHE_DIR",
    ):
        d = owned(path / "cache" / key.lower())
        d.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(d)
    os.environ.update(
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TRANSFORMERS_OFFLINE="1",
        TORCHINDUCTOR_COMPILE_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    bg = Path("agent_ui_backgrounds/v2")
    dest = Path(os.environ["ABC_SIM_CACHE_DIR"]) / bg
    if not dest.exists():
        shutil.copytree(RT / "sim-v1/cache" / bg, dest)
