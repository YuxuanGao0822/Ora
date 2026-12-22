"""Runtime boundaries and atomic receipts for the paired spatial bypass run."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P = RT/"followup-09-spatial-bypass-m1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REV = "88b958391af7f29bcbbd166727d104d45391b713"
SLOTS = [f"{g}{i}" for g in "3456" for i in range(3)]
sys.path.insert(0, str(ROOT))


def check(sha):
    assert __debug__ and sys.flags.isolated and os.geteuid() and Path.cwd() == RT
    assert ROOT == P/"src" and ROOT.resolve() == ROOT
    assert Path(sys.prefix).resolve() == RT/"followup-05-rl-native/venv-native"
    git = ["git", "--no-optional-locks", "-C", ROOT]
    assert subprocess.check_output(git+["rev-parse", "HEAD"], text=True).strip() == sha
    assert not subprocess.check_output(git+["status", "--porcelain"])
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["ORA_REPO"] == str(ROOT)
    room()


def room():
    if shutil.disk_usage(P).free < 200 << 30:
        raise RuntimeError("Disk reserve below 200 GiB")


def owned(path):
    assert path.is_relative_to(P) and path.resolve() == path
    return path


def write(path, data):
    room()
    owned(path)
    tmp = path.with_name(f".{path.name}-{os.getpid()}-{time.time_ns()}")
    with tmp.open("x") as f:
        json.dump(data, f, allow_nan=False, ensure_ascii=False)
    os.link(tmp, path)
    tmp.unlink()


def read(path):
    return json.loads(owned(path).read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_hash():
    manifest = json.loads((ROOT/"research/ora_baseline/model.json").read_bytes())
    assert manifest["model"] == "Amazon-FAR/Ora-BF16" and manifest["revision"] == REV
    files = {}
    for item in manifest["files"]:
        p = RT/"models/bf16-88b95839"/item["name"]
        assert p.resolve() == p and p.stat().st_size == item["size"]
        files[p.name] = digest(p)
        if "sha256" in item:
            assert files[p.name] == item["sha256"]
        else:
            assert hashlib.sha1(f"blob {item['size']}\0".encode()+p.read_bytes()).hexdigest() == item["blob"]
    assert "model.safetensors" in files and len(files)==12
    return dict(model=manifest["model"], revision=REV, files=files)


def get_fd():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu in ("1","3","4","5","6") and os.environ["MUJOCO_EGL_DEVICE_ID"] == gpu
    lock = RT/f"followup-01/job-{gpu}.lock"
    fd, = [int(p.name) for p in Path("/proc/self/fd").iterdir() if p.is_symlink() and p.readlink() == lock]
    assert os.get_inheritable(fd)
    with lock.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return fd
    raise RuntimeError("No run_card lock")


def prepare(path):
    for key in ("HOME","XDG_CACHE_HOME","TMPDIR","ABC_SIM_CACHE_DIR","YAMCTL_BUILD","HF_HOME",
                "TORCH_HOME","TRITON_CACHE_DIR","TORCHINDUCTOR_CACHE_DIR","CUDA_CACHE_PATH",
                "TORCH_EXTENSIONS_DIR","__GL_SHADER_DISK_CACHE_PATH","MPLCONFIGDIR",
                "MESA_SHADER_CACHE_DIR","NUMBA_CACHE_DIR","TORCH_COMPILE_DEBUG_DIR"):
        d = owned(path/"cache"/key.lower())
        d.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(d)
    os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_OFFLINE="1",
                      TORCHINDUCTOR_COMPILE_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    bg = Path("agent_ui_backgrounds/v2")
    dest = Path(os.environ["ABC_SIM_CACHE_DIR"])/bg
    if not dest.exists():
        shutil.copytree(RT/"sim-v1/cache"/bg, dest)
