"""Create lockfile-verified ABC and BF16 policy environments under ORA_RUNTIME.

Run with Linux Python 3.12. Stage abc.tar.gz under sim-v1/ before the first
source check. Set ORA_REPO if running a copy outside the repository, and UV_BIN
if uv is not on PATH. Only the station and policy actions need uv.
"""
import argparse
import hashlib
from importlib.metadata import distributions
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib

root = Path(os.environ.get("ORA_RUNTIME") or Path.cwd()).expanduser().resolve(strict=True)
repo = Path(os.environ.get("ORA_REPO") or Path(__file__).resolve().parents[2]).expanduser().resolve(strict=True)
sim = root / "sim-v1"
rev = "254140d84269579b9fda112be17b36b846449931"
tree = "8c7174fba2d673c5c1fa51b765ebb28752c1a528"


def uv_environment():
    # Do not inherit other projects' pip/uv targets, user indexes or active environments.
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH") if k in os.environ}
    for name, subdir in (("UV_CACHE_DIR", "uv-cache"), ("HOME", "uv-home"), ("TMPDIR", "tmp")):
        path = sim / subdir
        if path.is_symlink():
            raise ValueError(f"Unsafe cache directory {path}")
        path.mkdir(exist_ok=True)
        env[name] = str(path)
    env["UV_PYTHON_DOWNLOADS"] = "never"
    return env


def oid(kind, data):
    return hashlib.sha1(kind + b" " + str(len(data)).encode() + b"\0" + data).digest()


def tree_id(directory, *, installed_assets=None):
    result = []
    for p in sorted(directory.iterdir(), key=lambda p: (p.name + ("/" if p.is_dir() else "")).encode()):
        # Only an installed checkout has this runtime-generated directory.
        # Verify every file in a fresh archive, including any unexpected assets.
        if p == installed_assets and not p.is_symlink() and p.is_dir():
            continue
        if p.is_symlink():
            mode, h = b"120000", oid(b"blob", os.readlink(p).encode())
        elif p.is_dir():
            mode, h = b"40000", tree_id(p, installed_assets=installed_assets)
        else:
            mode = b"100755" if p.stat().st_mode & 0o111 else b"100644"
            h = oid(b"blob", p.read_bytes())
        result.append(mode + b" " + p.name.encode() + b"\0" + h)
    return oid(b"tree", b"".join(result))


def source():
    pinned = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD:ora/external/abc-rigor"], text=True)
    if pinned.strip() != rev:
        raise ValueError(f"Expected abc-rigor revision {rev}")
    out = sim / "abc-rigor"
    if out.is_symlink():
        raise ValueError(f"Unexpected source symlink {out}")
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=sim) as d, tarfile.open(sim / "abc.tar.gz") as f:
            f.extractall(d, filter="data")
            folder = Path(d) / ("abc-rigor-" + rev)
            actual = tree_id(folder).hex()
            print("Git tree", actual, "expected", tree)
            if actual != tree:
                raise ValueError("abc-rigor archive tree mismatch")
            folder.rename(out)
    if tree_id(out, installed_assets=out / "abc_sim/models/assets").hex() != tree:
        raise ValueError("Installed abc-rigor source tree mismatch")


def install(kind):
    if kind not in {"station", "policy"}:
        raise ValueError(f"Unknown environment {kind}")
    uv = shutil.which(os.path.expanduser(os.environ.get("UV_BIN") or "uv"))
    if uv is None:
        raise FileNotFoundError("Set UV_BIN or put uv on PATH")
    uv = os.path.abspath(uv)
    packages = tomllib.loads((repo / "envs/abc-sim/uv.lock").read_text())["package"]
    venv = sim / kind
    site = venv / "lib/python3.12/site-packages"
    extra = root / "envs/ora-bf16/lib/python3.12/site-packages" if kind == "policy" else sim / "abc-rigor"
    if kind == "station":
        source()
    if not extra.is_dir() or extra.resolve() != extra:
        raise ValueError(f"Missing or indirect runtime dependency {extra}")
    pth = site / "ora_runtime.pth"
    lock = sim / (kind + ".txt")
    if any(path.is_symlink() for path in (venv, pth, lock)):
        raise ValueError(f"Symlink in {kind} environment or lock")
    if pth.exists() and pth.read_text().strip() != str(extra):
        raise ValueError(f"Existing {pth} points to another environment")
    if venv.exists() and not lock.is_file():
        raise FileExistsError(f"Missing matching requirements for existing environment {venv}")
    lines = []
    selected = {}
    for p in packages:
        name = p["name"]
        if name in {"abc-sim-eval", "abc-sim", "pytest", "pluggy", "iniconfig", "colorama"}:
            continue
        if kind == "policy" and name not in {"websockets", "msgpack", "scipy"}:
            continue
        version = p["version"]
        if "path" in p["source"]:
            spec = (repo / "envs/abc-sim" / p["source"]["path"]).resolve().as_uri()
        else:
            if p["source"]["registry"] != "https://pypi.org/simple":
                raise ValueError(f"Unexpected package source for {name}")
            spec = f"{name}=={version}"
        hashes = " ".join("--hash=" + w["hash"] for w in p["wheels"])
        if not hashes:
            raise ValueError(f"No wheel hashes for {name}")
        selected[name] = version
        lines.append(spec + " " + hashes)
    if not lock.exists():
        with lock.open("x") as f:
            f.write("\n".join(lines))
    if lock.read_text() != "\n".join(lines):
        raise ValueError(f"Installed requirements differ from {lock}")
    env = uv_environment()
    if not venv.exists():
        subprocess.run([uv, "--no-config", "venv", "--python", sys.executable, venv], cwd=sim, env=env, check=True)
    if not (venv / "pyvenv.cfg").is_file() or not (venv / "bin/python").is_file():
        raise ValueError(f"Expected a dedicated virtual environment at {venv}")
    if site.resolve() != site or (venv / "bin").resolve() != venv / "bin" or not site.is_dir():
        raise ValueError(f"Unsafe installation target {venv}")
    for idx in ("https://pypi.tuna.tsinghua.edu.cn/simple", "https://pypi.org/simple"):
        cmd = [uv, "--no-config", "pip", "install", "--python", venv / "bin/python", "--default-index", idx,
               "--require-hashes", "--no-deps", "--only-binary", ":all:", "-r", lock]
        if subprocess.run(cmd, cwd=sim, env=env).returncode == 0:
            break
    else:
        raise RuntimeError("No verified wheel set installed")
    versions = {d.name.lower().replace("_", "-"): d.version for d in distributions(path=[str(site)])}
    if not all(versions.get(n) == v for n, v in selected.items()):
        raise ValueError(f"Installed {kind} package versions differ from lock")
    print("verified", kind, len(selected), "versions")
    if not pth.exists():
        with pth.open("x") as f:
            f.write(str(extra) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", nargs="+", choices=["source", "station", "policy"])
    args = parser.parse_args()
    if sys.platform != "linux" or os.geteuid() == 0 or sys.version_info[:2] != (3, 12):
        parser.error("Use Linux Python 3.12 as a non-root user")
    if not (repo / "envs/abc-sim/uv.lock").is_file():
        parser.error("Set ORA_REPO to the Ora repository root")
    if root == repo or root == Path("/") or not sim.is_dir() or sim.is_symlink():
        parser.error("Set ORA_RUNTIME to a separate runtime containing sim-v1/")
    os.umask(0o077)
    for action in args.actions:
        if action == "source":
            source()
        else:
            install(action)


if __name__ == "__main__":
    main()
