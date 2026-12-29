"""Build the standalone ABC clock_v2 overlay on Amax with station Python.

    python -Bu -m research.lifelong_memory.clock_v2.build

Run subsequent commands outside the repository, with the printed layout
first on PYTHONPATH. A checkout in sys.path[0] could otherwise mask it.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STATION = "ora/playground/stations/abc_da.py"
C_SRC = "ora/robot/yamctl.c"
WRAPPER = "ora/robot/yamctl.py"
BASELINE = {
    STATION: "aee0b20e3568bca235a6558441b80a61c8b68b53a19be84684b6f122593dc300",
    C_SRC: "dc911880b347a9ba814f563462f89b9544999ae98c6e3ce2ef63f61688234e63",
    WRAPPER: "43d09dd4e40267ecac2d4f402c333fa8f9e091028bc6f9dff0567eea9ab7b8a4",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source(src):
    for name, expected in BASELINE.items():
        if digest(src / name) != expected:
            raise RuntimeError(f"Unrecognized sim-v1 input {name}")


def build():
    runtime = Path(os.environ["ORA_RUNTIME"]).resolve(strict=True)
    src = runtime / "sim-v1/layout"
    verify_source(src)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    inputs = ("build.py", "station.py", "tick_player.c", "tick_player.py")
    for name in inputs:
        committed = subprocess.check_output(["git", "show", f"HEAD:{(HERE / name).relative_to(REPO)}"], cwd=REPO)
        if committed != (HERE / name).read_bytes():
            raise RuntimeError(f"Commit and sync {name} before building")

    parent = runtime / "sim-v2-clock"
    if parent.is_symlink() or parent.resolve() == src.resolve():
        raise RuntimeError("Expected an independent sim-v2-clock directory")
    parent.mkdir(mode=0o700, exist_ok=True)
    target = parent / revision
    if target.is_symlink() or target.exists():
        raise FileExistsError(f"Build already exists, refusing replacement: {target}")
    work = Path(tempfile.mkdtemp(dir=parent, prefix=".build-"))
    layout = work / "layout"
    # A regular copy (no hard links) with a private .so cache. abc-rigor is
    # the original external data/package link, never a build destination.
    shutil.copytree(src, layout, symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".yamctl_build"))
    for name in BASELINE:
        path = layout / name
        if path.resolve() != path or path.samefile(src / name):
            raise RuntimeError(f"Build destination aliases another tree: {name}")
    verify_source(layout)
    (work / "revision").write_text(revision + "\n")
    (layout / STATION).rename((layout / STATION).with_name("_native_abc_da.py"))
    shutil.copyfile(HERE / "station.py", layout / STATION)
    for name, extra in [(C_SRC, "tick_player.c"), (WRAPPER, "tick_player.py")]:
        path = layout / name
        path.chmod(0o600)
        text = path.read_text()
        if name == WRAPPER:
            # No loader fallback to a shared v1/pre-existing user cache,
            # even if the calling shell has YAMCTL_BUILD set for sim-v1.
            text = text.replace("env = os.environ.get('YAMCTL_BUILD')",
                                "env = str(_SRC.resolve().parents[3] / 'yamctl')")
        path.write_text(text + "\n\n" + (HERE / extra).read_text() + "\n")

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(map(str, [layout, runtime / "sim-v1/abc-rigor", REPO])),
               YAMCTL_BUILD=str(work / "yamctl"))
    # The existing C build flags and struct guards apply to both ABIs.
    subprocess.run([sys.executable, "-B", "-c",
                    "from ora.robot.yamctl import _tick_api; _tick_api()"],
                   cwd=work, env=env, check=True)
    lib, = (work / "yamctl").glob("yamctl_*.so")
    manifest = {
        "clock_version": "clock_v2", "simulator_revision": revision,
        "source_sha256": BASELINE,
        "extension_sha256": {name: digest(HERE / name) for name in inputs},
        "installed_sha256": {name: digest(layout / name) for name in BASELINE},
        "library": str(lib.relative_to(work)), "library_sha256": digest(lib),
        "compiler": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
        "layout": str(target / "layout"),
    }
    verify_source(src)
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    work.rename(target)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
