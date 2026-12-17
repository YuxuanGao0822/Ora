"""Prepare only put_plastic_bottles_in_bin for Ora's headless ABC station.

Use ORA_RUNTIME/sim-v1/station/bin/python -B. ORA_RUNTIME defaults to the
working directory. Set ORA_REPO if the script is outside the checkout.
Use the same ABC_SIM_CACHE_DIR (default sim-v1/cache) when starting the station.
--source accepts a directory of the two official tarballs. --check never downloads.
"""

import argparse
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

# Tonghe-Zhang/abc-rigor 254140d84269579b9fda112be17b36b846449931
MANIFEST = "54138e2ffc6d72fad0a14fde292385c9c4c0cf62fd5933fd24421fbdda7910db"
SCENE = "ab33480aff2ff0581233c6e499bae93b97cace59dcac3ed7dfd4321102b9f2a9"
PACKAGES = ("i2rt_yam", "task_water_bottles")
# amazon-far/Ora a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da
GENERATOR = "b2bcb87a091f0832cc5e56c999994b0fc5a177dd243d0d2710c2204aba1a00c7"
CAMERAS = {
    "cameras/realsense_d405/component.xml": "4089fe64e780992e464382a8ccc6e8107fbb4e07ecde1b62e7e6f0273c477840",
    "cameras/realsense_d405/d405_face.obj": "e5788e07be8450b31e8e16462f8286dd363e60f2a45b8ec1c4c20c62e63a43a8",
    "cameras/realsense_d405/d405_face.png": "32b96503dc95201a543d80c5d98b451139db8a2c5b019e6460a6851a9095dd07",
    "cameras/realsense_d405/d405_front.stl": "bcbc637ffd1e41fdeb61f384c0c986f7e2a405e02896887fc653c291e6f3f74c",
    "cameras/realsense_d405/d405_rear.stl": "4b18ab8c72a7d0429f0fc5a8c5381c266cba28b8f7f0de0a9c568d79c54b7987",
    "stations/i2rt/d405_top_mount.stl": "e7867b0c3066abe5083d24d504123f59de106ad8a32be80b884d9bea25afa3be",
    "stations/i2rt/d405_wrist_linear_4310_mount.stl": (
        "d46a5f010180f70db37525efb97d05aeda9dd0d9fa3dbf3d13dc18537ce9f8ff"
    ),
    "stations/i2rt/linear_d405.xml": "9d398a8bcc65269b63d0f589b8dc939c81a9228b692f0b4f3cb90801e4731a45",
}


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch at {path}")


def inventory(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a directory at {root}")
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_dir():
            files[path.relative_to(root).as_posix()] = digest(path)
    return files


def download(pkg, path):
    # The upstream archive server expects the same user agent as abc-rigor/prepare.py.
    # Ignore curl's user config. Read no HF tokens, AWS credentials or netrc files.
    subprocess.run(
        [
            "curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
            "--user-agent", "abc-prepare/1.0", "--retry", "3", "--connect-timeout", "12",
            "--max-time", "360", "--max-filesize", str(pkg["size_bytes"]),
            "--output", str(path), pkg["uri"],
        ],
        check=True,
    )


def unpack(pkg, archive, stage):
    name = pkg["name"]
    if archive.stat().st_size != pkg["size_bytes"]:
        raise ValueError(f"Incorrect archive length for {name}")
    verify(archive, pkg["sha256"])
    count = total = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            path = Path(member.name)
            if member.isdir() and not path.parts:
                continue
            if not path.parts or path.parts[0] != name or ".." in path.parts:
                raise ValueError(f"Unexpected archive member {path}")
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported asset type for {path}")
            dest = stage / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
            count += 1
            total += dest.stat().st_size
    if (count, total) != (pkg["file_count"], pkg["unpacked_size_bytes"]):
        raise ValueError(f"Unpacked file count or size mismatch for {name}: {count}, {total}")
    print(f"{name} {count} files {total} B archive sha256={pkg['sha256']}", flush=True)


def backgrounds(generator, stage):
    # The evaluation cell is studio/white. The station constructor first opens the
    # procedural UI catalogue, so prepare that small package in a clean directory.
    os.environ["ABC_SIM_CACHE_DIR"] = str(stage)
    bg = runpy.run_path(str(generator))
    root = bg["ensure_package"]()
    bg["catalog"](root)
    files = inventory(root)
    if len(files) != 25 or "index.json" not in files:
        raise ValueError("Incomplete Ora background catalogue")
    checksum = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    print(f"Generated Ora backgrounds from {GENERATOR} catalogue sha256={checksum}", flush=True)
    return root


def publish(plan, base, check):
    """Preflight all paths before adding files. Never replace a destination."""
    missing = []
    for src, dest in plan:
        if dest.resolve() != dest or not dest.is_relative_to(base):
            raise ValueError(f"Unsafe destination {dest}")
        if dest.exists():
            describe = inventory if src.is_dir() else digest
            if describe(src) != describe(dest):
                raise FileExistsError(f"Existing content differs at {dest}. Left untouched.")
        elif check:
            raise FileNotFoundError(dest)
        else:
            missing.append((src, dest))
    for src, dest in missing:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            dest.mkdir()
            for path in src.rglob("*"):
                if path.is_file():
                    target = dest / path.relative_to(src)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.link(path, target)
        else:
            os.link(src, dest)
        print(f"Added {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local ABC archive directory, offline only")
    parser.add_argument("--check", action="store_true", help="Compare installed assets to cached or local archives")
    repo_default = os.environ.get("ORA_REPO") or Path(__file__).resolve().parents[2]
    parser.add_argument("--ora-root", type=Path, default=Path(repo_default))
    args = parser.parse_args()
    if sys.platform != "linux" or os.geteuid() == 0 or sys.version_info[:2] != (3, 12):
        parser.error("Use Linux Python 3.12 as a non-root user")
    os.umask(0o077)
    sys.dont_write_bytecode = True
    runtime = Path(os.environ.get("ORA_RUNTIME") or Path.cwd()).expanduser().resolve(strict=True)
    repo = args.ora_root.expanduser().resolve(strict=True)
    base = runtime / "sim-v1"
    if runtime == repo or runtime == Path("/") or not base.is_dir() or base.is_symlink():
        parser.error("Set ORA_RUNTIME to a separate runtime containing sim-v1/")
    if Path(sys.prefix).resolve() != base / "station" or sys.prefix == sys.base_prefix:
        parser.error(f"Use the station virtual environment at {base / 'station'}")
    models = base / "abc-rigor/abc_sim/models"
    if models.resolve() != models or not models.is_dir():
        parser.error("Verify the simulator source with setup.py source first")
    manifest = models / "assets_manifest.json"
    verify(manifest, MANIFEST)
    verify(models / "yam_put_bottles_scene.xml", SCENE)
    packages = {p["name"]: p for p in json.loads(manifest.read_text())["packages"]}
    ora = repo / "ora"
    generator = ora / "playground/stations/backgrounds.py"
    verify(generator, GENERATOR)
    for file, expected in CAMERAS.items():
        verify(ora / "sim/abc/models" / file, expected)

    cache = Path(os.environ.get("ABC_SIM_CACHE_DIR") or base / "cache").expanduser().absolute()
    assets = models / "assets"
    archives = base / "archives"
    for path in (cache, assets, archives):
        if path.resolve() != path or not path.is_relative_to(base):
            raise ValueError(f"Expected a path under {base}, got {path}")
    required = sum(packages[n]["size_bytes"] + packages[n]["unpacked_size_bytes"] for n in PACKAGES)
    if shutil.disk_usage(base).free < required + (16 << 20):
        raise OSError(f"Insufficient temporary space under {base}")
    print(f"ABC_SIM_CACHE_DIR={cache} ABC assets={assets}", flush=True)

    with tempfile.TemporaryDirectory(prefix=".bottle-assets-", dir=base) as temp:
        stage = Path(temp)
        bg = backgrounds(generator, stage)
        plan = [(bg, cache / bg.relative_to(stage))]
        for name in PACKAGES:
            pkg = packages[name]
            archive = (args.source or archives) / pkg["archive"]
            if not archive.exists() and not args.source and not args.check:
                staged = stage / pkg["archive"]
                print(f"Fetching {pkg['uri']}", flush=True)
                download(pkg, staged)
                plan.append((staged, archive))
                archive = staged
            unpack(pkg, archive, stage)
            plan.append((stage / name, assets / name))
            marker = stage / (name + ".sha256")
            marker.write_text(pkg["sha256"] + "\n")
            plan.append((marker, assets / ".abc_sim_asset_packages" / marker.name))
        publish(plan, base, args.check)
    print("Assets verified for put_plastic_bottles_in_bin, abc_crank, seed 0.", flush=True)


if __name__ == "__main__":
    main()
