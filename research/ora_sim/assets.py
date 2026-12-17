"""Prepare assets for an Ora headless ABC station.

Use ORA_RUNTIME/sim-v1/station/bin/python -B. ORA_RUNTIME defaults to the
working directory. Set ORA_REPO if the script is outside the checkout.
Use the same ABC_SIM_CACHE_DIR (default sim-v1/cache) when starting the station.
Default: bottles only. --suite abc_crank covers all 29 ABC tasks. --suite all also
checks the 75 reasoning tasks. --plan shows the incremental sizes without writing.
--source reads local tarballs only. --check verifies installed files offline.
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
TASK_SPECS = "27b600899d5e7559f4de6eac4108536e3c4bdbad26a446c43054fade21914d30"
BOTTLE = ("i2rt_yam", "task_water_bottles")
# Union for abc_crank.json -> abc_sim/task_specs.py -> ora/sim/abc/assets.py.
# In-hand objects ship inside task_inhand_transfer, as used by the pinned
# abc_sim/randomization/assets/inhand.py. The separate RoboCasa packs are unused.
ABC_CRANK = BOTTLE + (
    "mug", "tray", "task_mug_flip", "task_dishrack", "brush_flat", "dustpan",
    "garbage_can", "paper_ball", "mug_tree", "task_mug_tree", "task_put_relative",
    "task_grab_clutter", "task_bins", "task_inhand_transfer", "task_multi_drawer_search",
    "blocks", "cup_stacking", "task_nuts_bolts", "chess", "task_chess", "task_conveyor_pick",
)
# amazon-far/Ora a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da
ABC_SUITE = "08de4c054c89a37824eff55b11f71c76d9ecca00806b7d7fb5cd79b073a0c680"
ASSET_MAP = "79d4b1c2fbb368740ed2098a70dafb086a4c0f61a469630ed29ac1ecc5ded6ab"
REASONING_SUITES = "01742be337ca4ae190e4fab01e092a62e73d889925e92b5ba79b47e80b2375ee"
REASONING_MODELS = "d7bf1e9e71e7598017a8bc736711e6d63c7e08f1cd027a2d6885e510a31ac88f"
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


def select_packages(suite, ora, models, packages):
    if suite != "bottle":
        verify(ora / "playground/suites/abc_crank.json", ABC_SUITE)
        verify(ora / "sim/abc/assets.py", ASSET_MAP)
        verify(models.parent / "task_specs.py", TASK_SPECS)
    if suite == "all":
        # Reasoning XMLs use the same arm meshes and their own git-tracked textures.
        # The station launcher supplies the submodule-relative path at runtime.
        root = ora / "sim/abc/tasks/reasoning_pnp"
        verify(root / "suites.py", REASONING_SUITES)
        files = {k: v for k, v in inventory(root / "models").items() if k.endswith((".xml", ".png"))}
        checksum = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        if checksum != REASONING_MODELS:
            raise ValueError("Reasoning scenes or textures differ from the pinned checkout")
        print(f"Verified 75 scene XMLs and 185 textures sha256={checksum}", flush=True)

    selected = []
    for name in BOTTLE if suite == "bottle" else ABC_CRANK:
        pkg = packages[name]
        # This allowlist excludes assets_robocasa, which extracts outside models/assets.
        archive = ("task_conveyor_pick_v2" if name == "task_conveyor_pick" else name) + ".tar.gz"
        if (
            pkg["extract_dir"] != "abc_sim/models/assets"
            or pkg["contains"] != [name]
            or pkg["archive"] != archive
            or pkg["uri"] != f"https://abc-data.timehorizons.org/sim_assets/{archive}"
        ):
            raise ValueError(f"Unexpected manifest layout for {name}")
        selected.append(pkg)
    return selected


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


def unpack(pkg, archive, stage, installed):
    """Check installed files directly against the archive, staging only missing packages."""
    name = pkg["name"]
    if archive.stat().st_size != pkg["size_bytes"]:
        raise ValueError(f"Incorrect archive length for {name}")
    verify(archive, pkg["sha256"])
    existing = inventory(installed) if installed.exists() else None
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
            with tar.extractfile(member) as src:
                if existing is None:
                    dest = stage / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("xb") as out:
                        shutil.copyfileobj(src, out)
                    total += dest.stat().st_size
                else:
                    relative = path.relative_to(name).as_posix()
                    if existing.pop(relative, None) != hashlib.file_digest(src, "sha256").hexdigest():
                        raise FileExistsError(f"Installed package differs at {path}. Left untouched.")
                    total += member.size
            count += 1
    if existing:
        raise FileExistsError(f"Unexpected files in {installed}. Left untouched.")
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
    parser.add_argument("--suite", choices=("bottle", "abc_crank", "all"), default="bottle")
    parser.add_argument("--source", type=Path, help="Local ABC archive directory, offline only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Print required storage and pending downloads without writes")
    mode.add_argument("--check", action="store_true", help="Compare installed assets to cached or local archives")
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
    selected = select_packages(args.suite, ora, models, packages)
    generator = ora / "playground/stations/backgrounds.py"
    verify(generator, GENERATOR)
    for file, expected in CAMERAS.items():
        verify(ora / "sim/abc/models" / file, expected)

    cache = Path(os.environ.get("ABC_SIM_CACHE_DIR") or base / "cache").expanduser().absolute()
    assets = models / "assets"
    archives = base / "archives"
    markers = assets / ".abc_sim_asset_packages"
    for path in (cache, assets, archives, markers):
        if path.resolve() != path or not path.is_relative_to(base):
            raise ValueError(f"Expected a path under {base}, got {path}")
    jobs = []
    download_bytes = unpack_bytes = new_files = 0
    for pkg in selected:
        name = pkg["name"]
        target = assets / name
        marker = markers / f"{name}.sha256"
        archive = archives / pkg["archive"]
        # A local mirror can contain just the new packages, alongside the prior cache.
        if args.source and not archive.exists():
            archive = args.source / pkg["archive"]
        if any(path.is_symlink() for path in (target, marker, archive)):
            raise ValueError(f"Refusing symbolic link in package {name}")
        if marker.exists() and (not marker.is_file() or marker.read_text().strip() != pkg["sha256"]):
            raise FileExistsError(f"Conflicting marker {marker}. Left untouched.")
        installed = target.exists()
        fetch = not archive.exists()
        if fetch:
            if args.source or args.check:
                raise FileNotFoundError(archive)
            download_bytes += pkg["size_bytes"]
        if not installed:
            if args.check:
                raise FileNotFoundError(target)
            unpack_bytes += pkg["unpacked_size_bytes"]
            new_files += pkg["file_count"]
        jobs.append((pkg, archive, target, marker, installed, fetch))
        if args.plan:
            print(pkg["archive"], "fetch" if fetch else "cached", "verify" if installed else "unpack",
                  pkg["size_bytes"], pkg["unpacked_size_bytes"], pkg["sha256"])
    print(f"ABC_SIM_CACHE_DIR={cache} ABC assets={assets}", flush=True)
    print(f"{args.suite} packages={len(jobs)} pending downloads={download_bytes} B "
          f"new files={new_files} unpacked={unpack_bytes} B", flush=True)
    if args.plan:
        return
    if shutil.disk_usage(base).free < download_bytes + unpack_bytes + new_files * 4096 + (16 << 20):
        raise OSError(f"Insufficient free space under {base}")

    with tempfile.TemporaryDirectory(prefix=".abc-assets-", dir=base) as temp:
        stage = Path(temp)
        bg = backgrounds(generator, stage)
        plan = [(bg, cache / bg.relative_to(stage))]
        # Verify existing packages before new installs. Cache each complete verified
        # download for retries, then publish the extracted directories as one plan.
        for pkg, archive, target, marker, installed, fetch in sorted(jobs, key=lambda job: (not job[4], job[5])):
            if fetch:
                staged = stage / pkg["archive"]
                print(f"Fetching {pkg['uri']}", flush=True)
                download(pkg, staged)
            unpack(pkg, staged if fetch else archive, stage, target)
            if fetch:
                publish([(staged, archive)], base, args.check)
            if not installed:
                plan.append((stage / pkg["name"], target))
            staged_marker = stage / marker.name
            staged_marker.write_text(pkg["sha256"] + "\n")
            plan.append((staged_marker, marker))
        publish(plan, base, args.check)
    print(f"Assets verified for {args.suite} ({len(jobs)} packages).", flush=True)


if __name__ == "__main__":
    main()
