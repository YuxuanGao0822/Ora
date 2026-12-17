"""Stage the pinned Ora station and policy sources outside the Git checkout.

Set ORA_REPO to the original checkout and ORA_RUNTIME to the data directory.
After setup.py source and assets.py, run this script with Linux Python 3.12
and -IB. Use --check for a read-only audit. Keep setup.py beside this file.

Before importing ora in a station worker, call root, rev = verify() and
prepend str(root) to sys.path. Update Suite(...).rev with rev before calling
check_revisions(), since the exported sources deliberately contain no .git.
Use ABC_SIM_CACHE_DIR=$ORA_RUNTIME/sim-v1/cache, ABC_MJB_CACHE=0 and ABC_PREFETCH=0.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from xml.etree import ElementTree


# Git tree IDs from amazon-far/Ora a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da.
# Research scripts can change on the fork without altering either source tree.
TREES = {
    "ora": "a54dd8b4a9e58b642a7cdc39f82ace095ffef1d0",
    "serving": "7ac9fa9d204226bce0e7dc36b27d820fbb49552c",
}
LINK = Path("ora/external/abc-rigor")
ABC = "254140d84269579b9fda112be17b36b846449931"
ABC_TREE = "8c7174fba2d673c5c1fa51b765ebb28752c1a528"


def _git(repo, *args):
    # No index refresh, lazy object downloads, global config or external Git directory.
    env = dict(PATH=os.environ["PATH"], GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0")
    return subprocess.check_output(
        ["git", "--no-optional-locks", "--no-replace-objects", "-C", repo, *args], env=env)


def _sources(repo):
    if Path(os.fsdecode(_git(repo, "rev-parse", "--show-toplevel")).strip()) != repo:
        raise ValueError("ORA_REPO must point to the root of the original Ora checkout")
    commit = _git(repo, "rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    for subtree, expected in TREES.items():
        if _git(repo, "rev-parse", f"{commit}:{subtree}").decode().strip() != expected:
            raise ValueError(f"Unexpected Git tree for {subtree} at {commit}")
    files = {}
    pin = None
    entries = _git(repo, "ls-tree", "-rz", "--full-tree", commit, "--", *TREES)
    for entry in entries.rstrip(b"\0").split(b"\0"):
        metadata, raw = entry.split(b"\t", 1)
        mode, kind, sha = metadata.decode().split()
        name = Path(os.fsdecode(raw))
        if name == LINK and (mode, kind) == ("160000", "commit"):
            pin = sha
            continue
        if (name.parts[0] not in TREES or ".." in name.parts or ".git" in name.parts
                or kind != "blob" or mode not in {"100644", "100755"}):
            raise ValueError(f"Unexpected Git entry {name}")
        files[name] = (sha, mode == "100755")
    if pin != ABC:
        raise ValueError(f"Expected the pinned abc-rigor submodule at {ABC}")
    return files, {"ora": commit, "abc_rigor_pinned": pin, "abc_rigor": ABC}


def _regular(path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Expected a regular file without symlinks at {path}")
    return path


def _check_abc(base):
    abc = base / "abc-rigor"
    assets = abc / "abc_sim/models/assets"
    if assets.resolve(strict=True) != assets or not assets.is_dir():
        raise ValueError(f"Invalid ABC simulator assets directory {assets}")
    # Reuse the archive verifier without calling its extraction or install actions.
    tree_id = runpy.run_path(str(Path(__file__).resolve().with_name("setup.py")))["tree_id"]
    if tree_id(abc, installed_assets=assets).hex() != ABC_TREE:
        raise ValueError("Installed abc-rigor sources differ from the pinned Git tree")
    manifest = json.loads(_regular(assets.parent / "assets_manifest.json").read_text())
    yam = next(p for p in manifest["packages"] if p["name"] == "i2rt_yam")
    marker = _regular(assets / ".abc_sim_asset_packages/i2rt_yam.sha256")
    if marker.read_text().strip() != yam["sha256"]:
        raise ValueError("i2rt_yam installation marker does not match the ABC manifest")
    # Station initialization loads the UI catalogue even for headless studio/white trials.
    _regular(base / "cache/agent_ui_backgrounds/v2/index.json")
    return abc


def _check_scenes(root, abc):
    models = root / "ora/sim/abc/tasks/reasoning_pnp/models"
    assets = abc / "abc_sim/models/assets"
    scenes = list(models.glob("*.xml"))
    if len(scenes) != 75:
        raise ValueError(f"Expected 75 reasoning scenes, found {len(scenes)}")
    required = set()
    for scene in scenes:
        xml = ElementTree.parse(scene)
        compiler = xml.find("compiler")
        meshes = (models / compiler.attrib["meshdir"]).resolve(strict=True)
        textures = (models / compiler.attrib["texturedir"]).resolve(strict=True)
        if meshes != assets or (textures != assets and not textures.is_relative_to(models / "textures")):
            raise ValueError(f"Incorrect relative asset directories in {scene}")
        for item in xml.findall(".//*[@file]"):
            directory = {"mesh": meshes, "texture": textures}[item.tag]
            required.add(directory / item.attrib["file"])
    for path in required:
        if not _regular(path).stat().st_size:
            raise ValueError(f"Empty scene resource {path}")
    cfg = json.loads((root / "ora/playground/suites/abc_crank.json").read_text())
    if cfg["abc_rigor"] != ABC or len(cfg["tasks"]) != 29 or cfg["seeds"] != list(range(20)):
        raise ValueError("Unexpected ABC Crank evaluation manifest")


def _validate(root, files, abc):
    if root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError(f"Unexpected station directory {root}")
    link = root / LINK
    if not link.is_symlink() or link.readlink() != abc:
        raise ValueError(f"Unexpected simulator source link {link}")
    # Path.rglob does not follow directory symlinks in Python 3.12.
    expected = set(files) | {LINK}
    expected.update(p for name in files for p in name.parents if p != Path("."))
    expected.add(LINK.parent)
    if {p.relative_to(root) for p in root.rglob("*")} != expected:
        raise ValueError(f"Unexpected or missing files in {root}. Existing layout left untouched.")
    for name, (sha, executable) in files.items():
        path = _regular(root / name)
        data = path.read_bytes()
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if actual != sha or bool(path.stat().st_mode & 0o111) != executable:
            raise ValueError(f"Git blob or mode mismatch for {path}")
    _check_scenes(root, abc)


def _layout(create):
    if sys.platform != "linux" or os.geteuid() == 0 or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use Linux Python 3.12 as a non-root user")
    repo = Path(os.environ.get("ORA_REPO") or Path(__file__).resolve().parents[2]).expanduser().resolve(strict=True)
    runtime = Path(os.environ.get("ORA_RUNTIME") or Path.cwd()).expanduser().resolve(strict=True)
    base = runtime / "sim-v1"
    if (runtime == Path("/") or runtime.is_relative_to(repo) or repo.is_relative_to(base)
            or base.is_symlink() or not base.is_dir()):
        raise ValueError("Set ORA_RUNTIME to a separate directory containing sim-v1/")
    root = base / "layout"
    files, revisions = _sources(repo)
    abc = _check_abc(base)
    if create and not os.path.lexists(root):
        # Only tracked regular files are copied. Verify the complete staged snapshot
        # against Git before claiming the destination. No hard links to the checkout.
        with tempfile.TemporaryDirectory(dir=base, prefix=".layout-") as temp:
            stage = Path(temp)
            for name, (_, executable) in files.items():
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as f:
                    f.write(_regular(repo / name).read_bytes())
                target.chmod(0o500 if executable else 0o400)
            (stage / LINK).parent.mkdir(parents=True, exist_ok=True)
            (stage / LINK).symlink_to(abc, target_is_directory=True)
            _validate(stage, files, abc)
            root.mkdir(mode=0o700)
            for subtree in TREES:
                (stage / subtree).rename(root / subtree)
    _validate(root, files, abc)
    return root, revisions


def verify():
    """Return the checked station import root and Suite revision fields without writing."""
    return _layout(create=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify an existing layout without writing")
    args = parser.parse_args()
    os.umask(0o077)
    root, revisions = _layout(create=not args.check)
    print(json.dumps({"station_root": str(root), "revisions": revisions, "reasoning_scenes": 75}))
