"""Post-run checks on actual paired trajectories. This module never loads the policy."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from .evaluate_fresh_ora import BUDGETS, CONDITIONS, SEEDS, read_commits


def read(path):
    return json.loads(path.read_bytes())


def verify_episode(attempt, reference):
    oracle = attempt / "oracle"
    for file in ("first.npz", "oracle/initial.npz"):
        with np.load(reference / file) as a, np.load(attempt / file) as b:
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k], strict=True)
    c = read(oracle / "contacts.json")
    orig = read(reference / "oracle/contacts.json")
    for key in ("geoms", "body_mass", "body_inertia", "body_ipos", "dt", "integrator", "cone"):
        if orig[key] != c[key]:
            raise ValueError(f"Unequal reset models at {attempt}: {key}")
    fingers, bottles = set(c["fingers"]), set(sum(c["bottles"], []))
    counts = dict(target=0, table=0, bin=0, other=0)
    first = []
    for p in c["pairs"]:
        a, b = p["geom"]
        if a in bottles:
            a, b = b, a
        target = a in fingers and b in bottles
        expected = p["native"].copy()
        if target:
            first.append(p["first_tick"])
            if c["friction"] is not None:
                expected[:2] = [c["friction"]] * 2
        if p["effective"] != expected or target != p["targeted"]:
            raise ValueError(f"Unexpected contact at {attempt}: {p}")
        group = "other"
        if target:
            group = "target"
        elif b in bottles:
            geom = c["geoms"][a]
            if geom["name"] == "table_plane":
                group = "table"
            elif geom["body"] == "bin_container":
                group = "bin"
        counts[group] += p["count"]
    if counts["target"] != c["target_contacts"] or c["changed_contacts"] != (0 if c["friction"] is None else counts["target"]):
        raise ValueError(f"Changed contact count at {attempt}")
    session = read(attempt / "session.json")
    if not (session["start"]["fresh"] and session["close"]["released"]
            and session["prompt"] == read(reference / "session.json")["prompt"]):
        raise ValueError(f"Policy initialization at {attempt}")
    with np.load(oracle / "execution.npz") as e:
        n = len(e["time_s"])
        if not (c["ticks"] == n == len(e["qpos"]) - 1 == len(e["measured"]) == len(e["hold"])):
            raise ValueError(f"Tick alignment at {attempt}")
    return dict(ticks=n, first_target_tick=min(first, default=None), **counts, changed=c["changed_contacts"])


def prefix(left, right):
    def commands(path):
        with (path / "commands.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                yield tuple(row[k] for k in ("route", "route_id", "token_ids", "actions", "ik", "observation_tick"))

    common = 0
    for a, b in zip(commands(left), commands(right)):
        if a != b:
            break
        common += 1
    with np.load(left / "oracle/execution.npz") as a, np.load(right / "oracle/execution.npz") as b:
        x, y = a["qpos"], b["qpos"]
        n = min(len(x), len(y))
        diff = np.flatnonzero(np.any(x[:n] != y[:n], axis=1))
    return common, int(diff[0]) if diff.size else None


def audit(root):
    episodes, _ = read_commits(root)
    paths = {k: root / v["attempt"] for k, v in episodes.items()}
    contacts, comparisons = [], []
    for seed in SEEDS:
        reference = paths[seed, "P0", 128]
        for budget in BUDGETS:
            for condition in CONDITIONS:
                key = seed, condition, budget
                path = paths[key]
                commit = read(path.parent / "commit.json")
                row = commit["summary"]
                c = verify_episode(path, reference)
                if (commit["external"] or row["policy_seed"] != 0 or row["friction"] != (None if condition == "P0" else .15)
                        or row["post_step_success"] != row["success"] or row["post_step_in_bin"] != row["in_bin"]):
                    raise ValueError(f"Review evaluation conditions at {path}")
                contacts.append(dict(seed=seed, condition=condition, budget=budget, **c))
                for contrast, base in (("physics", (seed, "P0", budget)), ("budget", (seed, condition, 128))):
                    if base == key:
                        continue
                    common, tick = prefix(paths[base], path)
                    chunks = read(path / "oracle/chunks.json")
                    comparisons.append(dict(seed=seed, contrast=contrast, condition=condition, budget=budget,
                                            common_chunks=common, compared=min(episodes[base]["chunks"], row["chunks"]),
                                            first_qpos_difference=tick, first_target_tick=c["first_target_tick"],
                                            in_bin_at_128=chunks[127]["in_bin"] if len(chunks) >= 128 else None,
                                            final_in_bin=row["in_bin"]))
    for name, rows in (("contacts", contacts), ("prefixes", comparisons)):
        with (root / f"evaluation/{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    print(f"Verified {len(contacts)} episodes and computed {len(comparisons)} paired prefixes")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
