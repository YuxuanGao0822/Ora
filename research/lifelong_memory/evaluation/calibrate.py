"""Match actual physical interventions and outcomes before releasing development trials."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from ..data.context import opening
from ..data.experience_recorder import record
from ..environments.physics_randomization import TASK


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def attempts(root):
    for path in sorted(root.glob("B*/**/commit.json")):
        journal = json.loads(path.read_text())
        yield journal["summary"], path.parent / journal["attempt"]


def physical(summary, directory):
    oracle = directory / "oracle"
    info = json.loads((oracle / "contacts.json").read_bytes())
    profile = summary["profile"]
    for i, obj in enumerate(info["properties"]):
        shift = np.asarray(obj["com_after"]) - obj["com_before"]
        np.testing.assert_allclose(shift, profile.get("offset", 0.) * np.asarray(info["axes"][i]), atol=1e-6)
        np.testing.assert_allclose(obj["mass_after"], profile.get("mass", obj["mass_before"]))
        ids = obj["bodies"]
        np.testing.assert_allclose(np.array(info["body_inertia"])[ids], np.array(obj["inertia_before"])
                                   * obj["mass_after"] / obj["mass_before"], atol=1e-11)
    for p in info["pairs"]:
        actual = p["native"].copy()
        if profile and p["targeted"]:
            actual[:3] = [profile["slide"], profile["slide"], profile["torsion"]]
        np.testing.assert_allclose(actual, p["effective"], atol=1e-9)
    report = json.loads((oracle / "physical.json").read_text())
    bottles = report["bottles"]
    not_placed = [b for b in bottles if not b["final_placement"]]
    grips = [e for e in report["events"] if e["kind"] == "grasp"]
    # A non-opening loss requires observed bilateral load ending before the tape ends.
    # Exclude brief taps, censored endpoints and placements that were later recovered.
    unresolved = {b["name"] for b in not_placed}
    classifications = defaultdict(set)
    for e in report["events"]:
        classifications[e["name"], e["arm"], e["grasp_tick"]].add(e["kind"])
    lost = {name for (name, _, _), kinds in classifications.items() if name in unresolved
            and ("drop" in kinds or "slip" in kinds or
                 ("grasp" in kinds and not kinds.intersection({"release", "censored"})))}
    strong = any(b["drop"] or b["slip"] for b in not_placed)
    return dict(objects=len(bottles), placed=summary["in_bin"], grasps=len(grips),
                target_contacts=info["target_contacts"], torsion_contacts=info["torsion_capable_contacts"],
                changed_contacts=info["changed_contacts"], other_contacts=info["non_target_contacts"],
                loss_unplaced=len(lost), slip_or_drop_unplaced=int(strong),
                **{k: sum(b[k] for b in bottles) for k in ("stable_lift", "slip", "drop", "release", "censored")},
                uncontacted=sum(b["contact_s"] == 0 for b in not_placed))


def inspect(root, enrich=False, reference=None):
    if reference is None:
        reference = {}
    results, samples = [], []
    for s, d in attempts(root):
        k = (s["task"], s["seed"], s["appearance"])
        with np.load(d / "first.npz") as f, np.load(d / "oracle/initial.npz") as g:
            state = (f["rgb"], f["state"], g["qpos"], g["qvel"])
        if k not in reference:
            reference[k] = state
        for a, b in zip(state, reference[k]):
            np.testing.assert_array_equal(a, b)
        row = {k: s[k] for k in ("task", "seed", "condition", "appearance", "sample", "policy_seed", "budget",
                                  "success", "chunks", "termination", "elapsed_s", "git_sha")}
        row.update({k: s["profile"].get(k) for k in ("mass", "offset", "slide", "torsion")})
        row.update(physical(s, d), source=str(d.relative_to(root)))
        results.append(row)
        if enrich and s["task"] == TASK:
            with np.load(d / "oracle/frames.npz") as frames:
                episodes = record(d, root.name + "/" + s["stream"], s["success"], frames["centers"], frames["axes"], opening(d))
            audit = json.loads((d / "oracle/contacts.json").read_bytes())
            com = np.array([p["com_after"] for p in audit["properties"]])
            shift_mm = 1000 * np.sum((com - audit["centers"]) * np.asarray(audit["axes"]), axis=1)
            np.testing.assert_allclose(shift_mm, shift_mm[0], atol=1.e-4)
            for segment, item in enumerate(episodes, 1):
                # Oracle-only distance; the transferable record never uses actual COM.
                samples.append(dict(segment=segment, appearance=s["appearance"],
                                    com_offset_mm=item["axis_offset_mm"] - shift_mm[0], seed=s["seed"], condition=s["condition"], sample=s["sample"],
                                    **{k: item[k] for k in ("arm", "positive", "axis_offset_mm", "drift_mm", "release", "censored", "lift_duration_s",
                                         "drop", "slip", "stable_lift", "in_bin", "confidence", "episode_success")},
                                    **{f"{key}_{i}": x for key in ("grasp_mm", "grasp_rot", "lift_mm")
                                       for i, x in enumerate(np.ravel(item[key]))}))
    return results, samples


def aggregate(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["task"], r["condition"], r["appearance"], bool(r["sample"])].append(r)
    for (task, cond, appearance, exploration), cases in by.items():
        yield dict(task=task, condition=cond, appearance=appearance, explore=int(exploration), n=len(cases),
                   success=sum(r["success"] for r in cases), rate=mean(int(r["success"]) for r in cases),
                   placement=sum(r["placed"] for r in cases) / sum(r["objects"] for r in cases),
                   physical_failures=sum(int(r["loss_unplaced"] > 0) for r in cases),
                   **{k: sum(r[k] for r in cases) for k in ("slip_or_drop_unplaced", "stable_lift", "slip",
                                                          "drop", "uncontacted", "target_contacts", "changed_contacts")})


def select(groups, rows):
    bottles = [g for g in groups if g["task"] == TASK and g["appearance"] == "A0" and g["n"] == 10]
    base = next(g for g in bottles if g["condition"] == "P0")
    if base["rate"] < .8:
        return None
    eligible = []
    for g in bottles:
        name = g["condition"]
        p = next(r for r in rows if r["task"] == TASK and r["condition"] == name)
        if not p["offset"] or p["offset"] < 0:
            continue
        if not (.2 <= g["rate"] <= .55 or base["placement"] - g["placement"] >= .25 - 1e-9):
            continue
        if g["physical_failures"] < max(2, (10 - g["success"]) / 2):
            continue
        profile = {k: p[k] for k in ("mass", "offset", "slide", "torsion")}
        score = (int(.2 <= g["rate"] <= .55), -abs(g["rate"] - .35), g["slip_or_drop_unplaced"],
                 g["physical_failures"], g["placement"])
        eligible.append((score, dict(source=name, profile=profile, summary=g)))
    return max(eligible, key=lambda x: x[0])[1] if eligible else None


def separation(grips):
    # Leave one entire scene out; do not feed post-action movement or physical outcomes into the pose classifier.
    y = np.array([int(g["positive"]) for g in grips])
    seed = np.array([g["seed"] for g in grips])
    if len(np.unique(y)) < 2:
        return []
    out = []
    for label, fields in (("pose", ("grasp_mm", "grasp_rot")), ("pose+early_motion", ("grasp_mm", "grasp_rot", "lift_mm"))):
        keys = [k for k in grips[0] if k.startswith(fields)]
        x = np.asarray([[g[k] for k in keys] for g in grips])
        for s in sorted(set(seed)):
            a, b = seed != s, seed == s
            if min(len(np.unique(y[a])), len(np.unique(y[b]))) < 2:
                continue
            mu = x[a].mean(0)
            z = (x - mu) / np.maximum(x[a].std(0), 1e-5)
            delta = z[a & (y == 1)].mean(0) - z[a & (y == 0)].mean(0)
            scores = z[b] @ delta
            pos = y[b] == 1
            n = int(pos.sum())
            auc = (rankdata(scores)[pos].sum() - n*(n+1)/2) / (n * int((~pos).sum()))
            out.append(dict(features=label, held_out_seed=s, n=len(scores), positives=n, auc=auc))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("phases", nargs="+")
    parser.add_argument("--lock", action="store_true")
    parser.add_argument("--enrich", action="store_true")
    args = parser.parse_args()
    root = args.base
    out = root / "development"
    out.mkdir(exist_ok=True)
    rows, grips, reference = [], [], {}
    for phase in args.phases:
        current, samples = inspect(root / phase, args.enrich, reference)
        rows.extend(dict(phase=phase, **row) for row in current)
        grips.extend(dict(phase=phase, **g) for g in samples)
    groups = list(aggregate(rows))
    write(out / "trials.csv", rows)
    write(out / "calibration.csv", groups)
    write(out / "grasps.csv", grips)
    for g in groups:
        print(g["task"], g["condition"], g["appearance"], g["explore"], g["success"], "/", g["n"],
              "placement", g["placement"], "physical", g["physical_failures"], "slip/drop", g["slip_or_drop_unplaced"])
    if args.lock:
        gold = select(groups, rows)
        print("selected", gold)
        if gold:
            with (root / "gold.json").open("x") as f:
                json.dump(gold, f, indent=2)
    explore = [r for r in rows if r["sample"]]
    if explore:
        chosen = json.loads((root / "gold.json").read_text())["source"]
        table = []
        for base in rows:
            if base["task"] != TASK or base["condition"] != chosen or base["appearance"] != "A0":
                continue
            eight = [x for x in explore if x["seed"] == base["seed"]]
            if len(eight) == 8:
                table.append(dict(seed=base["seed"], fresh=int(base["success"]), fresh_placed=base["placed"],
                                  pass8=int(any(x["success"] for x in eight)), wins=sum(x["success"] for x in eight),
                                  best_placed=max(x["placed"] for x in eight)))
        write(out / "pass8.csv", table)
        explored = [g for g in grips if g["sample"]]
        breakdown = {"all": explored, "slip_or_drop": [g for g in explored
                     if g["positive"] or g["slip"] or g["drop"]]}
        write(out / "separation.csv", [dict(failures=group, **score) for group, data in breakdown.items()
                                       for score in separation(data)])
        write(out / "grasp_features.csv", [dict(failures=group, positive=positive, n=len(items),
              seeds=len(set(x["seed"] for x in items)), feature=key, mean=mean(x[key] for x in items),
              sd=np.std([x[key] for x in items]), median=np.median([x[key] for x in items]))
              for group, data in breakdown.items() for positive in (True, False)
              if (items := [g for g in data if g["positive"] == positive])
              for key in ("axis_offset_mm", "com_offset_mm", "drift_mm", "lift_duration_s",
                          "grasp_mm_0", "grasp_mm_1", "lift_mm_0", "lift_mm_1", "lift_mm_2")])


if __name__ == "__main__":
    main()
