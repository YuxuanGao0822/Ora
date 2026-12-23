"""Summarize the M1 four-bottle screen. Read only attempts published in the episode journal."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import fmean

SEEDS = range(100, 106)
CONDITIONS = ("P0", "P1")
BUDGETS = (128, 192)
EVENTS = ("grasp", "stable_lift", "slip", "drop", "release", "opening", "fall", "censored")
MEASURES = ("contact_s", "peak_force_n", "drift_m", "drift_deg")


def mean(values):
    values = [v for v in values if v is not None]
    return fmean(values) if values else None


def fraction(num, den):
    return dict(num=num, den=den, rate=num / den if den else None)


def bottle_rows(key, physical):
    counts = Counter((e["name"], e["kind"]) for e in physical["events"])
    for b in physical["bottles"]:
        name = b["name"]
        events = {k: counts[name, k] for k in EVENTS}
        yield dict(
            **key, name=name, final_placement=b["final_placement"],
            contact=b["contact_s"] > 0, contact_s=b["contact_s"], peak_force_n=b["peak_force_n"],
            **{k: n > 0 for k, n in events.items()}, **{k + "_events": n for k, n in events.items()},
            drift_m=b["drift_m"] if events["grasp"] else None,
            drift_deg=b["drift_deg"] if events["grasp"] else None,
        )


def read_commits(root):
    episodes, bottles = {}, {}
    for seed in SEEDS:
        stream = root / "FreshOra" / f"seed-{seed}"
        for path in sorted(stream.glob("*/commit.json")):
            record = json.loads(path.read_bytes())
            summary = record["summary"]
            key = {k: summary[k] for k in ("seed", "condition", "budget")}
            index = tuple(key.values())
            if key["seed"] != seed or key["condition"] not in CONDITIONS or key["budget"] not in BUDGETS:
                raise ValueError(f"Unexpected M1 configuration at {path}")
            if index in episodes:
                raise ValueError(f"Duplicate M1 configuration at {path}")
            attempt = path.parent / record["attempt"]
            physical = json.loads((attempt / "oracle/physical.json").read_bytes())
            group = list(bottle_rows(key, physical))
            if len(group) != 4 or sum(b["final_placement"] for b in group) != summary["in_bin"]:
                raise ValueError(f"Final mask and four-bottle score disagree at {attempt}")
            bottles[index] = group
            episodes[index] = dict(
                **key, **{k: summary[k] for k in ("friction", "success", "in_bin", "first_success_chunk",
                                                  "chunks", "termination", "elapsed_s", "git_sha")},
                placement_rate=summary["in_bin"] / len(group),
                **{k: sum(b[k] for b in group) for k in ("contact", *EVENTS)},
                **{"mean_" + k: mean(b[k] for b in group) for k in MEASURES},
                peak_force_n=max(b["peak_force_n"] for b in group),
                attempt=str(attempt.relative_to(root)),
            )
    return episodes, bottles


def group_stats(rows, bottles):
    first = [r["first_success_chunk"] for r in rows if r["first_success_chunk"] is not None]
    grasped = [b for b in bottles if b["grasp"]]
    return dict(
        seeds=[r["seed"] for r in rows], friction=sorted({r["friction"] for r in rows}),
        success=fraction(sum(r["success"] for r in rows), len(rows)),
        first_success=fraction(len(first), len(rows)), mean_first_success_chunk=mean(first),
        mean_chunks=mean(r["chunks"] for r in rows), mean_elapsed_s=mean(r["elapsed_s"] for r in rows),
        termination=Counter(r["termination"] for r in rows),
        bottles={k: fraction(sum(b[k] for b in bottles), len(bottles))
                 for k in ("final_placement", "contact", *EVENTS)},
        given_grasp={k: fraction(sum(b[k] for b in grasped), len(grasped)) for k in EVENTS[1:]},
        events={k: sum(b[k + "_events"] for b in bottles) for k in EVENTS},
        **{"mean_" + k: mean(b[k] for b in bottles) for k in MEASURES},
        peak_force_n=max((b["peak_force_n"] for b in bottles), default=None),
    )


def compare(episodes, bottles):
    """Only paired seeds contribute. Match bottle identity before differencing grasp drift."""
    comparisons = [(f"P1-P0@{b}", ("P0", b), ("P1", b)) for b in BUDGETS]
    comparisons += [(f"192-128@{c}", (c, 128), (c, 192)) for c in CONDITIONS]
    deltas = ("success", "in_bin", "placement_rate", "chunks", "elapsed_s", "first_success_chunk",
              "contact", *EVENTS, "mean_contact_s", "mean_peak_force_n", "peak_force_n")
    paired, totals = [], {}
    for name, ref, test in comparisons:
        pairs = []
        for seed in SEEDS:
            a, b = (seed, *ref), (seed, *test)
            if a not in episodes or b not in episodes:
                continue
            left, right = episodes[a], episodes[b]
            row = dict(contrast=name, seed=seed, ref_success=left["success"], test_success=right["success"])
            for k in deltas:
                row["delta_" + k] = None if None in (left[k], right[k]) else right[k] - left[k]
            held = {x["name"]: x for x in bottles[a] if x["grasp"]}
            both = [(held[x["name"]], x) for x in bottles[b] if x["grasp"] and x["name"] in held]
            row["matched_grasps"] = len(both)
            for k in ("drift_m", "drift_deg"):
                row["delta_" + k] = mean(y[k] - x[k] for x, y in both)
            pairs.append(row)
        paired.extend(pairs)
        totals[name] = dict(
            seeds=[p["seed"] for p in pairs], n=len(pairs),
            gained=sum(p["delta_success"] == 1 for p in pairs),
            lost=sum(p["delta_success"] == -1 for p in pairs),
            both_first_success=sum(p["delta_first_success_chunk"] is not None for p in pairs),
            matched_grasps=sum(p["matched_grasps"] for p in pairs),
            seeds_with_matched_grasps=sum(p["matched_grasps"] > 0 for p in pairs),
            **{"mean_delta_" + k: mean(p["delta_" + k] for p in pairs)
               for k in (*deltas, "drift_m", "drift_deg")},
        )
    return paired, totals


def evaluate(root: Path):
    episodes, bottles = read_commits(root)
    paired, totals = compare(episodes, bottles)
    groups, missing = {}, []
    for condition, budget in product(CONDITIONS, BUDGETS):
        keys = [(seed, condition, budget) for seed in SEEDS]
        missing.extend(dict(seed=s, condition=c, budget=b) for s, c, b in keys if (s, c, b) not in episodes)
        ready = [k for k in keys if k in episodes]
        groups[f"{condition}@{budget}"] = group_stats(
            [episodes[k] for k in ready], [x for k in ready for x in bottles[k]])

    out = root / "evaluation"
    out.mkdir(exist_ok=True)
    for name, rows in (("episodes", list(episodes.values())),
                       ("bottles", [x for group in bottles.values() for x in group]), ("paired", paired)):
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    report = dict(
        expected=len(SEEDS) * len(CONDITIONS) * len(BUDGETS), completed=len(episodes),
        missing=missing, git_shas=sorted({r["git_sha"] for r in episodes.values()}),
        groups=groups, paired=totals,
        units="Each seed is a pair. Episode event columns count distinct bottles. "
              "Contact seconds and per-bottle peak forces include untouched bottles. Drift is the maximum "
              "per grasped bottle. Paired drift averages same-name bottles grasped on both sides, then seeds. "
              "First-success means exclude unobserved hits. Placement and success use the final state.",
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{len(episodes)} committed, {len(missing)} missing, {len(paired)} complete pairs in {out}")
    return report


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
