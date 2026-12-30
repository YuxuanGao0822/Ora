"""CPU aggregation and verification for Step A. All inference is in step_a_coverage_probe."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import re

import numpy as np
import torch

from . import step_a_coverage_probe as a
from .step_a_coverage_probe import t, dose, require, digest, w

ORIG, SWAP, UNIFORM, EARLY, MASK = a.SCHEMES
CONTRASTS = [(g, ORIG) for g in a.SCHEMES[1:]] + [(EARLY, UNIFORM), (EARLY, MASK)]
GROUPS = ("delayed18", "first7", "all25")


@lru_cache(None)
def boot(n):
    return np.random.default_rng(20261230).integers(0, n, size=(20_000, n))


def measure(x):
    """Rows are scenes; columns are positive and negative candidate logp."""
    x = np.asarray(x, dtype=np.float64)
    require(x.ndim == 2 and x.shape[1] == 2 and np.isfinite(x).all(), "Non-finite contrast")
    d = x[:, 0] - x[:, 1]
    ci = np.quantile(d[boot(len(x))].mean(axis=1), [.025, .975])
    return dict(pref=float(d.mean()), plus=float(x[:, 0].mean()), minus_drop=-float(x[:, 1].mean()),
                ci95=ci.tolist(), positive=int((d > 1e-12).sum()), negative=int((d < -1e-12).sum()),
                ties=int((np.abs(d) <= 1e-12).sum()))


def scene_matrix(rows, model, view):
    def entry(cell):
        v = cell["views"][view]
        return [v["plus"], v["minus"]]
    return {g: {k: np.array([entry(r["models"][model][g][k]) for r in rows])
                for k in dose.ARMS} for g in a.SCHEMES}


def aggregate(matrix):
    arms, vs, effects = {}, {}, {}
    for g, group in matrix.items():
        arms[g] = {k: measure(x) for k, x in group.items()}
        vs[g] = {k: measure(group["Relevant"] - group[k]) for k in dose.OTHER}
    for left, right in CONTRASTS:
        change = {k: matrix[left][k] - matrix[right][k] for k in dose.ARMS}
        effects[left + "_minus_" + right] = dict(
            by_arm={k: measure(x) for k, x in change.items()},
            paired_gain={k: measure(change["Relevant"] - change[k]) for k in dose.OTHER})
    return dict(arms=arms, relevant_minus=vs, interventions=effects)


def validate(folder):
    pairs, records, plan, _, old = a.inputs()
    stored = w.native.read(folder / "plan.json")
    require(dict(plan, revision=stored["revision"]) == stored, "Changed input manifest")
    seeds = [x.seed for x in pairs]
    require(w.native.read(folder / "complete.json") == dict(seeds=seeds, plan_sha256=dose.sha(stored))
            and set(folder.glob("seed-*.json")) == {folder / f"seed-{s}.json" for s in seeds},
            "Incomplete or duplicate cohort")
    rows, means, hashes = [], {}, {}
    for seed, record, prior in zip(seeds, records, old["rows"], strict=True):
        path = folder / f"seed-{seed}.json"
        row = w.native.read(path)
        hashes[seed] = digest(path)
        require(all(record[k] == row[k] for k in ("seed", "t_star", "slots_different", "fsq_win", "fsq_fail"))
                and row["grids"] == a.schedules(159, record["t_star"]), "Misaligned event")
        require(set(row["models"]) == set(dose.MODELS), "Unexpected model set")
        for name, model in row["models"].items():
            require(set(model) == set(a.SCHEMES), "Incomplete schedules")
            for g, group in model.items():
                require(set(group) == set(dose.ARMS) and group["Empty"] == model[ORIG]["Empty"]
                        and group["Empty"]["latent_sha256"] is None, "Empty drift")
                for k, cell in group.items():
                    if k != "Empty":
                        h = cell["latent_sha256"]
                        require(re.fullmatch("[0-9a-f]{64}", h), "Missing latent hash")
                        if k == "Mean":
                            saved = means.setdefault(name, {}).setdefault(g, h)
                            require(h == saved, "Mean changes between scenes")
                        elif g in (MASK, SWAP) and row["t_star"] == 1:
                            require(cell == model[EARLY if g == MASK else ORIG][k], "First-group drift")
                    require(cell["views"] == t.scores(cell["plus"], cell["minus"], row["slots_different"]),
                            "Score drift")
                    if g == ORIG:
                        a.check_anchor(cell, prior["models"][name][k])
                    require(all(v <= 0 for v in cell["plus"] + cell["minus"]), "Bad log probability")
        rows.append(row)
    for name, hashes_by_scheme in means.items():
        require(hashes_by_scheme[ORIG] == dose.MEANS[name] and len(set(hashes_by_scheme.values())) == 5,
                "Unverified Mean fingerprint")
    return stored, rows, hashes, means


def summarize(rows):
    summary = {}
    for cohort in GROUPS:
        group = [r for r in rows if cohort == "all25" or (r["t_star"] == 1) == (cohort == "first7")]
        require(len(group) == dict(zip(GROUPS, (18, 7, 25), strict=True))[cohort], "Wrong cohort")
        item = dict(seeds=[r["seed"] for r in group],
                    diff_slots=sum(len(r["slots_different"]) for r in group),
                    coverage={g: [r["seed"] for r in group if r["t_star"] in r["grids"][g]]
                              for g in a.SCHEMES}, models={})
        for model in dose.MODELS:
            views = {v: aggregate(scene_matrix(group, model, v)) for v in t.VIEWS}
            shift = {g: {arm: {metric: float(np.mean([
                r["models"][model][g][arm]["shift_vs_orig16"][metric] for r in group]))
                for metric in ("cos", "relative_l2")} for arm in dose.ARMS[1:]} for g in a.SCHEMES}
            item["models"][model] = dict(views=views, shift_vs_orig16=shift)
        summary[cohort] = item
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU audit only")
    plan, rows, hashes, means = validate(args.folder)
    summary = summarize(rows)
    require(not torch.cuda.is_initialized(), "Unexpected CUDA context")
    report = dict(scope="25 B0 Train pairs only. Frozen candidate replay conditioned on Act. No rollout.",
                  plan=plan, plan_sha256=dose.sha(plan), mean_bf16_sha256=means, raw_sha256=hashes,
                  checks=dict(scenes=25, conditions=1500, distinct_event_slots=39,
                              orig16_exact_cells=300, orig16_exact_slot_logp=3000),
                  definitions=dict(views="full sums all 5, diff sums unequal slots, first is first unequal slot.",
                                   units="nats per scene. pref=plus-minus. minus_drop is negative minus-logp change. "
                                         "For levels it is the failure candidate NLL. Gains are paired scene differences.",
                                   sampling="Orig16 and uniform32 span 1..159. Early: 1..20 then 12 uniform over 21..159. "
                                            "Swap nearest (tie earlier). Mask newly covered t* with duplicate t*-1. "
                                            "Use target schedule on frozen donor too. Means from 25 Relevant failures per scheme.",
                                   shifts="BF16 flattened cosine and L2 change divided by orig16 norm, then scene average.",
                                   ci95="Paired percentile bootstrap over scenes 20000 draws. NumPy default_rng(20261230), "
                                        "ties at 1e-12. Conditional on fixed shared means and donors. Descriptive only."),
                  summary=summary, rows=rows)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    print("Verified", report["checks"], digest(args.output))


if __name__ == "__main__":
    main()
