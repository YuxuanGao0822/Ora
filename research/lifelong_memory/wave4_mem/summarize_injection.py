"""CPU aggregation. Require complete blocked sweeps before any headline."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import fmean, median

MODELS = ("cf_dpo_v1_ep1", "cf_dpo_a0_ep1", "cf_dpo_a1_ep1")
ALPHAS = ("0.0", "0.5", "1.0", "2.0")
READOUT = ("common_history", "anchored_greedy", "natural")
CONTROL = ("Empty", "Random", "Mean")
ARMS = ("Relevant", *CONTROL)


def require(test, note):
    if not test:
        raise ValueError(note)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cross_table(dev):
    rows = {s: {m: s in dev[m] for m in MODELS} for s in [*range(2200, 2213), *range(2214, 2221)]}
    require([len(set(dev[m])) for m in MODELS] == [9, 8, 11], "Wrong Dev cohort")
    require(all(set(dev[m]) <= set(rows) for m in MODELS), "Outside historical Dev")
    shared = [s for s, mask in rows.items() if all(mask.values())]
    return dict(first_failure_membership=rows, common=shared)


def mean(values):
    return round(fmean(values), 9)


def block_a(rows, a, view):
    def slots(r, arm):
        seq = r["scores"][r["keys"][a][arm]][view]
        require(len(seq) == 5, "Missing slot")
        return seq

    margins = {}
    for arm in ARMS:
        grid = [slots(r, arm) for r in rows]
        flat = list(itertools.chain.from_iterable(grid))
        require(all(t["margin"] >= 0 and t["ulp"] > 0 for t in flat), "Invalid margin")
        margins[arm] = dict(mean=mean(t["margin"] for t in flat),
                            mean_ulp=mean(t["margin_ulp"] for t in flat),
                            median_ulp=median(t["margin_ulp"] for t in flat),
                            ties=sum(t["margin"] == 0 for t in flat),
                            at_most_one_ulp=sum(t["margin_ulp"] <= 1 for t in flat),
                            by_slot=[mean(t["margin"] for t in column) for column in zip(*grid, strict=True)])
    contrasts = {}
    for arm in CONTROL:
        grid = [r["diffs"][a][view][arm] for r in rows]
        flipped = []
        for r, line in zip(rows, grid, strict=True):
            for i, (t, x, y) in enumerate(zip(line, slots(r, "Relevant"), slots(r, arm), strict=True), 1):
                require(bool(t["flip"]) == (x["token"] != y["token"]), "Top-1 mismatch")
                if t["flip"]:
                    flipped.append([r["seed"], i, x["margin_ulp"], y["margin_ulp"]])
                if a == "0.0" and arm != "Empty":
                    require(not t["flip"] and not t["linf"], "Unequal zero inputs")
        flat = list(itertools.chain.from_iterable(grid))
        flips = sum(int(t["flip"]) for t in flat)
        metrics = ("l2", "linf", "rel_top1_delta", "max_delta")
        out = {k:mean(t[k] for t in flat) for name in metrics for k in (name, name+"_ulp")}
        contrasts[arm] = dict(**out, mean_abs_rel_top1_delta_ulp=mean(abs(t["rel_top1_delta_ulp"]) for t in flat),
                              flips=flips, n_slots=len(flat), flip_rate=flips/len(flat),
                              flipped_margins=flipped,
                              both_le_one_ulp=sum(max(x, y) <= 1 for _, _, x, y in flipped),
                              by_slot_ulp={k:[mean(t[k+"_ulp"] for t in col)
                                              for col in zip(*grid, strict=True)] for k in metrics},
                              seeds_with_flip=[r["seed"] for r, line in zip(rows, grid, strict=True)
                                               if any(t["flip"] for t in line)],
                              flips_by_slot=[sum(int(t["flip"]) for t in col) for col in zip(*grid, strict=True)])
    return dict(margins=margins, relevant_minus=contrasts)


def block_b(rows, a):
    def score(r, arm):
        return r["scores"][r["keys"][a][arm]]
    for row in rows:
        counts = {score(row, arm)["n_fsq"] for arm in ARMS}
        require(len(counts) == 1 and min(counts) > 0 and min(counts) % 5 == 0, "FSQ support")
        if a == "0.0":
            require(score(row, "Relevant") == score(row, "Mean") == score(row, "Random"), "Zero condition")
    result = {}
    for k in ("fsq_nll", "fsq_init_nll"):
        vals = {arm:[score(r, arm)[k] for r in rows] for arm in ARMS}
        deltas = {arm:[y-x for x,y in zip(vals["Relevant"], vals[arm], strict=True)] for arm in CONTROL}
        for c, delta in deltas.items():
            require(all(math.isclose(v, r["utility"][a][c][k], abs_tol=1e-8)
                        for r, v in zip(rows, delta, strict=True)), "Utility sign or support")
        result[k] = dict(trajectory_mean={arm:mean(v) for arm,v in vals.items()},
                         utility={arm:mean(v) for arm,v in deltas.items()},
                         positive_pairs={arm:sum(x > 0 for x in v) for arm,v in deltas.items()})
    return result


def summarize(src):
    manifest = json.loads((src/"manifest.json").read_text())
    fp = hashlib.sha256(json.dumps(manifest, sort_keys=True, allow_nan=False).encode()).hexdigest()
    dev = manifest["dev"]
    table = cross_table(dev)
    train = [t["seed"] for t in manifest["train"]]
    require(10 <= len(set(train)) == len(train) <= 25, "Incomplete training support")
    out = dict(dev_intersection=table, train_common_seeds=train, manifest=manifest,
               plan_sha256=fp,
               aggregation_revision=aggregation_revision(),
               definitions=dict(A="Each slot weighted equally. Same seed and alpha within each contrast.",
                                B="Equal trajectory weight. Utility is control NLL minus Relevant NLL.",
                                zero="49-token wrapper with zero latent, distinct from Empty.",
                                flipped_margins=["seed", "slot (1..5)", "Relevant margin ULP", "control margin ULP"],
                                by_slot_ulp="Mean per-slot delta scaled by the local Relevant top-1 spacing.",
                                B_rows="Full-trajectory FSQ nats/token. See B_rows_arm_order.",
                                ulp="Local BF16 spacing at Relevant winning logit for contrast norms."),
               fingerprints={"manifest.json":digest(src/"manifest.json")}, models={})
    counts, anchors = {}, {}
    for m in MODELS:
        def load(part, seeds):
            result = []
            for seed in seeds:
                path = src/part/m/f"seed-{seed}.json"
                out["fingerprints"][str(path.relative_to(src))] = digest(path)
                row = json.loads(path.read_text())
                require(row["seed"] == seed and row["model"] == m and row["plan_sha256"] == fp
                        and row["part"] == part, "Stale record")
                result.append(row)
            return result
        A, B = load("A", dev[m]), load("B", train)
        for r in A:
            key = ("opening", r["seed"])
            anchor = (r["common_opening_sha256"], r["common_fsq"])
            require(anchors.setdefault(key, anchor) == anchor, "Unmatched initial teacher context")
        for r in B:
            n = r["scores"][r["keys"]["1.0"]["Relevant"]]["n_fsq"]
            require(counts.setdefault(r["seed"], n) == n, "Cross-model support mismatch")
        def summarize_a(rows):
            return {a:{view:block_a(rows, a, view) for view in READOUT} for a in ALPHAS}
        shared = [r for r in A if r["seed"] in table["common"]]
        out["models"][m] = dict(dev=dev[m], all_A=summarize_a(A), matched_A=summarize_a(shared),
                                batch_numerics=B[0]["numerical_control"],
                                wall_seconds=dict(A=sum(r["seconds"] for r in A), B=sum(r["seconds"] for r in B)),
                                historical_fsq_equal={r["seed"]:r["historical_fsq_equal"] for r in A},
                                B={a:block_b(B,a) for a in ALPHAS},
                                B_rows={r["seed"]:{a:[r["scores"][r["keys"][a][arm]]["fsq_nll"]
                                                      for arm in ARMS] for a in ALPHAS} for r in B})
    out["B_rows_arm_order"] = ARMS
    out["train_fsq_count"] = counts
    return out


def aggregation_revision():
    import subprocess
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = summarize(args.directory)
    data = json.dumps(result, allow_nan=False, separators=(",", ":"))
    with args.out.open("x") as f:
        f.write(data + "\n")
    print("PASS", result["dev_intersection"]["common"], result["train_fsq_count"])
