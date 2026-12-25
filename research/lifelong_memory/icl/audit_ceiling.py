"""Amax-only offline audit of the fixed 180-cell closed-loop ceiling test.

All contrasts are treatment minus control. Seed columns, shared across tasks,
are the bootstrap/randomization blocks. No missing episodes are imputed.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

from .audit_opening_probe import csv_write, mean, median
from .lifelong_runner import completion
from .opening_probe_spec import injection

TASKS = ("hang_mug_on_mug_rack", "sweep_away_paper_scraps_from_table", "load_plates_into_dish_rack")
ARMS = ("C0", "C1", "C2")
SEEDS = tuple(range(2100, 2120))
SOURCE_ARMS = dict(zip(ARMS, ("P0", "P4", "P5")))
CONTRASTS = (("C2", "C0"), ("C1", "C0"), ("C2", "C1"))
EFFICIENCY = ("first_success_chunk", "sustained_success_chunk", "time_to_first_success_s",
              "wall_s", "regrasp_count", "reasoning_turns")
BOOTSTRAPS = 20000
RNG_SEED = 20261224


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@lru_cache
def weights(width):
    return np.random.default_rng(RNG_SEED).multinomial(width, [1 / width] * width, size=BOOTSTRAPS)


def exact_sign_flip(totals):
    """Enumerate all signs of the paired seed-column sums (at most 2**20).

    Dropping exactly-zero totals removes duplicate assignments without changing
    their probabilities. Floating-point tolerance includes numerical ties.
    """
    totals = np.asarray(totals, dtype=float)
    require(np.isfinite(totals).all(), "Nonfinite sign-flip totals")
    totals = totals[totals != 0]
    require(len(totals) <= 20, "Exact enumeration supports at most 20 seed columns")
    sums = np.array([0.])
    for value in totals:
        sums = np.concatenate((sums + value, sums - value))
    observed = abs(float(totals.sum()))
    tolerance = 64 * np.finfo(float).eps * max(1., float(np.abs(totals).sum()))
    return float(np.mean(np.abs(sums) >= observed - tolerance))


def effect(values):
    """Estimate an equal-pair mean with an eligibility mask fixed before draws.

    For efficiency the mask is the jointly-final-successful subset. Resample
    all 20 seed columns, retaining cross-task dependence and the mask. Draws
    with no eligible pair cannot define a mean and are explicitly counted.
    """
    x = np.asarray(values, dtype=float)
    require(x.ndim == 2 and 0 < x.shape[1] <= 20, "Expected task by seed matrix")
    require(not np.isinf(x).any(), "Infinite paired value")
    valid = np.isfinite(x)
    counts = valid.sum(axis=0)
    totals = np.nansum(x, axis=0)
    if not counts.sum():
        return dict(n=0, delta=None, lo=None, hi=None, p_sign_flip=None,
                    bootstrap_valid=0, bootstrap_empty=BOOTSTRAPS, seed_columns=x.shape[1])
    draws = weights(x.shape[1])
    denominators = draws @ counts
    eligible = denominators > 0
    estimates = (draws[eligible] @ totals) / denominators[eligible]
    lo, hi = np.quantile(estimates, [.025, .975])
    return dict(n=int(counts.sum()), delta=float(totals.sum() / counts.sum()),
                lo=float(lo), hi=float(hi), p_sign_flip=exact_sign_flip(totals),
                bootstrap_valid=int(eligible.sum()), bootstrap_empty=int((~eligible).sum()),
                seed_columns=x.shape[1])


def validate_row(row, trace, sha):
    key = (row["task_id"], row["seed"], row["arm"])
    label = str(key)
    require(row["sha"] == sha and row["policy_seed"] == 0, f"Revision/policy seed: {label}")
    require(row["split"] == "episodes" and row["budget"] == 768, f"Split/native budget: {label}")
    require(row["termination"] in ("chunk_budget", "task_done", "token_limit"), f"Termination: {label}")
    require(len(trace) == row["total_chunks"] <= 768, f"Chunk count: {label}")
    require([x["chunk"] for x in trace] == list(range(1, len(trace) + 1)), f"Chunk indices: {label}")
    require(all(type(x["success"]) is bool for x in trace), f"Nonboolean chunk success: {label}")
    if row["termination"] == "chunk_budget":
        require(len(trace) == 768, f"Incomplete native budget: {label}")
    for clock in ("wall_s", "physical_s"):
        times = [x[clock] for x in trace]
        require(all(np.isfinite(v) and v >= 0 for v in times) and times == sorted(times),
                f"Invalid {clock} trace: {label}")
    expected = completion(trace, limit=row["termination"] == "token_limit")
    if not trace and row["termination"] == "task_done":
        expected["final_success"] = row["initial_success"]
    require(all(row[k] == v for k, v in expected.items()), f"Completion disagrees with chunks: {label}")
    require(row["reset"] is True, f"Reset failed: {label}")
    opened, closed = row["reset_open"], row["reset_close"]
    require(opened["fresh"] is True and opened["kv_layers"] == 8 and opened["kv_lengths"] == [0] * 8
            and opened["gdn_layers"] == 24, f"KV/GDN initial state: {label}")
    require(not any(opened[k] for k in ("turn", "resident_tokens", "next_position", "conv_initialized",
                                        "recurrent_initialized", "previous_state", "previous_action")),
            f"Nonempty session: {label}")
    require(opened["repeat_slot"] == 4 and opened["next_temperature"] is None
            and opened["last_base_temperature"] is None and closed["released"] is True,
            f"Session/release check: {label}")
    require(closed["final"]["gdn_layers"] == 24 and closed["final"]["kv_layers"] == 8,
            f"Missing terminal cache snapshot: {label}")
    form = injection(row["task_id"], SOURCE_ARMS[row["arm"]], row["prompt"])
    require(all(row[k] == v for k, v in form.items()), f"Nonliteral intervention: {label}")
    require(len(row["initial_state"]) == 20 and np.isfinite(row["initial_state"]).all(),
            f"Invalid initial state: {label}")
    hashes = row["initial_image_sha256"]
    require(len(hashes) == 3 and all(len(h) == 64 and set(h) <= set("0123456789abcdef") for h in hashes),
            f"Invalid initial image hashes: {label}")
    before, tag, after = row["opening_think"].partition("</think>")
    measured = row["opening_kind"] == "text"
    require(row["chars_preclose"] == (len(before) if measured else None)
            and row["boxes_preclose"] == (before.count("bbox_2d") if measured else None),
            f"Opening counts: {label}")
    require(row["opening_new_before_close"] == before and row["opening_after_close"] == after,
            f"Opening text partition: {label}")
    require(row["opening_clean"] == bool(measured and before.strip() and tag and len(row["first_action"]) == 5)
            and row["immediate_close"] == bool(tag and not before.strip())
            and row["closed_think"] == bool(tag)
            and row["truncated"] == (row["opening_kind"] == "truncated"), f"Opening flags: {label}")
    require(row["regrasp_count"] == sum(row["motion"]["closes"]), f"Gripper transition count: {label}")
    require(np.isfinite(row["wall_s"]) and row["wall_s"] >= 0
            and np.isfinite(row["prefill_ms"]) and row["prefill_ms"] >= 0, f"Invalid latency: {label}")


def validate_dataset(root):
    manifest = read(root / "manifest.json")
    rows = [dict(read(p), raw=str(p.relative_to(root))) for p in sorted((root / "episodes").glob("*/*.json"))]
    cells = {(r["task_id"], r["seed"], r["arm"]): r for r in rows}
    expected = {(t, s, a) for t in TASKS for s in SEEDS for a in ARMS}
    require(len(rows) == len(cells) == 180 and set(cells) == expected, "Incomplete/duplicate 180-cell matrix")
    declared = manifest["rows"]
    require(len(declared) == 180 and {(r["task_id"], r["seed"], r["arm"]) for r in declared} == expected
            and all(r["sha"] == manifest["sha"] for r in declared), "Manifest matrix or SHA mismatch")
    require(len(manifest["sha"]) == 40, "Expected a full run SHA")
    chunks = 0
    for row in rows:
        trace = read(root / "chunk_log" / row["raw"])
        validate_row(row, trace, manifest["sha"])
        chunks += len(trace)
        baseline = cells[row["task_id"], row["seed"], "C0"]
        row["initial_match_C0"] = all(row[k] == baseline[k] for k in
                                             ("prompt", "initial_state", "initial_image_sha256"))
        require(row["initial_match_C0"], f"Unmatched initial scene: {row['raw']}")
    before, after = read(root / "frozen_before.json"), read(root / "frozen_after.json")
    require(bool(before) and before == after, "Frozen inventories differ or are empty")
    freeze = read(root / "freeze_check.json")
    require(freeze["unchanged"] is True and freeze["differences"] == [], "Freeze check failed")
    gpu = read(root / "gpu_after.json")
    require(gpu["restored"] is True
            and all(gpu["memory_mib"].get(str(g)) == 79872 for g in (1, 3, 4, 5, 6)),
            "Five-card reservation not restored")
    checks = dict(episodes=180, paired_task_seeds=60, seed_columns=20, sha=manifest["sha"],
                  resets=180, initial_matches=180, physical_chunks=chunks, frozen_files=len(before),
                  freeze=freeze, gpu=gpu, bootstrap_draws=BOOTSTRAPS, bootstrap_seed=RNG_SEED,
                  statistical_unit="task-seed pairs, clustered by shared seed column",
                  verification="internal consistency audited; no independent rollout replication",
                  efficiency_scope="joint final-success subset, selected on outcomes",
                  inference="percentile bootstrap and exact seed-column sign symmetry; exploratory, no noninferiority claim")
    return rows, cells, checks


def paired_matrix(cells, tasks, arm, ref, field, common_success=False):
    data = np.full((len(tasks), len(SEEDS)), np.nan)
    for i, task in enumerate(tasks):
        for j, seed in enumerate(SEEDS):
            a, b = cells[task, seed, arm], cells[task, seed, ref]
            if common_success and not (a["final_success"] and b["final_success"]):
                continue
            if a[field] is not None and b[field] is not None:
                data[i, j] = float(a[field]) - float(b[field])
    return data


def contrast(cells, tasks, group, arm, ref):
    pairs = [(cells[t, s, arm], cells[t, s, ref]) for t in tasks for s in SEEDS]
    out = dict(group=group, arm=arm, ref=ref, n=len(pairs),
               wins=sum(a["final_success"] and not b["final_success"] for a, b in pairs),
               losses=sum(b["final_success"] and not a["final_success"] for a, b in pairs),
               both=sum(a["final_success"] and b["final_success"] for a, b in pairs),
               neither=sum(not a["final_success"] and not b["final_success"] for a, b in pairs),
               ever_wins=sum(a["ever_success"] and not b["ever_success"] for a, b in pairs),
               ever_losses=sum(b["ever_success"] and not a["ever_success"] for a, b in pairs))
    for field in ("final_success", "ever_success", *EFFICIENCY):
        result = effect(paired_matrix(cells, tasks, arm, ref, field, field in EFFICIENCY))
        out.update({field + "_" + k: v for k, v in result.items()})
    return out


def summaries(rows):
    output = []
    for group in (*TASKS, "all"):
        for arm in ARMS:
            part = [r for r in rows if r["arm"] == arm and (group == "all" or r["task_id"] == group)]
            out = dict(group=group, arm=arm, n=len(part))
            for field in ("final_success", "ever_success", "opening_clean", "immediate_close", "truncated"):
                out[field + "_count"] = sum(r[field] for r in part)
                out[field + "_rate"] = mean(r[field] for r in part)
            out["lost_success_count"] = sum(r["ever_success"] and not r["final_success"] for r in part)
            out["task_done_count"] = sum(r["termination"] == "task_done" for r in part)
            out["token_limit_count"] = sum(r["termination"] == "token_limit" for r in part)
            for field in (*EFFICIENCY, "total_chunks", "prefill_ms", "chars_preclose", "boxes_preclose"):
                out[field + "_mean"] = mean(r[field] for r in part)
                out[field + "_median"] = median(r[field] for r in part)
                out[field + "_n"] = sum(r[field] is not None for r in part)
            output.append(out)
    return output


def audit(root, out):
    rows, cells, checks = validate_dataset(root)
    out.mkdir(parents=True, exist_ok=True)
    contrasts, openings, pairs = [], [], []
    for group, tasks in [(t, (t,)) for t in TASKS] + [("all", TASKS)]:
        for arm, ref in CONTRASTS:
            contrasts.append(contrast(cells, tasks, group, arm, ref))
            opening = dict(group=group, arm=arm, ref=ref, n=len(tasks) * len(SEEDS))
            for field in ("chars_preclose", "boxes_preclose", "opening_clean", "prefill_ms"):
                opening.update({field + "_" + k: v for k, v in
                                effect(paired_matrix(cells, tasks, arm, ref, field)).items()})
            openings.append(opening)
    # One declared family: all 12 task/pooled final-success contrasts. Other
    # endpoints remain descriptive exploratory tests, explicitly unadjusted.
    ordered = sorted(contrasts, key=lambda r: r["final_success_p_sign_flip"])
    previous = 0.
    for index, row in enumerate(ordered):
        previous = min(1., max(previous, (len(ordered) - index) * row["final_success_p_sign_flip"]))
        row["final_success_p_holm_12"] = previous
    for task in TASKS:
        for seed in SEEDS:
            outrow = dict(task_id=task, seed=seed)
            for arm in ARMS:
                row = cells[task, seed, arm]
                outrow.update({arm + "_" + field: row[field] for field in
                               ("final_success", "ever_success", *EFFICIENCY, "total_chunks",
                                "termination", "chars_preclose", "boxes_preclose", "opening_clean")})
            pairs.append(outrow)
    columns = ("task_id", "seed", "arm", "sha", "raw", "split", "policy_seed", "abc", "budget",
               "final_success", "ever_success", *EFFICIENCY, "physical_first_s", "total_chunks", "termination",
               "reasoning_tokens", "prefill_ms", "reset", "reset_open", "reset_close", "initial_match_C0",
               "initial_state", "initial_image_sha256", "opening_kind", "opening_clean", "immediate_close",
               "truncated", "closed_think", "chars_preclose", "boxes_preclose", "first_action",
               "prompt", "note", "prefix", "suffix", "effective_prompt", "opening_think", "motion", "progress")
    episodes = [{k: r[k] for k in columns} for r in rows]
    tables = dict(episodes=episodes, summary=summaries(rows), contrasts=contrasts, pairs=pairs, opening=openings)
    for name, table in tables.items():
        csv_write(out / (name + ".csv"), table)
        (out / (name + ".json")).write_text(json.dumps(table, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (out / "audit.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return checks


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
