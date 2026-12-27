"""Read-only Arena A Dev audit. Run with python -m research.lifelong_memory.wave4_mem.audit_phase_a.

Only final_success defines a win. Each seed is one block, including its retries.
J00/J10 use the untrained/trained first attempt. J11/J1rand allow one retry
after a failure. The empty retry separates the retry advantage from reading memory.
Intermediate estimates describe completed seeds only and are subject to completion bias.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from math import comb
import os
from pathlib import Path
from statistics import fmean

from ..icl_v2.audit_v2 import block_bootstrap_ci

ROOT = Path(os.environ.get("ORA_RUNTIME", "/data1/workspace/gaoyuxuan2/ora-runtime")) / "lifelong-wave4-mem"
OUT = Path(__file__).resolve().parents[1] / "evidence" / "phase_a"
TASK = "sweep_away_paper_scraps_from_table"
DEV = tuple(s for s in range(2200, 2221) if s != 2213)
MEMLESS = "w411_memless_fail"
LATENT = "w411_latent_fail"
REQUIRED = ("base", MEMLESS, LATENT, "w411_raw_fail", "w411_rand_latent_fail", "w411_raw_matched_fail")
FIRST, EMPTY, FAIL, RAND = "attempt1", "attempt2_empty", "attempt2_failmem", "attempt2_randfail"
RETRIES = {EMPTY: "empty_retry", FAIL: "J11", RAND: "J1rand"}


def cohort(name):
    if name == "base":
        return "base"
    if name.startswith("pilot_"):
        return "stage_4.1_47_wins"
    return "phase_a_25_pairs" if name in REQUIRED else "other"


def read_inputs(root):
    train, trials, excluded = [], {name: {} for name in REQUIRED}, []
    for prefix in ("pilot", "w411"):
        for path in sorted((root / "checkpoints").glob(f"{prefix}_*/train_summary.json")):
            summary = json.loads(path.read_text())
            name = path.parent.name
            expected = 47 if prefix == "pilot" else 25
            group = cohort(name) if summary["n_train"] == expected else "other"
            train.append(dict(cohort=group, source=str(path.relative_to(root)), **summary))
    for path in sorted((root / "arena_a_retry").glob("*_dev/seed-*.json")):
        row = json.loads(path.read_text())
        name, seed = row["model_name"], row["seed"]
        if (row["split"] != "dev" or row["decoding"] != "deterministic" or row["task_id"] != TASK
                or seed not in DEV or path.parent.name != f"{name}_dev" or path.stem != f"seed-{seed}"):
            excluded.append(dict(path=str(path.relative_to(root)), reason="outside deterministic Dev manifest"))
            continue
        first = row[FIRST]
        needed = [] if first["final_success"] else [EMPTY]
        if not first["final_success"] and name in REQUIRED[2:]:
            needed.extend([FAIL, RAND])
        if not row["reset"] or any(not row.get(k) for k in needed):
            excluded.append(dict(path=str(path.relative_to(root)), reason="reset failed or incomplete retries"))
            continue
        for key in [FIRST, *needed]:
            a = row[key]
            if not a["reset"] or any(a[f] != first[f] for f in ("initial_image_sha256", "initial_state")):
                raise ValueError(f"{path}: unmatched reset in {key}")
        trials.setdefault(name, {})[seed] = row
    return train, trials, excluded


def estimate(values):
    """Percent for binary columns, percentage points for paired seed differences."""
    if not values:
        return dict(n=0, pct=None, ci95=None)
    values = [100 * int(v) for v in values]
    return dict(n=len(values), pct=round(fmean(values), 4), ci95=block_bootstrap_ci(values))


def contrast(lhs, rhs):
    seeds = sorted(lhs.keys() & rhs.keys())
    diff = [int(lhs[s]) - int(rhs[s]) for s in seeds]
    wins, losses = diff.count(1), diff.count(-1)
    # Nonzero paired binary differences all have magnitude 1. Enumerate by number
    # of positive signs, with multiplicities, instead of allocating 2**20 vectors.
    m = wins + losses
    tail = sum(comb(m, k) for k in range(m + 1) if abs(2 * k - m) >= abs(wins - losses))
    stats = estimate(diff)
    return dict(seeds=seeds, n=len(diff), wins=wins, losses=losses, ties=diff.count(0),
                lhs_wins=sum(lhs[s] for s in seeds), rhs_wins=sum(rhs[s] for s in seeds),
                delta_pp=stats["pct"], ci95_pp=stats["ci95"], p_sign_flip=tail / 2**m if seeds else None)


def telemetry(a, ref):
    def compare(field):
        if a.get(field) is not None and ref.get(field) is not None:
            return a[field] != ref[field]
    path = a["motion"]["arm_path_m"]
    prior = ref["motion"]["arm_path_m"]
    action, baseline = a.get("first_action_tokens"), ref.get("first_action_tokens")
    text, original = a.get("opening_think"), ref.get("opening_think")
    return dict(first_action_changed=compare("first_action_tokens"),
                changed_slots=([i for i, (x, y) in enumerate(zip(action, baseline, strict=True), 1) if x != y]
                               if action and baseline else None),
                opening_think_changed=compare("opening_think"),
                opening_200_changed=(text[:200] != original[:200] if text is not None and original is not None else None),
                preclose_changed=compare("opening_new_before_close"),
                arm_path_changed=path != prior, path_delta_m=round(sum(path) - sum(prior), 4),
                path_abs_delta_m=round(sum(abs(x - y) for x, y in zip(path, prior)), 4),
                closes_delta=sum(a["motion"]["closes"]) - sum(ref["motion"]["closes"]),
                chunks_delta=a["total_chunks"] - ref["total_chunks"])


def summarize_model(name, rows):
    first = {s: r[FIRST]["final_success"] for s, r in rows.items()}
    failed = [s for s, success in first.items() if not success]
    j0 = "J00" if name == "base" else "J10"
    overall, recovery = {j0: first}, {}
    rates, attempts, changes, behavior = [], [], [], []
    tags = [FIRST, EMPTY]
    if name in REQUIRED[2:] or any(r.get(FAIL) for r in rows.values()):
        tags.extend([RAND, FAIL])  # orient the paired path difference as FailMem minus RandFail
    for tag in tags:
        attempts_by_seed = {s: row[tag] for s, row in rows.items() if row.get(tag)}
        metric = j0 if tag == FIRST else RETRIES[tag]
        if tag != FIRST:
            recovery[metric] = {s: a["final_success"] for s, a in attempts_by_seed.items()}
            overall[metric] = {**{s: True for s, won in first.items() if won}, **recovery[metric]}
        values = overall[metric]
        observed = list(attempts_by_seed.values())
        ever = sum(a["ever_success"] for a in observed)
        cond = recovery.get(metric, {})
        rates.append(dict(model=name, cohort=cohort(name), metric=metric, **estimate(values.values()),
                          wins=sum(values.values()), full20_pct=5 * sum(values.values()) if len(values) == 20 else None,
                          first_failures=len(failed), recovered=sum(cond.values()) if cond else None,
                          conditional=estimate(cond.values()) if tag != FIRST else None,
                          attempt_n=len(observed), ever_success=ever,
                          ever_pct=round(100 * ever / len(observed), 4) if observed else None,
                          ever_but_not_final=sum(a["ever_success"] and not a["final_success"] for a in observed),
                          memory_applied=sum(bool((a.get("mem_info") or {}).get("l_mem")) for a in observed),
                          memory_skipped=sum("skipped" in (a.get("mem_info") or {}) for a in observed)))
        for s, a in attempts_by_seed.items():
            attempts.append(dict(model=name, seed=s, sha=rows[s]["sha"], attempt=tag,
                                 first_action_tokens=a.get("first_action_tokens"),
                                 opening_think_200=(a.get("opening_think") or "")[:200],
                                 final_success=a["final_success"], ever_success=a["ever_success"],
                                 total_chunks=a["total_chunks"], termination=a["termination"],
                                 motion=a["motion"], mem_info=a.get("mem_info")))
        for ref in tags[:tags.index(tag)]:
            pairs = [dict(model=name, seed=s, attempt=tag, reference=ref, **telemetry(a, rows[s][ref]))
                     for s, a in attempts_by_seed.items() if rows[s].get(ref)]
            if not pairs:
                continue
            changes.extend(pairs)
            stats = dict(model=name, attempt=tag, reference=ref, n=len(pairs))
            for field in ("first_action_changed", "opening_think_changed", "opening_200_changed",
                          "preclose_changed", "arm_path_changed"):
                valid = [p[field] for p in pairs if p[field] is not None]
                stats[field] = dict(count=sum(valid), **estimate(valid))
            for field in ("path_delta_m", "path_abs_delta_m", "closes_delta", "chunks_delta"):
                stats[f"mean_{field}"] = round(fmean(p[field] for p in pairs), 5)
            behavior.append(stats)
    return overall, recovery, rates, attempts, changes, behavior


def audit(root=ROOT):
    train, trials, excluded = read_inputs(root)
    progress, rates, attempts, changes, behavior, contrasts = [], [], [], [], [], []
    all_scores = {}
    for name, rows in trials.items():
        progress.append(dict(model=name, cohort=cohort(name), n=len(rows), expected=len(DEV),
                             missing=sorted(set(DEV) - rows.keys()), shas=sorted({r["sha"] for r in rows.values()})))
        overall, recovery, scores, detail, delta, stats = summarize_model(name, rows)
        all_scores[name] = overall
        rates.extend(scores)
        attempts.extend(detail)
        changes.extend(delta)
        behavior.extend(stats)
        for scope, columns in (("overall", overall), ("first_failure", recovery)):
            for left, right in (("empty_retry", "J10" if name != "base" else "J00"),
                                ("J11", "J10"), ("J1rand", "J10"), ("J11", "empty_retry"), ("J11", "J1rand"),
                                ("J1rand", "empty_retry")):
                if left in columns and right in columns:
                    contrasts.append(dict(model=name, reference=name, scope=scope, lhs=left, rhs=right,
                                          **contrast(columns[left], columns[right])))

    def cross_model(name, left, reference, right):
        values, matched = all_scores[name][left], all_scores[reference][right]
        for s in values.keys() & matched.keys():
            a, b = trials[name][s][FIRST], trials[reference][s][FIRST]
            if any(a[k] != b[k] for k in ("initial_image_sha256", "initial_state")):
                raise ValueError(f"Dev seed {s}: unmatched scene between {name} and {reference}")
        contrasts.append(dict(model=name, reference=reference, scope="overall", lhs=left, rhs=right,
                              **contrast(values, matched)))

    # Avoid comparing treatment-selected failure subsets across different checkpoints.
    for name in REQUIRED[1:]:
        cross_model(name, "J10", "base", "J00")
        if name != MEMLESS:
            cross_model(name, "J11", "base", "J00")
            cross_model(name, "J10", MEMLESS, "J10")
            cross_model(name, "J11", MEMLESS, "empty_retry")
            if name != LATENT:
                cross_model(LATENT, "J11", name, "J11")
    complete = all(len(trials[m]) == len(DEV) for m in REQUIRED)
    return dict(as_of_utc=datetime.now(timezone.utc).isoformat(), root=str(root), task=TASK, seeds=DEV,
                status="complete" if complete else "interim", required=REQUIRED, excluded=excluded,
                definitions=dict(J00="Base first attempt", J10="Trained first attempt",
                                 empty_retry="First win OR empty retry win",
                                 J11="First win OR same-scene failure memory retry win (as assigned)",
                                 J1rand="First win OR random failure memory retry win",
                                 conditional="Only observed first failures of this checkpoint",
                                 inference="20k seed bootstrap, seed 20261225. Two-sided exact paired sign flips, unadjusted.",
                                 telemetry="Exact saved strings and FSQ. Paths are lengths, closes are gripper transitions.",
                                 caveat="Interim subsets can be completion-biased. Degenerate bootstrap CIs do not imply certainty."),
                train=train, progress=progress, rates=rates, contrasts=contrasts, attempts=attempts,
                changes=changes, behavior=behavior)


def export(report, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    epochs = [{**{k: v for k, v in run.items() if k != "history"}, **entry}
              for run in report["train"] for entry in run["history"]]
    for table in ("epochs", "progress", "rates", "contrasts", "attempts", "changes", "behavior", "excluded"):
        rows = epochs if table == "epochs" else report[table]
        with (out / f"{table}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, tuple, list)) else v
                                 for k, v in row.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, help="Export here even when incomplete. Default: evidence/phase_a upon completion.")
    args = p.parse_args()
    report = audit(args.root)
    print(report["as_of_utc"], report["status"], "excluded", len(report["excluded"]))
    for run in report["train"]:
        print(run["cohort"], run["run_name"], run["n_train"], run["history"][-1])
    for row in report["progress"]:
        print(row["model"], f"{row['n']}/20", row["shas"])
        for r in report["rates"]:
            if r["model"] == row["model"] and r["n"]:
                recovery = f"{r['recovered']}/{r['attempt_n']}" if r["recovered"] is not None else "-"
                print(f"  {r['metric']} {r['wins']}/{r['n']} ({r['pct']}%) recovery={recovery} "
                      f"ever={r['ever_success']}/{r['attempt_n']} skipped={r['memory_skipped']}")
        for b in report["behavior"]:
            if b["model"] == row["model"] and b["reference"] == (FIRST if b["attempt"] == EMPTY else EMPTY):
                print(f"  {b['attempt']} vs {b['reference']} n={b['n']} "
                      f"FSQ changed={b['first_action_changed']['pct']}% think changed={b['opening_think_changed']['pct']}% "
                      f"mean absolute path length change={b['mean_path_abs_delta_m']}m")
    for pair in report["contrasts"]:
        if pair["n"] and (pair["lhs"] == "J11" or pair["rhs"] == "J00"):
            print(f"{pair['scope']} {pair['model']}.{pair['lhs']} - {pair['reference']}.{pair['rhs']} "
                  f"n={pair['n']} {pair['delta_pp']}pp CI95={pair['ci95_pp']} p={pair['p_sign_flip']}")
    if args.out or report["status"] == "complete":
        export(report, args.out or OUT)
        print("exported", args.out or OUT)


if __name__ == "__main__":
    main()
