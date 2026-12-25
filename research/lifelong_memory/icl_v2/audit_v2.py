"""Offline paired statistical audit for V2 Action-Outcome Experience ICL evaluation."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np


def block_bootstrap_ci(col_diffs: list[float], n_boot: int = 20000, seed: int = 20261225) -> tuple[float, float]:
    arr = np.asarray(col_diffs, dtype=np.float64)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def exact_sign_flip_p(col_diffs: list[float]) -> float:
    nz = [x for x in col_diffs if abs(x) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    obs = abs(sum(nz))
    arr = np.asarray(nz, dtype=np.float64)
    if m <= 20:
        masks = ((np.arange(1 << m)[:, None] >> np.arange(m)) & 1) * 2 - 1
        sums = np.abs(masks @ arr)
        return round(float(np.mean(sums >= obs - 1e-12)), 6)
    rng = np.random.default_rng(20261225)
    signs = rng.choice([-1.0, 1.0], size=(200000, m))
    sums = np.abs(signs @ arr)
    return round(float(np.mean(sums >= obs - 1e-12)), 6)


def audit(root: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((root / "eval").glob("*/*.json"))
    by_task = defaultdict(lambda: defaultdict(dict))
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        by_task[d["task_id"]][d["arm"]][int(d["seed"])] = d

    arms = ["B0", "B2", "B3", "B3_always"]
    tasks = sorted(by_task.keys())
    summary_rows = []
    contrast_rows = []

    all_paired_seeds = sorted(set.intersection(*(
        set.intersection(*(set(by_task[t][a].keys()) for a in arms))
        for t in tasks if all(a in by_task[t] for a in arms)
    ))) if tasks else []

    for t in tasks:
        if not all(a in by_task[t] for a in arms):
            continue
        common = sorted(set.intersection(*(set(by_task[t][a].keys()) for a in arms)))
        for a in arms:
            ds = [by_task[t][a][s] for s in common]
            n = len(ds)
            wins = sum(bool(d["final_success"]) for d in ds)
            evers = sum(bool(d["ever_success"]) for d in ds)
            abst = sum(bool(d.get("abstained", False)) for d in ds)
            fscs = [d["first_success_chunk"] for d in ds if d.get("first_success_chunk") is not None]
            toks = [d.get("suffix_tokens", 0) for d in ds if not d.get("abstained", False)]
            chars_vals = [d["chars_preclose"] for d in ds if d.get("chars_preclose") is not None]
            boxes_vals = [d["boxes_preclose"] for d in ds if d.get("boxes_preclose") is not None]
            summary_rows.append(dict(
                task_id=t, arm=a, n=n, wins=wins, win_rate=round(100 * wins / n, 2) if n else 0.0,
                evers=evers, ever_rate=round(100 * evers / n, 2) if n else 0.0,
                abstained=abst, abstain_rate=round(100 * abst / n, 2) if n else 0.0,
                mean_fsc=round(float(np.mean(fscs)), 1) if fscs else None,
                mean_active_tokens=round(float(np.mean(toks)), 1) if toks else 0.0,
                clean_openings=sum(bool(d.get("opening_clean", True)) for d in ds),
                mean_chars_preclose=round(float(np.mean(chars_vals)), 1) if chars_vals else None,
                mean_boxes_preclose=round(float(np.mean(boxes_vals)), 2) if boxes_vals else None,
            ))

        for trt, ctl in [("B3", "B0"), ("B3_always", "B0"), ("B2", "B0"), ("B3", "B2"), ("B3", "B3_always")]:
            diffs = [100.0 * (int(bool(by_task[t][trt][s]["final_success"])) - int(bool(by_task[t][ctl][s]["final_success"]))) for s in common]
            rescues = sum(1 for x in diffs if x > 0)
            regress = sum(1 for x in diffs if x < 0)
            ci = block_bootstrap_ci(diffs)
            pval = exact_sign_flip_p(diffs)
            both_fsc = [
                by_task[t][trt][s]["first_success_chunk"] - by_task[t][ctl][s]["first_success_chunk"]
                for s in common
                if by_task[t][trt][s]["final_success"] and by_task[t][ctl][s]["final_success"]
                and by_task[t][trt][s]["first_success_chunk"] is not None
                and by_task[t][ctl][s]["first_success_chunk"] is not None
            ]
            contrast_rows.append(dict(
                scope=t, contrast=f"{trt}-{ctl}", n=len(common),
                rescues=rescues, regressions=regress,
                delta_pp=round(float(np.mean(diffs)), 2) if diffs else 0.0,
                ci_lo=ci[0], ci_hi=ci[1], p_sign_flip=pval,
                both_win_k=len(both_fsc),
                paired_dfsc=round(float(np.mean(both_fsc)), 1) if both_fsc else None,
            ))

    # Pooled across all paired tasks/seeds
    if tasks and all_paired_seeds:
        for trt, ctl in [("B3", "B0"), ("B3_always", "B0"), ("B2", "B0"), ("B3", "B2"), ("B3", "B3_always")]:
            col_diffs = []
            rescues = regress = 0
            both_fsc = []
            for s in all_paired_seeds:
                sd = []
                for t in tasks:
                    d_pp = 100.0 * (int(bool(by_task[t][trt][s]["final_success"])) - int(bool(by_task[t][ctl][s]["final_success"])))
                    sd.append(d_pp)
                    if d_pp > 0:
                        rescues += 1
                    elif d_pp < 0:
                        regress += 1
                    if (by_task[t][trt][s]["final_success"] and by_task[t][ctl][s]["final_success"]
                            and by_task[t][trt][s]["first_success_chunk"] is not None
                            and by_task[t][ctl][s]["first_success_chunk"] is not None):
                        both_fsc.append(by_task[t][trt][s]["first_success_chunk"] - by_task[t][ctl][s]["first_success_chunk"])
                col_diffs.append(float(np.mean(sd)))
            ci = block_bootstrap_ci(col_diffs)
            pval = exact_sign_flip_p(col_diffs)
            contrast_rows.append(dict(
                scope="ALL", contrast=f"{trt}-{ctl}", n=len(all_paired_seeds) * len(tasks),
                rescues=rescues, regressions=regress,
                delta_pp=round(float(np.mean(col_diffs)), 2),
                ci_lo=ci[0], ci_hi=ci[1], p_sign_flip=pval,
                both_win_k=len(both_fsc),
                paired_dfsc=round(float(np.mean(both_fsc)), 1) if both_fsc else None,
            ))

    for name, rows in [("summary.csv", summary_rows), ("contrasts.csv", contrast_rows)]:
        if rows:
            with (out_dir / name).open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    report = dict(total_files=len(files), tasks=tasks, summary=summary_rows, contrasts=contrast_rows)
    (out_dir / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-icl-v2")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "evidence"
    res = audit(root, out_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))
