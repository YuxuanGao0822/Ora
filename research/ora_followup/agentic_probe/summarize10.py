"""CPU-only auditor & summary generator for followup-10-agentic-probe."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common10 import ARMS, P, REV, SEEDS, TASKS, digest, owned, read, write


def mcnemar_exact(gain: int, loss: int) -> float:
    n = gain + loss
    if n == 0:
        return 1.0
    k = min(gain, loss)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def save_csv(path: Path, rows: list[dict]) -> None:
    assert rows
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarize(tag: str, out_dir: Path) -> None:
    run = owned(P / tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipts = {}
    ep_rows = []
    for task in TASKS:
        for seed in SEEDS:
            for arm in ARMS:
                jid = f"{arm}__{task}__s{seed:02d}"
                r = read(run / "receipts" / f"{jid}.json")
                receipts[(task, seed, arm)] = r
                ep_rows.append({
                    k: r[k]
                    for k in (
                        "id", "task", "seed", "arm", "privileged",
                        "terminal_success", "ever_success", "first_success_chunk",
                        "success_at_first_done", "final_progress", "max_progress",
                        "chunks", "stop_reason", "done_attempts", "folds_executed",
                        "think_turns", "guard_hits", "seconds", "trace_sha256",
                    )
                })
    assert len(receipts) == len(TASKS) * len(SEEDS) * len(ARMS)
    save_csv(out_dir / "episodes.csv", ep_rows)

    summary_rows = []
    contrast_rows = []
    pair_rows = []

    scopes = [(t, [t]) for t in TASKS] + [("ALL_4_TASKS", list(TASKS))]
    for scope_name, task_list in scopes:
        for arm in ARMS:
            items = [receipts[(t, s, arm)] for t in task_list for s in SEEDS]
            base_items = [receipts[(t, s, "base")] for t in task_list for s in SEEDS]
            n = len(items)
            term = sum(x["terminal_success"] for x in items)
            ever = sum(x["ever_success"] for x in items)
            done_fail = sum(
                (not x["terminal_success"]) and x["done_attempts"] > 0 for x in items
            )
            rescued = sum((not b["terminal_success"]) and x["terminal_success"] for x, b in zip(items, base_items))
            regressed = sum(b["terminal_success"] and (not x["terminal_success"]) for x, b in zip(items, base_items))
            summary_rows.append(dict(
                scope=scope_name,
                arm=arm,
                n=n,
                terminal_success=term,
                terminal_rate=round(term / n, 4),
                ever_success=ever,
                ever_rate=round(ever / n, 4),
                done_attempts_total=sum(x["done_attempts"] for x in items),
                folds_total=sum(x["folds_executed"] for x in items),
                done_failed=done_fail,
                rescued_vs_base=rescued,
                regressed_vs_base=regressed,
                mean_final_progress=round(statistics.mean(x["final_progress"] for x in items), 4),
                mean_max_progress=round(statistics.mean(x["max_progress"] for x in items), 4),
                median_chunks=round(statistics.median(x["chunks"] for x in items), 1),
            ))
        for a, b in (("no_done", "base"), ("fold", "base"), ("fold", "no_done"), ("fold_tool", "base"), ("fold_tool", "fold")):
            xa = [receipts[(t, s, a)] for t in task_list for s in SEEDS]
            xb = [receipts[(t, s, b)] for t in task_list for s in SEEDS]
            gain = sum(u["terminal_success"] and not v["terminal_success"] for u, v in zip(xa, xb))
            loss = sum(not u["terminal_success"] and v["terminal_success"] for u, v in zip(xa, xb))
            egain = sum(u["ever_success"] and not v["ever_success"] for u, v in zip(xa, xb))
            eloss = sum(not u["ever_success"] and v["ever_success"] for u, v in zip(xa, xb))
            contrast_rows.append(dict(
                scope=scope_name,
                contrast=f"{a}_vs_{b}",
                n=len(xa),
                term_a=sum(u["terminal_success"] for u in xa),
                term_b=sum(v["terminal_success"] for v in xb),
                gain=gain,
                loss=loss,
                mcnemar_p=round(mcnemar_exact(gain, loss), 6),
                ever_gain=egain,
                ever_loss=eloss,
                ever_mcnemar_p=round(mcnemar_exact(egain, eloss), 6),
                mean_prog_delta=round(statistics.mean(u["final_progress"] - v["final_progress"] for u, v in zip(xa, xb)), 4),
            ))

    for task in TASKS:
        for seed in SEEDS:
            row = dict(task=task, seed=seed)
            for arm in ARMS:
                r = receipts[(task, seed, arm)]
                row[f"{arm}_term"] = int(r["terminal_success"])
                row[f"{arm}_ever"] = int(r["ever_success"])
                row[f"{arm}_prog"] = round(r["final_progress"], 4)
                row[f"{arm}_chunks"] = r["chunks"]
                row[f"{arm}_reason"] = r["stop_reason"]
                row[f"{arm}_folds"] = r["folds_executed"]
            pair_rows.append(row)

    save_csv(out_dir / "summary.csv", summary_rows)
    save_csv(out_dir / "contrasts.csv", contrast_rows)
    save_csv(out_dir / "pairs.csv", pair_rows)

    manifest = dict(
        revision=REV,
        tag=tag,
        episodes=len(ep_rows),
        files={p.name: digest(p) for p in sorted(out_dir.iterdir()) if p.is_file()},
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("SUMMARY_OK", out_dir, len(ep_rows))
    for r in summary_rows:
        if r["scope"] == "ALL_4_TASKS":
            print(
                f"ALL | {r['arm']:9s} | term={r['terminal_success']:2d}/{r['n']} ({r['terminal_rate']:.1%}) "
                f"| ever={r['ever_success']:2d}/{r['n']} | prog={r['mean_final_progress']:.3f} "
                f"| +{r['rescued_vs_base']}/-{r['regressed_vs_base']} vs base | med_chunks={r['median_chunks']}"
            )


if __name__ == "__main__":
    summarize(sys.argv[1], Path(sys.argv[2]))
