"""Read only the Step 1 runtime; export matched diagnostics on Amax."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics as st
import sys

import numpy as np

from .opening_probe_spec import ARMS, SEEDS, TASKS


def read(path):
    return json.loads(path.read_text())


def csv_write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def mean(values):
    values = [v for v in values if v is not None]
    return st.mean(values) if values else None


def median(values):
    values = [v for v in values if v is not None]
    return st.median(values) if values else None


def opening_sample(row, tok, stop_id):
    # Counting strips the first turn for V1 comparability. A literal sample
    # must decode the trace again: stripping before concatenation loses the
    # generated leading space after P1 (and fabricates e.g. "I'llsort").
    ids = [i for i in row["trace"][0]["ids"][1:] if i != stop_id]
    generated = tok.decode(ids, skip_special_tokens=False)
    return dict(task_id=row["task_id"], seed=row["seed"], arm=row["arm"], prefix=row["prefix"],
                generated_first250=generated[:250],
                actual_think_first250=(row["prefix"] + generated)[:250])


def audit(root, out):
    manifest = read(root / "manifest.json")
    rows = [dict(read(p), raw=str(p.relative_to(root))) for p in sorted((root / "episodes").glob("*/*.json"))]
    cells = {(r["task_id"], r["seed"], r["arm"]): r for r in rows}
    expected = {(t, s, a) for t in TASKS for s in SEEDS for a in ARMS}
    if len(rows) != 600 or set(cells) != expected:
        raise RuntimeError(f"Incomplete/duplicate probe: {len(rows)} rows, {len(cells)} unique cells")
    for row in rows:
        if row["sha"] != manifest["sha"] or not row["reset"] or row["total_chunks"] not in (0, 1):
            raise RuntimeError(f"Revision/reset/chunk failure: {row['raw']}")
        base = cells[row["task_id"], row["seed"], "P0"]
        row["initial_match_P0"] = all(row[k] == base[k] for k in
                                             ("prompt", "initial_state", "initial_image_sha256"))
        if not row["initial_match_P0"]:
            raise RuntimeError(f"Unmatched initial scene: {row['raw']}")
        paired = len(row["first_action"]) == len(base["first_action"]) == 5
        row["first_fsq_diff"] = row["first_action"] != base["first_action"] if paired else None
        row["action_l2"] = None
        row["action_rmse"] = None
        if paired:
            x, y = np.asarray(row["decoded_action"]), np.asarray(base["decoded_action"])
            if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise RuntimeError("Invalid decoded action shape/values")
            row["action_l2"] = float(np.linalg.norm(x-y))
            row["action_rmse"] = float(np.sqrt(np.mean((x-y)**2)))
        row["prepared_input_tokens"] = row["trace"][0]["prepared_input_tokens"]
        row["prepared_input_delta_P0"] = row["prepared_input_tokens"] - base["trace"][0]["prepared_input_tokens"]
    columns = ("task_id", "seed", "arm", "sha", "raw", "policy_seed", "opening_kind", "opening_clean",
               "immediate_close", "truncated", "closed_think", "chars_preclose", "boxes_preclose",
               "first_fsq_diff", "action_l2", "action_rmse", "first_action", "decoded_action",
               "prefix_tokens", "suffix_tokens", "note_tokens", "user_prompt_token_delta",
               "prepared_input_tokens", "prepared_input_delta_P0", "prefill_ms", "total_chunks",
               "reset", "initial_match_P0", "reset_open", "reset_close", "error", "wall_s",
               "prompt", "effective_prompt", "prefix", "suffix", "opening_think", "trace")
    csv_write(out / "episodes.csv", [{k: r[k] for k in columns} for r in rows])
    summaries = []
    for task in (*TASKS, "all"):
        for arm in ARMS:
            group = [r for r in rows if (task == "all" or r["task_id"] == task) and r["arm"] == arm]
            sums = dict(task_id=task, arm=arm, n=len(group))
            for field in ("opening_clean", "immediate_close", "truncated", "closed_think"):
                sums[field + "_rate"] = mean(r[field] for r in group)
            sums["chars_n"] = sum(r["chars_preclose"] is not None for r in group)
            for field in ("chars_preclose", "boxes_preclose", "prefill_ms", "prefix_tokens", "suffix_tokens",
                          "note_tokens", "prepared_input_delta_P0"):
                sums[field + "_mean"] = mean(r[field] for r in group)
                sums[field + "_median"] = median(r[field] for r in group)
            sums["bbox_ge10_rate"] = mean(r["boxes_preclose"] >= 10 if r["boxes_preclose"] is not None
                                            else None for r in group)
            sums["action_pairs_n"] = sum(r["first_fsq_diff"] is not None for r in group)
            sums["first_fsq_diff_rate"] = mean(r["first_fsq_diff"] for r in group)
            sums["action_l2_median"] = median(r["action_l2"] for r in group)
            sums["action_rmse_median"] = median(r["action_rmse"] for r in group)
            base = [cells[r["task_id"], r["seed"], "P0"] for r in group]
            sums["preclose_text_equal_n"] = sum(r["opening_new_before_close"] == b["opening_new_before_close"]
                                                for r, b in zip(group, base))
            sums["opening_token_ids_equal_n"] = sum(r["trace"][0]["ids"] == b["trace"][0]["ids"]
                                                    for r, b in zip(group, base))
            for field in ("chars_preclose", "boxes_preclose"):
                diffs = [r[field]-b[field] for r, b in zip(group, base)
                         if r[field] is not None and b[field] is not None]
                sums[field + "_paired_delta_mean"] = mean(diffs)
                sums[field + "_paired_abs_delta_median"] = median(map(abs, diffs))
            summaries.append(sums)
    csv_write(out / "summary.csv", summaries)
    csv_write(out / "token_audit.csv", read(root / "token_audit.json"))
    contrasts = []
    for task in (*TASKS, "all"):
        for treatment, control in (("P3", "P2"), ("P5", "P4")):
            group = [r for r in rows if (task == "all" or r["task_id"] == task) and r["arm"] == treatment]
            pairs = [(r, cells[r["task_id"], r["seed"], control]) for r in group]
            actions = [(r, b) for r, b in pairs if len(r["first_action"]) == len(b["first_action"]) == 5]
            contrasts.append(dict(task_id=task, treatment=treatment, control=control, n=len(pairs),
                                  chars_delta_mean=mean(r["chars_preclose"]-b["chars_preclose"] for r, b in pairs
                                                       if r["chars_preclose"] is not None and b["chars_preclose"] is not None),
                                  boxes_delta_mean=mean(r["boxes_preclose"]-b["boxes_preclose"] for r, b in pairs
                                                       if r["boxes_preclose"] is not None and b["boxes_preclose"] is not None),
                                  action_pairs_n=len(actions),
                                  first_fsq_diff_rate=mean(r["first_action"] != b["first_action"] for r, b in actions),
                                  action_l2_median=median(float(np.linalg.norm(np.asarray(r["decoded_action"])
                                                                             - np.asarray(b["decoded_action"])))
                                                          for r, b in actions)))
    csv_write(out / "within_channel.csv", contrasts)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(manifest["model"], local_files_only=True)
    stop_id, = tok.encode("<|im_end|>", add_special_tokens=False)
    samples = []
    for task in TASKS:
        for arm in ARMS:
            row = cells[task, 2100, arm]
            samples.append(opening_sample(row, tok, stop_id))
    csv_write(out / "samples.csv", samples)
    checks = dict(episodes=len(rows), sha=manifest["sha"], resets=sum(r["reset"] for r in rows),
                  physical_chunks=sum(r["total_chunks"] for r in rows),
                  fsq_blocks=sum(len(r["first_action"]) == 5 for r in rows),
                  freeze=read(root / "freeze_check.json"), gpu=read(root / "gpu_after.json"))
    (out / "audit.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    for row in summaries:
        print(json.dumps(row, ensure_ascii=False))
    for row in samples:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
