"""Offline audit of a stopped frozen study. Never impute or schedule missing episodes."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import re
import sys

import numpy as np

from .experience_bank import TIERS
from .report import ARMS, COLUMNS, CONTRASTS, avg, comparison, export_card, overlay_support, read, resamples, write


def uncertainty_by_seed(rows, arm, ref):
    """Resample seed columns shared across tasks and keep the incomplete task's mask."""
    columns = defaultdict(list)
    for g in rows:
        columns[g[arm]["seed"]].append(int(g[arm]["final_success"]) - int(g[ref]["final_success"]))
    w = resamples(len(columns))
    blocks = [columns[i] for i in sorted(columns)]
    delta = (w @ np.array(list(map(sum, blocks)))) / (w @ np.array(list(map(len, blocks))))
    # Sensitivity to sign symmetry of the paired seed totals. Enumerate signs via counts.
    counts = Counter({0: 1})
    observed = sum(map(sum, blocks))
    for effect in map(sum, blocks):
        following = Counter()
        for total, weight in counts.items():
            following[total + effect] += weight
            following[total - effect] += weight
        counts = following
    tail = sum(v for k, v in counts.items() if abs(k) >= abs(observed))
    lo, hi = np.quantile(delta, [.025, .975])
    return lo, hi, tail / 2**len(blocks)


def contrast(group, rows, arm, ref):
    pairs = [(g[arm], g[ref]) for g in rows]
    m = comparison(pairs, len(pairs), TIERS.get(group))
    # Only use the seed-column CI across tasks; within a task each seed is one pair.
    out = {k: m[k] for k in ("n", "wins", "losses", "both", "neither", "delta_s", "delta_ever",
                              "first_success_chunk", "time_to_first_success_s", "regrasp_count")}
    lo, hi, p = uncertainty_by_seed(rows, arm, ref)
    return dict(group=group, arm=arm, ref=ref, **out, seed_lo=lo, seed_hi=hi, p_sign_flip=p,
                p_exact=m["p_exact"] if group in TIERS else None,
                same_first_fsq=sum(x["first_action"] == y["first_action"] for x, y in pairs),
                same_prefix=sum(x["prefix"] == y["prefix"] for x, y in pairs))


def diagnostics(row, base, root):
    opening = row["opening_think"].partition("</think>")[0] if row["opening_kind"] == "text" else None
    checks = re.findall(r"^Check \(inferred\) \| (.*)$", row["prefix"], re.M)
    trace = json.loads((root / "chunk_log" / row["raw"]).read_text())
    last_hit = max((x["chunk"] for x in trace if x["success"]), default=None)
    # Count explicit wording only. Withdrawal and neutral-pose plans are not completion claims.
    text = row["final_think"].lower()
    claim = None
    if row["task_id"] == "sort_nuts_and_bolts":
        claim = bool(re.search(r"clear of loose nuts and bolts|fasteners are (?:now )?(?:separated|in )"
                               r"|bolts and nuts are (?:now )?separated", text))
    if row["task_id"] == "hang_mug_on_mug_rack":
        claim = bool(re.search(r"(?:both|all (?:three|two)) mugs are (?:now )?hanging", text))
    return dict(chunks_logged=len(trace), last_hit=last_hit, explicit_wording=claim,
                chars_preclose=len(opening) if opening is not None else None,
                boxes_preclose=opening.count("bbox_2d") if opening is not None else None,
                repeated_check=len(set(checks)) < len(checks), check_count=len(checks),
                same_first_B0=row["first_action"] == base["first_action"] if base else None,
                final_text=row["final_think"], prefix=row["prefix"], opening=row["opening_think"])


def mechanisms(task, groups, arm, bank):
    rows = [g[arm] for g in groups]
    hits = Counter(i for r in rows for i in r["hit_ids"])
    top, count = hits.most_common(1)[0] if hits else ("", 0)
    unique = Counter(c["lesson"].strip().lower().rstrip("?.") for c in bank)
    scores = [v for r in rows for v in r["hit_scores"]]
    common = ["prefix_tokens", "retrieval_ms", "prefill_ms", "reasoning_tokens",
              "regrasp_count", "wall_s", "chars_preclose", "boxes_preclose", "prompt_updates"]
    sums = ("final_success", "ever_success", "done", "immediate_close", "opening_clean",
            "same_first_B0", "repeated_check")
    failed = [r for r in rows if not r["final_success"]]
    return dict(task=task, arm=arm, n=len(rows), **{k: sum(r[k] for r in rows) for k in sums},
                limits=sum(r["termination"] == "token_limit" for r in rows),
                **{k: avg(r[k] for r in rows) for k in common},
                wording_on_failures=sum(bool(r["explicit_wording"]) for r in failed)
                if any(r["explicit_wording"] is not None for r in rows) else None,
                top_card=top, top_hits=count, coverage=len(hits), bank_size=len(bank),
                unique_lessons=len(unique), modal_lesson=unique.most_common(1)[0][0],
                modal_count=max(unique.values()), score_min=min(scores, default=None),
                score_max=max(scores, default=None), score_span=avg(max(r["hit_scores"])-min(r["hit_scores"])
                                                                  for r in rows if r["hit_scores"]),
                mean_length_gap=avg(abs(r["prefix_tokens"]-r["target_tokens"]) for r in rows),
                progress={k: avg(r["progress"].get(k) for r in rows) for k in rows[0]["progress"]})


def audit(root, out):
    out.mkdir(parents=True, exist_ok=True)
    updates = read(root, "rewrite") + read(root, "rewrite-missing")
    support, _ = overlay_support(read(root, "support"), updates)
    write(out, "stopped_support", [{k: r.get(k) for k in COLUMNS} for r in support])
    write(out, "stopped_cards", [export_card(r) for r in support if r["card"]])
    logs = read(root, "query")
    cells = defaultdict(dict)
    for r in logs:
        cells[r["task_id"], r["seed"]][r["arm"]] = r
    matched = {k: g for k, g in sorted(cells.items()) if set(g) == set(ARMS)}
    for r in logs:
        k = r["task_id"], r["seed"]
        r.update(complete=k in matched, **diagnostics(r, cells[k].get("B0"), root))
    details = ("complete", "chunks_logged", "last_hit", "explicit_wording", "chars_preclose",
               "boxes_preclose", "repeated_check", "check_count", "same_first_B0", "opening_kind",
               "prefix", "opening", "final_text")
    write(out, "stopped_query", [{k: r.get(k) for k in COLUMNS + details} for r in logs])
    views, comparisons = [], []
    parts = {t: [g for (task, _), g in matched.items() if t == task] for t in TIERS}
    for t, rows in parts.items():
        if rows:
            path = root / "banks" / "support-v2" / (t + ".jsonl")
            bank = [json.loads(line) for line in path.read_text().splitlines()]
            views.extend(mechanisms(t, rows, arm, bank) for arm in ARMS)
    parts["complete_tasks"] = [g for (t, s), g in matched.items() if len(parts[t]) == 20]
    parts["tier1"] = [g for (t, s), g in matched.items() if TIERS[t] == 1]
    parts["all_matched"] = list(matched.values())
    for name, rows in parts.items():
        if rows:
            comparisons.extend(contrast(name, rows, a, b) for a, b in CONTRASTS)
    tests = sorted((r for r in comparisons if r["p_exact"] is not None), key=lambda r: r["p_exact"])
    prev = 0.
    for i, r in enumerate(tests):
        prev = min(1., max(prev, (len(tests)-i)*r["p_exact"]))
        r["p_holm"] = prev
    write(out, "stopped_contrasts", comparisons)
    write(out, "stopped_mechanisms", views)
    flips = []
    for (t, seed), group in matched.items():
        a, _, c, d = [group[k] for k in ARMS]
        flips.append(dict(task=t, seed=seed, **{k: int(g["final_success"]) for k, g in group.items()},
                          delta=int(d["final_success"])-int(a["final_success"]),
                          outcome_match=c["hit_outcomes"] == d["hit_outcomes"],
                          target_match=c["target_ids"] == d["hit_ids"],
                          overlap=len(set(c["hit_ids"]) & set(d["hit_ids"])),
                          length_gap=abs(c["prefix_tokens"]-d["prefix_tokens"]),
                          B3_first=d["first_success_chunk"], B0_first=a["first_success_chunk"],
                          B3_last=d["last_hit"], B3_end=d["termination"]))
    write(out, "stopped_pairs", flips)
    print(len(logs), "queries,", len(flips), "fully paired,", sum(x["chunks_logged"] for x in logs), "chunks")


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
