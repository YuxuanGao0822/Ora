"""Offline Step 4 audit; run on Amax after all workers release their cards."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from .audit_ceiling import effect, require
from .audit_opening_probe import csv_write, mean, median
from .lifelong_runner import completion
from .video_pilot import ARMS, SEEDS, TASKS, digest, read, select

CONTRASTS = (("D2", "D0"), ("D2", "D1"), ("D1", "D0"))
EFFICIENCY = ("first_success_chunk", "sustained_success_chunk", "time_to_first_success_s")


def reset_check(row):
    opened, closed = row["reset_open"], row["reset_close"]
    require(row["reset"] and opened["fresh"] and closed["released"], "Reset flag failed")
    require(opened["kv_layers"] == 8 and opened["kv_lengths"] == [0]*8 and opened["gdn_layers"] == 24,
            "Wrong fresh cache layout")
    require(not any(opened[k] for k in ("turn", "resident_tokens", "next_position", "conv_initialized",
                                       "recurrent_initialized", "previous_state", "previous_action")),
            "Residual state at episode start")
    require(opened["repeat_slot"] == 4 and opened["next_temperature"] is None
            and opened["last_base_temperature"] is None, "Residual sampling/guard state")
    final = closed["final"]
    require(final["kv_layers"] == 8 and final["gdn_layers"] == 24 and
            final["kv_lengths"] == [final["resident_tokens"]]*8, "Final cache inconsistent")


def audit(root, out):
    manifest, gate = read(root / "manifest.json"), read(root / "stage_a_gate.json")
    bank = read(root / "bank/index.json")
    require(gate["passed"] and gate["sha"] == manifest["sha"] and len(bank) == 10,
            "Stage A failed or wrong bank size/SHA")
    require(digest(root / "bank/index.json") == gate["bank_index_sha256"], "Bank index changed")
    for b in bank:
        require(b["final_success"] and 1000 <= b["seed"] <= 1019 and b["sha"] == manifest["sha"],
                "Invalid source experience")
        require(digest(Path(b["source"])) == b["source_sha256"] and read(Path(b["source"]))["final_success"],
                "Historical support provenance mismatch")
        require(digest(root / b["video_path"]) == b["video_sha256"], "Video bytes changed")
        reset_check(b)
        with np.load(root / b["video_path"], allow_pickle=False) as pack:
            frames = pack["frames"]
            require(frames.dtype == np.uint8 and frames.ndim == 4 and frames.shape[1] == 3
                    and len(frames) == b["video_frames"] == b["total_chunks"] <= b["chunk_cap"]
                    and float(pack["fps"]) == 6., "Frame pack mismatch")
    require(all(sum(b["task_id"] == t for b in bank) == 5 for t in TASKS), "Wrong per-task bank count")
    smoke = [read(root / "smoke" / task / "D2-9000.json") for task in TASKS]
    for row in smoke:
        reset_check(row)
        require(row["sha"] == manifest["sha"] and row["opening_clean"] and row["total_chunks"] == 24
                and row["termination"] == "chunk_budget", "Invalid smoke episode")
    rows = [dict(read(p), raw=str(p.relative_to(root))) for p in sorted((root / "episodes").glob("*/*.json"))]
    cells = {(r["task_id"], r["seed"], r["arm"]): r for r in rows}
    expected = {(t,s,a) for t in TASKS for s in SEEDS for a in ARMS}
    require(len(rows) == len(cells) == 60 and set(cells) == expected, "Incomplete/duplicate 60-cell pilot")
    require(len(manifest["rows"]) == 60 and {(r["task_id"],r["seed"],r["arm"]) for r in manifest["rows"]} == expected,
            "Manifest matrix mismatch")
    for row in rows:
        require(row["sha"] == manifest["sha"] and row["policy_seed"] == 0
                and row["split"] == "episodes" and row["budget"] == 768, "SHA/seed/budget mismatch")
        trace = read(root / "chunk_log" / row["raw"])
        require(len(trace) == row["total_chunks"] <= 768 and [x["chunk"] for x in trace] == list(range(1,len(trace)+1)),
                "Chunk log mismatch")
        require(row["termination"] in ("task_done", "chunk_budget", "token_limit"), "Invalid termination")
        if row["termination"] == "chunk_budget":
            require(len(trace) == 768, "Premature budget termination")
        for field in ("wall_s", "physical_s"):
            times = [x[field] for x in trace]
            require(all(np.isfinite(x) and x >= 0 for x in times) and times == sorted(times), "Invalid chunk times")
        comp = completion(trace, row["termination"] == "token_limit")
        if not trace and row["termination"] == "task_done":
            comp["final_success"] = row["initial_success"]
        require(all(row[k] == v for k,v in comp.items()), "Success disagrees with completed chunk metrics")
        reset_check(row)
        base = cells[row["task_id"], row["seed"], "D0"]
        require(all(row[k] == base[k] for k in ("prompt", "initial_state", "initial_image_sha256")),
                "Paired initial state/image mismatch")
        require(len(row["initial_state"]) == 20 and len(row["initial_image_sha256"]) == 3, "Missing initial observation")
        if row["arm"] == "D0":
            require(row["video"] is None and row["demo_path"] is None and row["retrieval"] is None,
                    "D0 contaminated by video")
        else:
            chosen, retrieval = select(bank, row["task_id"], row["arm"], row["key"])
            require(all(retrieval[k] == row["retrieval"][k] for k in retrieval if k != "scores")
                    and np.allclose(retrieval["scores"], row["retrieval"]["scores"], atol=1e-6, rtol=1e-6)
                    and chosen["video_path"] == row["demo_path"]
                    and chosen["video_sha256"] == row["demo_sha256"], "Visual retrieval does not replay")
            v = row["video"]
            require(v["effective_prompt"] == row["prompt"]+"\nfollow the demo" and v["checkpoint_eviction"]
                    and 0 < v["video_tokens"] <= v["video_token_budget"] == 6144, "Wrong video intervention")
            segments = v["segments"]
            require(any(s["evict"] for s in segments) and segments[-1]["chat"]
                    and not segments[-1]["evict"] and not segments[-1]["prefill"], "Missing native video lifetime partition")
            require(all(s["prefill"] for s in segments[:-1]) and len({s["base"] for s in segments}) == 1,
                    "Prefix segments not fed with fixed base")
            require(all(s["before"] == s["after"] for s in segments if s["evict"])
                    and all(s["kv_lengths"] == [s["after"]]*8 for s in segments), "Eviction/KV-length mismatch")
        row["mentions_demo"] = bool(re.search(r"\b(demo(?:nstration)?|video|clip|example)\b", row["opening_think"], re.I))
        row["video_tokens"] = row["video"]["video_tokens"] if row["video"] else 0
        row["resident_after_chat"] = row["video"]["resident_after_chat"] if row["video"] else None
        row["resident_after_prefill"] = row["video"]["resident_after_prefill"] if row["video"] else None
        row["video_prefill_ms"] = row["video"]["video_prefill_ms"] if row["video"] else 0.
        row["opening_chat_ms"] = row["video"]["opening_chat_ms"] if row["video"] else None
        row["sampled_frames"] = row["video"]["plan"]["frames"] if row["video"] else 0
        row["source_frames"] = row["video"]["source_frames"] if row["video"] else 0
        row["sampled_fps"] = row["sampled_frames"] / row["video"]["duration"] if row["video"] else None
    before, after = read(root / "frozen_before.json"), read(root / "frozen_after.json")
    freeze, gpu = read(root / "freeze_check.json"), read(root / "gpu_after.json")
    require(before and before == after and freeze == dict(unchanged=True, differences=[]), "Frozen inputs changed")
    require(gpu["restored"] and all(gpu["memory_mib"][str(g)] == 79872 for g in (1,3,4,5,6)), "Cards not restored")
    require(read(root / "stage-a-card-exits.json") == read(root / "stage-b-card-exits.json") == [0]*5,
            "Nonzero card exit")
    logs = [p for p in (root / "logs").glob("stage-*-gpu*.log")]
    errors = [str(p) for p in logs if re.search(r"CUDA out of memory|OutOfMemoryError|Traceback", p.read_text())]
    require(not errors, f"Runtime errors in GPU logs: {errors}")
    summary, contrasts, pairs = [], [], []
    for group, tasks in [(t,(t,)) for t in TASKS]+[("all", TASKS)]:
        for arm in ARMS:
            part = [r for r in rows if r["task_id"] in tasks and r["arm"] == arm]
            s = dict(group=group, arm=arm, n=len(part))
            for field in ("final_success", "ever_success", "opening_clean", "mentions_demo", "truncated"):
                s[field+"_count"] = sum(r[field] for r in part)
                s[field+"_rate"] = mean(r[field] for r in part)
            s["token_limit_count"] = sum(r["termination"] == "token_limit" for r in part)
            s["task_done_count"] = sum(r["termination"] == "task_done" for r in part)
            s["unsuccessful_done_count"] = sum(r["termination"] == "task_done" and not r["final_success"] for r in part)
            s["ever_not_final_count"] = sum(r["ever_success"] and not r["final_success"] for r in part)
            for field in ("video_tokens", "resident_after_chat", "resident_after_prefill", "video_prefill_ms",
                          "opening_chat_ms", "peak_gib", "wall_s", "total_chunks", "sampled_frames", "sampled_fps"):
                s[field+"_mean"] = mean(r[field] for r in part)
                s[field+"_median"] = median(r[field] for r in part)
            summary.append(s)
        for arm, ref in CONTRASTS:
            paired = [(cells[t,s,arm], cells[t,s,ref]) for t in tasks for s in SEEDS]
            c = dict(group=group, arm=arm, ref=ref, n=len(paired),
                     rescue=sum(a["final_success"] and not b["final_success"] for a,b in paired),
                     degrade=sum(b["final_success"] and not a["final_success"] for a,b in paired),
                     common_success=sum(a["final_success"] and b["final_success"] for a,b in paired))
            for field in ("final_success", "ever_success", *EFFICIENCY):
                values = np.full((len(tasks), len(SEEDS)), np.nan)
                for i,t in enumerate(tasks):
                    for j,s in enumerate(SEEDS):
                        a,b = cells[t,s,arm], cells[t,s,ref]
                        if field in EFFICIENCY and not (a["final_success"] and b["final_success"]):
                            continue
                        if a[field] is not None and b[field] is not None:
                            values[i,j] = float(a[field])-float(b[field])
                c.update({field+"_"+k:v for k,v in effect(values).items()})
            contrasts.append(c)
    previous = 0.
    for i,c in enumerate(sorted(contrasts, key=lambda c:c["final_success_p_sign_flip"])):
        previous = min(1., max(previous, (len(contrasts)-i)*c["final_success_p_sign_flip"]))
        c["final_success_p_holm9"] = previous
    for task in TASKS:
        for seed in SEEDS:
            p = dict(task_id=task, seed=seed)
            for arm in ARMS:
                p.update({arm+"_"+f: cells[task,seed,arm][f] for f in
                    ("final_success", "ever_success", "first_success_chunk", "total_chunks", "termination")})
            pairs.append(p)
    success_contrasts = [c for c in contrasts if c["arm"] == "D2"]
    go = all(c["final_success_delta"] >= (.1-1e-12 if c["group"] == "all" else 0.) for c in success_contrasts)
    technical = all(r["opening_clean"] and r["termination"] != "token_limit" for r in rows)
    decision = "Go：扩大独立种子验证" if go and technical else "No-Go：当前配置不进入扩大验证"
    checks = dict(episodes=60, resets=60, initial_matches=60, paired_task_seeds=20, seed_blocks=10,
                  sha=manifest["sha"], stage_a_gate=gate, bank_entries=10, frozen_files=len(before),
                  freeze=freeze, gpu=gpu, bootstrap_draws=20000, bootstrap_seed=20261224,
                  technical_pass=technical, decision=decision,
                  inference="Exploratory shared-seed block bootstrap and exact two-sided sign-flip; Holm 9 final-success contrasts",
                  efficiency_scope="joint final-success subset, outcome conditioned; empty draws excluded and counted",
                  verification="Internal-consistency audit; no independent replication of 60 episodes")
    repo = Path(__file__).resolve().parents[3]
    runtime_paths = ["ora", "serving", "research/ora_sim/hf_session.py",
                     "research/lifelong_memory/icl/video_content.py", "research/lifelong_memory/icl/video_pilot.py",
                     "research/lifelong_memory/icl/cot_injector.py", "research/lifelong_memory/policy.py",
                     "research/lifelong_memory/icl/experience_retriever.py",
                     "research/lifelong_memory/icl/lifelong_runner.py", "research/lifelong_memory/icl/opening_probe.py"]
    diff = subprocess.check_output(["git", "-C", repo, "diff", manifest["sha"], "HEAD", "--", *runtime_paths], text=True)
    require(not diff, "Runtime code changed between rollout and audit checkout")
    checks.update(audit_sha=subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip(),
                  runtime_code_unchanged_since_rollouts=True,
                  frozen_before_sha256=digest(root / "frozen_before.json"),
                  frozen_after_sha256=digest(root / "frozen_after.json"))
    out.mkdir(parents=True, exist_ok=True)
    episodes = [{k:v for k,v in r.items() if k not in ("trace", "key")} for r in rows]
    excerpts = [{k:r[k] for k in ("task_id", "seed", "arm", "demo_path", "opening_think", "opening_kind",
                "opening_clean", "mentions_demo", "video_tokens", "resident_after_prefill", "resident_after_chat",
                "video_prefill_ms", "opening_chat_ms", "sampled_frames", "source_frames", "sampled_fps")} for r in rows]
    bank_rows = [{k:b[k] for k in ("task_id", "seed", "source", "source_sha256", "sha", "chunk_cap", "total_chunks",
                 "final_success", "first_success_chunk", "sustained_success_chunk", "video_path", "video_sha256", "video_frames")}
                 for b in bank]
    for name, table in dict(episodes=episodes, summary=summary, contrasts=contrasts, pairs=pairs,
                            openings=excerpts, bank=bank_rows,
                            smoke=[{k:v for k,v in r.items() if k not in ("trace", "key")} for r in smoke]).items():
        csv_write(out / f"{name}.csv", table)
        (out / f"{name}.json").write_text(json.dumps(table, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    (out / "audit.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(dict(checks=checks, summary=summary, contrasts=contrasts), ensure_ascii=False, indent=2))
    return checks


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
