"""Validate the standalone 2.2M Memless-BC Dev cohort. No simulator imports."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re


PLAN = "252d78f338f6f56d8a3ccbbb8afb941e1d6813ac744090fe6f448f103fb9ef1b"
SEEDS = [*range(2200, 2213), *range(2214, 2221)]
START = 2_200_000.
DT = START + .002 - START
OLD = 2_000_000. + .002 - 2_000_000.
CHECK = ("initial_image_sha256", "initial_state", "opening_think", "first_action_tokens",
         "arm_path", "regrasp", "motion", "clock_end", "physical_first_s", "ever_success",
         "first_success_chunk", "sustained_success_chunk", "final_success", "underflows")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, tag):
    if not ok:
        raise ValueError(tag)


def grid(seconds):
    # Only first-hit durations can be null. Test exact integer multiples.
    matches = [name for name, dt in (("old", OLD), ("new", DT)) if round(seconds / dt) * dt == seconds]
    return matches[0] if len(matches) == 1 else "other"


def attempt(a, tag, seed):
    require(a["reset"] is True and a["attempt_tag"] == tag, (seed, tag))
    require(a["clock_start"] == START and a["clock_dt"] == DT
            and START < a["clock_end"] < 2**22 and grid(a["clock_end"] - START) == "new", seed)
    require(a["total_chunks"] == 768 and a["termination"] == "chunk_budget", seed)
    require(len(a["initial_image_sha256"]) == 3 and all(
        re.fullmatch("[a-f0-9]{64}", h) for h in a["initial_image_sha256"]), seed)
    require(len(a["initial_state"]) == 20 and all(map(math.isfinite, a["initial_state"])), seed)
    require(a["mem_info"] is None and a["latent_sha256"] is None
            and len(a["first_action_tokens"]) == 5, seed)
    t = a["physical_first_s"]
    require(isinstance(a["final_success"], bool) and (not a["final_success"] or a["ever_success"])
            and (t is not None) == a["ever_success"] == (a["first_success_chunk"] is not None), seed)
    if t is not None:
        require(0 < t <= a["clock_end"] - START and 1 <= a["first_success_chunk"] <= 768
                and grid(t) == "new", seed)
    return {k: a[k] for k in ("clock_start", "clock_end", "total_chunks", "physical_first_s",
                              "first_success_chunk", "ever_success", "final_success", "underflows")}


def audit(root):
    src = root / "scratch/clock_robustness_memless_e2e_grid21"
    require(digest(src / "plan.json") == PLAN, "Run plan drift")
    plan = json.loads((src / "plan.json").read_text())
    require(plan["seeds"] == SEEDS and plan["clock"] == START and plan["dt"] == DT
            and plan["model"] == "w411_memless_fail" and plan["split"] == "dev", "Wrong cohort")
    require({f.name for f in src.glob("seed-*.json")} == {f"seed-{s}.json" for s in SEEDS},
            "Expected the exact 20 Dev records")
    for name, h in plan["checkpoint_sha256"].items():
        require(digest(root / "checkpoints" / plan["model"] / "final" / name) == h, name)
    rows, mismatches = [], {}
    for seed in SEEDS:
        path = src / f"seed-{seed}.json"
        history = root / "arena_a_retry/w411_memless_fail_dev" / path.name
        require(digest(history) == plan["historical_rows_sha256"][str(seed)], seed)
        r = json.loads(path.read_text())
        require(r["seed"] == seed and r["plan_sha256"] == PLAN and r["reset"] is True
                and r["task_id"] == plan["task"] and r["model_name"] == plan["model"]
                and all(r[k] == plan[k] for k in ("split", "decoding", "sha")), seed)
        require(all(r[k] is None for k in ("attempt2_failmem", "attempt2_randfail", "attempt2_mean")), seed)
        a, b = r["attempt1"], r["attempt2_empty"]
        first = attempt(a, "attempt1_empty", seed)
        require((b is None) == first["final_success"], seed)
        retry = None
        if b is not None:
            retry = attempt(b, "attempt2_empty", seed)
            require(a["initial_image_sha256"] == b["initial_image_sha256"]
                    and a["initial_state"] == b["initial_state"], seed)
            diff = [k for k in CHECK if a[k] != b[k]]
            if diff:
                mismatches[seed] = diff
        rows.append(dict(seed=seed, row_sha256=digest(path), attempt1=first, attempt2_empty=retry))
    wins = sum(r["attempt1"]["final_success"] for r in rows)
    retries = [r["attempt2_empty"] for r in rows if r["attempt2_empty"] is not None]
    recovered = sum(a["final_success"] for a in retries)
    attempts = [r["attempt1"] for r in rows] + retries
    nonnull = [a["physical_first_s"] for a in attempts if a["physical_first_s"] is not None]
    return dict(clock_version="clock_v1_high_epoch", plan_sha256=PLAN, sha=plan["sha"],
                split=plan["split"], model=plan["model"], clock_start=START, dt=DT,
                checkpoint_sha256=plan["checkpoint_sha256"], n_seeds=len(rows), excluded=[],
                n_attempts=len(attempts), attempt1_wins=wins, n_empty=len(retries), empty_wins=recovered,
                total_wins=wins + recovered, empty_checked_fields=CHECK, empty_mismatches=mismatches,
                physical_first_s_grid={k: sum(grid(t) == k for t in nonnull) for k in ("old", "new", "other")},
                physical_first_s_null=len(attempts) - len(nonnull), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = audit(Path(os.environ["ORA_RUNTIME"]) / "lifelong-wave4-mem")
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
