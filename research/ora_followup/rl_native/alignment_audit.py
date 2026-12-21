"""Join independent replay controls by actual decisions; no model or simulator imports."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import os
import time
import re

P = Path("/data1/workspace/gaoyuxuan2/ora-runtime/followup-05-rl-native")
REPO = P / "src"
HASHES = {}


def data(path, expected=None):
    assert path.resolve(strict=True) == path and path.is_relative_to(P)
    b = path.read_bytes()
    h = sha256(b).hexdigest()
    assert expected is None or expected == h, path.name
    HASHES[str(path.relative_to(P))] = h
    return b


def rows(path, expected):
    return [json.loads(line) for line in data(path, expected).splitlines()]


def dump(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def csv_file(path, items):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def stat(measurement, subset, items):
    finite = [x["abs_diff"] for x in items if not x["missing"]]
    exact_kl = [x["kl_to_ref"] for x in items if x["kl_to_ref"] is not None]
    k3 = [x["k3"] for x in items if x["k3"] is not None]
    n = len(items)
    avg = lambda xs: statistics.mean(xs) if xs else None
    assert all(x["missing"] == (x["abs_diff"] is None) for x in items)
    return dict(mode=measurement, subset=subset, n=n, dropped_sample=n-len(finite),
                changed_support=sum(not x["support_equal"] for x in items),
                infinite_forward_kl=n-len(exact_kl),
                mean_abs_diff=avg(finite) if n == len(finite) else None,
                max_abs_diff=max(finite) if len(finite) == n and n else None,
                finite_only_mean_abs_diff=avg(finite), finite_only_max_abs_diff=max(finite, default=None),
                finite_only_median_abs_diff=statistics.median(finite) if finite else None,
                finite_only_k3=avg(k3), mean_k3=avg(k3) if n == len(k3) else None,
                mean_forward_kl=avg(exact_kl) if n == len(exact_kl) else None,
                entropy=avg([x["old_entropy"] for x in items]),
                replay_entropy=avg([x["entropy"] for x in items]))


def main(sha, tokenwise, teacher):
    assert __debug__ and os.geteuid() and sys.flags.isolated and Path.cwd() == P
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and shutil.disk_usage(P).free >= 200 << 30
    assert subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip() == sha
    modes = ("tokenwise", "teacher")
    summaries, scores, turns = {}, {}, {}
    for mode, path in zip(modes, (P / tokenwise, P / teacher), strict=True):
        assert path.parent == P and re.fullmatch(r"replay-" + mode + "-[0-9]+", path.name)
        s = summaries[mode] = json.loads(data(path / "summary.json"))
        assert s["verified_masks_and_positions"] and s["adapter_disabled"]
        subprocess.run(["git", "-C", REPO, "merge-base", "--is-ancestor", s["commit"], sha], check=True)
        scores[mode] = rows(path / "tokens.jsonl", s["output_sha256"]["tokens.jsonl"])
        turns[mode] = rows(path / "turns.jsonl", s["output_sha256"]["turns.jsonl"])
        assert len(scores[mode]) == s["token_count"]
        if mode == "teacher":
            scores["teacher_head_one"] = rows(path / "single_head.jsonl", s["output_sha256"]["single_head.jsonl"])
    a, b = (summaries[m] for m in modes)
    for k in ("commit", "rollout_commit", "revision", "task", "seed", "episode", "rollout_shas_sha256",
              "turn_counts", "sampled_252173", "forced_counts", "masked_input_count", "token_count",
              "lora_projection_sizes", "evicted_actions"):
        assert a[k] == b[k], k
    ep = Path(b["episode"])
    expected = json.loads(data(ep / "shas.json", b["rollout_shas_sha256"]))
    source = json.loads(data(ep / "summary.json", expected["summary.json"]))
    observed = rows(ep / "turns.jsonl", expected["turns.jsonl"])
    assert source["sha"] == b["rollout_commit"] and source["turns"] == len(observed)
    assert source["chunks"] == b["evicted_actions"] and source["reasoning_turns"] >= 2
    assert sum(t["policy_tokens"] for t in observed) == b["token_count"]
    first_action = next(t["turn"] for t in observed if t["kind"] == "action")
    assert first_action > 1
    for x, y, z in zip(turns["tokenwise"], turns["teacher"], observed, strict=True):
        assert all(x[k] == y[k] for k in ("turn", "kind", "evicted", "n_input", "consumed",
                                         "visual_tokens", "next_position", "resident"))
        assert all(x[k] == z[k] for k in ("turn", "kind", "n_input", "resident"))
        assert x["visual_tokens"] == z["visual_shape"][0] and x["evicted"] == (x["kind"] == "action")
    joined = []
    for x, y, z in zip(*scores.values(), strict=True):
        assert all(x[k] == y[k] == z[k] for k in ("turn", "step", "token", "channel", "old_entropy"))
        assert x["kind"] == y["kind"] and x["old_lp"] == y["old_lp"]
        assert x["kind"] in ("text", "action", "route")
        z["kind"], z["slot"] = x["kind"], x["slot"]
        joined.append(dict(turn=x["turn"], step=x["step"], kind=x["kind"], channel=x["channel"],
                           token=x["token"], teacher_missing=y["missing"], single_missing=z["missing"],
                           teacher_lp=y["lp"], single_lp=z["lp"], sample_lp=x["old_lp"], tokenwise_lp=x["lp"]))
    controls = []
    for mode, seq in scores.items():
        parts = {"all":seq, "initial_text":[x for x in seq if x["turn"] == 1],
                 "through_first_action":[x for x in seq if x["turn"] <= first_action],
                 "after_first_eviction":[x for x in seq if x["turn"] > first_action],
                 "actual_252173":[x for x in seq if x["token"] == 252173],
                 "route_to_action":[x for x in seq if x["kind"] == "route" and
                                     observed[x["turn"]-1]["kind"] == "action"],
                 "route_to_think":[x for x in seq if x["kind"] == "route" and
                                    observed[x["turn"]-1]["kind"] in ("text", "truncated")]}
        for channel in ("think", "action", "done"):
            parts[channel] = [x for x in seq if x["channel"] == channel]
        for name, sub in parts.items():
            controls.append(stat(mode, name, sub))
    result = dict(commit=sha, episode=source, tokenwise=a, teacher=b,
                  first_action_turn=first_action, observations=sum(t["visual_shape"][0] for t in observed),
                  teacher_head_lp_changed=sum(r["teacher_lp"] != r["single_lp"] for r in joined),
                  missing_sample_changed=sum(r["teacher_missing"] != r["single_missing"] for r in joined),
                  first_beyond_001=next((r for r in joined if r["teacher_missing"] or
                                          abs(r["teacher_lp"] - r["sample_lp"]) >= 0.01), None),
                  first_dropped=next((r for r in joined if r["teacher_missing"]), None),
                  alignment_pass=b["alignment_pass"], gradient_tested=False)
    directory = P / f"alignment-audit-{time.time_ns()}"
    directory.mkdir()
    csv_file(directory/"channels.csv", controls)
    dump(directory/"alignment.json", result)
    dump(directory/"alignment_sha256.json", dict(input_root=str(P), inputs=HASHES,
         outputs={p.name:sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}))
    print("AUDIT", directory, "head changes", result["teacher_head_lp_changed"], "pass", b["alignment_pass"])


if __name__ == "__main__":
    main(*sys.argv[1:])
