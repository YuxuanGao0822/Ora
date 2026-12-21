"""CPU-only audit of selected completed Phase 0N runs.

From followup-05-rl-native, use venv-native/bin/python -IBu with this script,
audit HEAD, preflight-*.json, timing-* and workers-1-*, workers-2-* [workers-3-*].
Read only explicit inputs. Never inspect the GPUs, load models or restart jobs.
"""
import csv
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics as stats
import subprocess
import sys
import time


RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
ROOT = RT / "followup-05-rl-native"
REPO = Path(__file__).resolve().parents[3]
TASK = "reasoning_pnp_d_knapsack"
REVISION = "88b958391af7f29bcbbd166727d104d45391b713"
ABC = "254140d84269579b9fda112be17b36b846449931"
SEEDS = [0, 1, 2, 3]
MODES = ("baseline_eager", "native_accelerated")
SIM = dict(text_temperature=0.0, text_top_k=10, action_temperature=0.05, action_top_k=25)
GIB = 1 << 30
HASHES = {}


def git(*args):
    env = dict(PATH=os.environ["PATH"], GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0")
    return subprocess.check_output(
        ["git", "--no-optional-locks", "--no-replace-objects", "-C", REPO, *args], env=env
    ).decode().strip()


def source(commit, script):
    assert re.fullmatch("[0-9a-f]{40}", commit)
    git("merge-base", "--is-ancestor", commit, "HEAD")
    return dict(commit=commit, script=script,
                blob=git("rev-parse", f"{commit}:research/ora_followup/rl_native/{script}.py"))


def selected(arg, pattern):
    p = ROOT / arg
    assert p.parent == ROOT and p.resolve(strict=True) == p and re.fullmatch(pattern, p.name), p
    return p


def data(p, expected=None):
    assert p.resolve(strict=True) == p and p.is_relative_to(RT) and p.is_file(), p
    raw = p.read_bytes()
    value = sha256(raw).hexdigest()
    assert expected is None or value == expected, p
    HASHES[str(p.relative_to(RT))] = value
    return raw


def read(p, expected=None):
    return json.loads(data(p, expected))


def lines(p):
    return [json.loads(line) for line in data(p).splitlines()]


def near(a, b):
    assert math.isfinite(a) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8), (a, b)


def ratio(a, b):
    return a / b if b else None


def control_tokens():
    manifest = read(REPO / "research/ora_baseline/model.json")
    assert manifest["model"] == "Amazon-FAR/Ora-BF16" and manifest["revision"] == REVISION
    expected = next(f["sha256"] for f in manifest["files"] if f["name"] == "tokenizer.json")
    tokenizer = read(RT / "models/bf16-88b95839/tokenizer.json", expected)
    vocab = tokenizer["model"]["vocab"]
    vocab.update({item["content"]: item["id"] for item in tokenizer["added_tokens"]})
    return vocab["<think>"], vocab["<|im_end|>"]


def numeric_stats(items, reference):
    """Validate the logged logits statistics, not the unavailable raw logits."""
    result = {}
    for group in ("text", "action", "all"):
        rows = [r for r in items if group == "all" or r["group"] == group]
        assert len({r["n_logits"] for r in rows}) == 1
        values = dict(positions=len(rows), vocab=rows[0]["n_logits"],
                      mean_abs_diff=stats.mean(r["mean_abs_diff"] for r in rows),
                      max_abs_diff=max(r["max_abs_diff"] for r in rows))
        for kind in ("argmax", "legal_argmax"):
            flips = [r for r in rows if r[kind][0] != r[kind][1]]
            values[kind + "_flips"] = len(flips)
            values[kind + "_agreement"] = 1 - len(flips) / len(rows)
        for key in ("positions", "vocab", "mean_abs_diff", "max_abs_diff",
                    "argmax_agreement", "legal_argmax_agreement"):
            near(values[key], reference[group][key])
        result[group] = values
    return result


def timing(path, preflight):
    s = read(path / "summary.json")
    origin = source(s["commit"], "timing")
    assert s["seeds"] == SEEDS and s["task"] == TASK and s["device"] == 1
    assert s["weights"] == str(RT / "models/bf16-88b95839")
    assert s["attention"] == "sdpa" and s["dtype"] == "bfloat16" and not s["use_hub_kernels"]
    assert s["gpu"] == preflight["gpu"] and s["measurements_per_mode_per_seed"] == 2
    assert all(v == preflight["packages"][k] for k, v in s["versions"].items())
    assert set(s["detail_sha256"]) == {f"seed-{i}.json" for i in SEEDS}
    assert len(s["fixtures"]) == len(SEEDS) and s["text_steps"] == 12
    values = defaultdict(list)
    positions = defaultdict(list)
    for seed in SEEDS:
        name = f"seed-{seed}.json"
        d = read(path / name, s["detail_sha256"][name])
        f = d["fixture"]
        assert f == s["fixtures"][seed] and f["seed"] == seed
        assert f["opening_tokens"] + f["consumed"] == f["retained"]
        assert len(f["input_hashes"]) == 12 and len(f["jpeg_sha256"]) == 3
        assert all(re.fullmatch("[a-f0-9]{64}", v)
                   for v in [f["trace_sha256"], *f["jpeg_sha256"], *f["input_hashes"]])
        order = MODES if seed % 2 == 0 else MODES[::-1]
        assert [r["mode"] for r in d["warm"]] == list(order)
        assert all(r["seed"] == seed and r["wall_s"] > 0 for r in d["warm"])
        assert [(r["rep"], r["mode"]) for r in d["clean"]] == [
            (i, m) for i, seq in enumerate((order, order[::-1])) for m in seq]
        assert [r["mode"] for r in d["layer_profile"]] == list(order)
        for section in ("clean", "layer_profile"):
            for row in d[section]:
                m = row["mode"]
                assert row["seed"] == seed and set(row["ms"]) == set(s[section][m])
                if section == "layer_profile":
                    assert row["dispatch"] == s["dispatch"][m]
                    assert all(row["calls"][k] > 0 for k in row["dispatch"])
                for key, v in row["ms"].items():
                    samples = v if isinstance(v, list) else [v]
                    assert len(samples) == (s["text_steps"] if key == "text_decode_ms" else 1)
                    assert all(math.isfinite(x) and x >= 0 for x in samples)
                    values[section, key, m].extend(samples)

        slots = [("text", i) for i in range(s["text_steps"])] + [("action", i) for i in range(5)]
        comparisons = {"paired": d["paired"], **{m: d["repeat"][m] for m in MODES}}
        for cmp, rs in comparisons.items():
            assert [(r["group"], r["slot"]) for r in rs] == slots
            for i, r in enumerate(rs):
                assert r["seed"] == seed and 0 <= r["mean_abs_diff"] <= r["max_abs_diff"]
                assert math.isfinite(r["max_abs_diff"]) and math.isfinite(r["reference_legal_margin"])
                assert r["reference_legal_margin"] >= 0
                for key in ("argmax", "legal_argmax"):
                    assert len(r[key]) == 2 and all(0 <= t < r["n_logits"] for t in r[key])
                    if cmp != "paired":
                        assert r[key][0] == d["paired"][i][key][MODES.index(cmp)]
                positions[cmp].append(r)

    timing_rows = []
    for section in ("clean", "layer_profile"):
        assert set(s[section][MODES[0]]) == set(s[section][MODES[1]])
        for key in s[section][MODES[0]]:
            row = dict(section=section, metric=key)
            for m in MODES:
                v = values[section, key, m]
                summary = dict(n=len(v), mean=stats.mean(v), median=stats.median(v),
                               p95=stats.quantiles(v, n=100, method="inclusive")[94], maximum=max(v))
                for label, x in summary.items():
                    near(x, s[section][m][key][label])
                    row[f"{m}_{label}"] = x
            row["mean_speedup"] = ratio(row["baseline_eager_mean"], row["native_accelerated_mean"])
            row["median_speedup"] = ratio(row["baseline_eager_median"], row["native_accelerated_median"])
            timing_rows.append(row)
    numeric, numeric_rows = {}, []
    for cmp, rows in positions.items():
        label = "eager_vs_native" if cmp == "paired" else "repeat_" + cmp
        numeric[label] = numeric_stats(rows, s["numeric"] if cmp == "paired" else s["repeat"][cmp])
        for r in rows:
            entry = dict(comparison=label, seed=r["seed"], channel=r["group"], slot=r["slot"],
                         vocab=r["n_logits"], mean_abs_diff=r["mean_abs_diff"],
                         max_abs_diff=r["max_abs_diff"], reference_legal_margin=r["reference_legal_margin"])
            for k in ("argmax", "legal_argmax"):
                entry[k + "_a"], entry[k + "_b"] = r[k]
                entry[k + "_flip"] = r[k][0] != r[k][1]
            numeric_rows.append(entry)
    info = dict(source=origin, path=path.name, versions=s["versions"], notes=s["notes"],
                dispatch=s["dispatch"], native_hits=s["native_hits"], numeric=numeric,
                peak_allocated_gib=s["peak_allocated_gib"], peak_reserved_gib=s["peak_reserved_gib"])
    return info, timing_rows, numeric_rows


def token_hash(sequences):
    # Reproduce the exact serialization used in workers.py.
    return sha256(json.dumps(sequences).encode()).hexdigest()


def episode(directory, n, sha, item, controls, details):
    seed, worker = item["seed"], item["worker"]
    out = directory / worker
    path = out / f"seed-{seed}"
    think, stop = controls
    assert read(path / "complete.json") == item
    r = read(path / "result.json")
    assert r["revisions"] == dict(ora=sha, abc_rigor_pinned=ABC, abc_rigor=ABC)
    for key in ("seed", "policy_seed", "chunks", "reasoning_turns", "wall_s", "elapsed_seconds",
                "termination_reason", "success", "ever_success", "started", "ended", "revisions"):
        assert item[key] == r[key], (path, key)
    assert r["task"] == TASK and r["suite"] == "v1" and r["policy_seed"] == 10000 + seed
    assert r["status"] == "complete" and r["success_trace_complete"] and r["gpu"] == 1
    assert r["preset"] == "abc-sim" and r["sim_clock"] == "lockstep" and r["decode_options"] == SIM
    assert r["image_quality"] == 85 and r["camera_shapes"] == [[450, 600, 3]] * 3
    assert r["backend"] == "Transformers BF16 SDPA" and r["chunk_budget"] == 300
    assert not r["prompt_updates"]
    assert 0 < r["elapsed_seconds"] <= r["wall_s"]
    assert abs(r["ended"] - r["started"] - r["wall_s"]) < .05
    chunks = r["chunks"]
    assert 0 <= chunks == len(r["model_ms"]) == r["observed_chunks"] <= 300
    physics = lines(path / "physical.jsonl")
    hits = lines(path / "chunk_success.jsonl")
    assert len(physics) == len(hits) == chunks
    for i, (p, hit) in enumerate(zip(physics, hits, strict=True), 1):
        assert p["chunk"] == hit["chunk"] == i and type(hit["success"]) is bool
        assert "success" in p["metrics"] and not p["metrics"].get("skipped")
        assert str(p["metrics"]["success"]) == str(hit["success"])
    assert sum(h["success"] for h in hits) == r["success_chunks"]
    assert (any(h["success"] for h in hits) if hits else False) == r["ever_success"]
    steps = lines(path / TASK / f"seed-{seed:03d}.steps.jsonl")
    # Debug messages are read on the NEXT request. A budget stop may lose the last row.
    assert len(steps) in (chunks, chunks - 1)
    assert all(x["chunks_sent"] == i for i, x in enumerate(steps, 1))

    raw = data(out / f"turns-{seed}.jsonl")
    turns = [json.loads(line) for line in raw.splitlines()]
    assert len(turns) == item["turns"] and turns[0]["ids"][0] == think
    action, text, done, whole = [], [], [], []
    visible = 0
    for i, t in enumerate(turns, 1):
        k, ids = t["kind"], t["ids"]
        assert t["turn"] == i and ids and t["seconds"] > 0 and math.isfinite(t["seconds"])
        assert all(type(x) is int and x >= 0 for x in ids)
        assert t["sampling"][:2] == [0.0, 10] and t["sampling"][3] == 25
        assert .05 <= t["sampling"][2] <= 1.0
        whole.append((k, ids))
        shown = 0
        if k == "action":
            assert len(ids) == 5
            action.append(t)
        elif k in ("text", "truncated"):
            assert ids[0] == think
            # SglangSession._text_events: strip route and the hidden control IDs.
            shown = sum(v not in controls for v in ids[1:])
            visible += shown
            text.append(t)
        else:
            assert k == "done" and i == len(turns) and ids[-1] == 252173
            done.append(t)
        details.append(dict(workers=n, seed=seed, turn=i, kind=k, returned_ids=len(ids),
                            visible_text_ids=shown, generate_ms=round(t["seconds"] * 1000, 6),
                            guard_hit=int(t["guarded"]), resident=t["resident"]))
    assert len(action) == chunks and len(text) == r["reasoning_turns"]
    assert bool(done) == item["emitted_done_252173"] == (chunks < 300)
    assert r["termination_reason"] == ("task_done" if done else "chunk_budget")
    actions = [t["ids"] for t in action]
    assert token_hash(actions) == item["actions_sha256"]
    assert token_hash([t["ids"] for t in turns]) == item["turns_sha256"]
    for i, step in enumerate(steps):
        assert step["output_action_tokens"] == 5 * (i + 1)
    ms = [1000 * t["seconds"] for t in action]
    spent = [sum(t["seconds"] for t in group) for group in (text, action, done)]
    assert sum(spent) <= r["wall_s"] + .05
    row = dict(workers=n, worker=worker, seed=seed, policy_seed=r["policy_seed"], chunks=chunks,
               text_turns=len(text), truncated_turns=sum(t["kind"] == "truncated" for t in text),
               action_turns=len(action), done_turns=len(done), returned_text_ids=sum(len(t["ids"]) for t in text),
               visible_text_ids=visible, action_ids=chunks*5, done_prefix_ids=sum(len(t["ids"])-1 for t in done),
               guard_hits=sum(t["guarded"] for t in turns), termination=r["termination_reason"],
               success=r["success"], ever_success=r["ever_success"], debug_rows=len(steps),
               start_mono_s=r["started"], end_mono_s=r["ended"], wall_s=r["wall_s"], suite_s=r["elapsed_seconds"],
               text_s=spent[0], action_s=spent[1], done_s=spent[2], outside_generate_s=r["wall_s"] - sum(spent),
               action_generate_mean_ms=ratio(sum(ms), chunks), action_generate_median_ms=stats.median(ms) if ms else None,
               client_model_mean_ms=ratio(sum(r["model_ms"]), chunks), all_wall_ms_per_chunk=ratio(1000*r["wall_s"], chunks),
               prompt_sha256=sha256(r["prompt"].encode()).hexdigest(), actions_sha256=item["actions_sha256"],
               turns_sha256=item["turns_sha256"], raw_turn_log_sha256=sha256(raw).hexdigest())
    for field in ("capacity", "selected_weight", "selected_score", "placed_score", "optimum"):
        row[field] = r["metrics"].get(field)
    return row, (actions, whole)


def group(path, n, versions, controls, details):
    s = read(path / "summary.json")
    origin = source(s["sha"], "workers")
    assert s["workers"] == n and s["seeds"] == SEEDS and s["task"] == TASK
    assert s["max_chunks"] == 300 and s["sampling"] == SIM and s["request_timeout"] == 600
    assert [item["seed"] for item in s["episodes"]] == SEEDS
    workers = [f"worker-{i}" for i in range(n)]
    assert read(path / "exit.json") == s["processes"] == dict.fromkeys(workers, 0)
    exceptions, reserved = [], []
    for name in workers:
        d = path / name
        policy, station = read(d / "policy.json"), read(d / "station.json")
        assert read(d / "pid.json")["pid"] == policy["pid"]
        assert station["ready"] <= policy["ready"] <= read(d / "ready.json")["ready"]
        assert policy["attention"] == "sdpa" and policy["versions"] == versions
        memory = read(d / "memory.json")
        assert 0 < memory["allocated_bytes"] <= memory["reserved_bytes"]
        reserved.append(memory["reserved_bytes"] / GIB)
        assigned = [r["seed"] for r in s["episodes"] if r["worker"] == name]
        assert assigned and read(d / "exit.json") == dict(count=len(assigned), seeds=assigned)
        for log in ("station.log", "policy.log"):
            if re.search(rb"CUDA out of memory|OutOfMemoryError|segmentation fault|SIGSEGV|"
                         rb"CUDA error:|Killed process [0-9]+", data(d / log), re.I):
                exceptions.append(f"{name}/{log}")
    assert all(r["worker"] in workers for r in s["episodes"])
    episodes, traces = [], {}
    for item in s["episodes"]:
        row, trace = episode(path, n, s["sha"], item, controls, details)
        episodes.append(row)
        traces[row["seed"]] = trace
    samples = lines(path / "resources.jsonl")
    assert all(r["disk_free"] >= 200 * GIB and 0 <= r["util_pct"] <= 100 for r in samples)
    assert all(a["t"] < b["t"] for a, b in zip(samples, samples[1:]))
    assert 2 <= s["timed_samples"] <= len(samples)
    steady = samples[-s["timed_samples"]:]
    first, last = steady[0], steady[-1]
    peak = max(r["used_mib"] for r in samples)
    assert peak == s["peak_gpu_mib"] and s["peak_rss_mib"] == max(r["rss_mib"] for r in samples)
    assert s["timed_peak_rss_mib"] == max(r["rss_mib"] for r in steady)
    near(stats.mean(r["util_pct"] for r in steady), s["timed_mean_gpu_pct"])
    near((last["cpu_seconds"]-first["cpu_seconds"])/(last["t"]-first["t"]), s["timed_mean_cores"])
    timed = s["timed_s"]
    assert first["t"] <= min(r["start_mono_s"] for r in episodes)
    assert last["t"] >= max(r["end_mono_s"] for r in episodes)
    span = max(r["end_mono_s"] for r in episodes) - min(r["start_mono_s"] for r in episodes)
    assert 0 < span <= timed <= last["t"]-first["t"]
    assert s["cold_s"] >= timed + s["startup_s"]
    near(s["cold_with_verify_s"], s["cold_s"] + s["verified_s"])
    per = timed / len(episodes)
    near(s["seconds_per_episode"], per)
    near(s["cold_seconds_per_episode"], s["cold_s"]/len(episodes))
    near(s["projected_five_seconds_per_episode"], per/5)
    near(s["projected_five_episodes_per_hour"], 18000/per)
    totals = {k: sum(r[k] for r in episodes) for k in (
        "chunks", "text_turns", "action_turns", "done_turns", "returned_text_ids", "visible_text_ids",
        "action_ids", "done_prefix_ids", "guard_hits", "success", "text_s", "action_s", "done_s", "outside_generate_s")}
    chunks = totals["chunks"]
    wall_sum = sum(r["wall_s"] for r in episodes)
    assert wall_sum <= n * timed + .05
    result = dict(workers=n, episodes=len(episodes), warm_wall_s=timed, warm_s_per_episode=per,
                  startup_s=s["startup_s"], cold_wall_s=s["cold_s"], cold_s_per_episode=s["cold_seconds_per_episode"],
                  verified_s=s["verified_s"], cold_with_verify_s=s["cold_with_verify_s"],
                  projected_five_s_per_episode=per/5, projected_five_episodes_per_hour=18000/per,
                  projected_five_16_rollouts_s=16*per/5, projected_five_24_rollouts_s=24*per/5,
                  peak_gpu_mib=peak, peak_gpu_gib=peak/1024, timed_mean_gpu_pct=s["timed_mean_gpu_pct"],
                  cpu_cores=s["timed_mean_cores"], peak_rss_mib=s["peak_rss_mib"],
                  timed_peak_rss_mib=s["timed_peak_rss_mib"], timed_samples=len(steady),
                  peak_worker_torch_reserved_gib=max(reserved), worker_wall_sum_s=wall_sum,
                  worker_busy_fraction=wall_sum/(n*timed), **totals,
                  mean_action_generate_ms=ratio(totals["action_s"]*1000, chunks),
                  worker_wall_ms_per_chunk=ratio(1000*wall_sum, chunks), group_wall_ms_per_chunk=ratio(1000*timed, chunks),
                  text_wall_fraction=totals["text_s"]/wall_sum, action_wall_fraction=totals["action_s"]/wall_sum,
                  no_logged_fatal_error=not exceptions, within_vram=peak < 74 * 1024,
                  gate0n=not exceptions and peak < 74 * 1024 and per <= 150)
    return dict(path=path.name, source=origin, error_logs=exceptions), result, episodes, traces


def compare(traces, episodes):
    by = {(e["workers"], e["seed"]): e for e in episodes}
    pairs = []
    for a, b in combinations(sorted(traces), 2):
        for seed in SEEDS:
            x, y = by[a, seed], by[b, seed]
            row = dict(workers_a=a, workers_b=b, seed=seed, same_prompt=x["prompt_sha256"] == y["prompt_sha256"],
                       same_success=x["success"] == y["success"], same_termination=x["termination"] == y["termination"],
                       chunks_a=x["chunks"], chunks_b=y["chunks"], visible_text_ids_a=x["visible_text_ids"],
                       visible_text_ids_b=y["visible_text_ids"])
            for index, key in enumerate(("actions", "turns")):
                left, right = traces[a][seed][index], traces[b][seed][index]
                overlap = min(len(left), len(right))
                diffs = [i for i, (u, v) in enumerate(zip(left, right), 1) if u != v]
                row[key + "_identical"] = left == right
                row[key + "_overlap"] = overlap
                row[key + "_matches"] = overlap - len(diffs)
                row[key + "_first_difference_1based"] = (diffs[0] if diffs else
                                                         overlap+1 if len(left) != len(right) else None)
            pairs.append(row)
    return pairs


def dump(path, obj):
    with path.open("x") as stream:
        print(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), file=stream)


def main(expected, preflight_name, timing_name, *groups):
    os.umask(0o077)
    assert __debug__ and os.geteuid() and sys.flags.isolated and Path.cwd() == ROOT
    assert ROOT.resolve() == ROOT and REPO == ROOT / "src" and Path(sys.prefix).resolve() == ROOT / "venv-native"
    assert shutil.disk_usage(ROOT).free >= 200 * GIB and len(groups) in (2, 3)
    assert git("rev-parse", "HEAD") == expected
    git("diff", "--quiet", "HEAD", "--", "research/ora_followup/rl_native/audit.py",
        "research/ora_baseline/model.json")
    audit_source = source(expected, "audit")
    preflight_path = selected(preflight_name, r"preflight-[0-9]+\.json")
    pre = read(preflight_path)
    assert pre["finite"] and pre["peft_import"] and pre["checked_tensors"] > 0
    assert len(pre["hits"]) == 4 and all(pre["hits"].values())
    assert [pre["packages"][k] for k in ("torch", "torchvision", "transformers", "triton")] == [
        "2.14.1+cu126", "0.29.1+cu126", "5.19.0", "3.8.0"]
    assert pre["packages"]["peft"] and pre["cuda"] == "12.6"
    pre_source = source(pre["sha"], "preflight")
    controls = control_tokens()
    info, timing_rows, numeric_rows = timing(selected(timing_name, r"timing-[0-9]+"), pre)
    episodes, throughput, details, runs, traces = [], [], [], {}, {}
    for n, name in enumerate(groups, 1):
        d = selected(name, rf"workers-{n}-[0-9]+")
        runs[n], row, trials, traces[n] = group(d, n, info["versions"], controls, details)
        throughput.append(row)
        episodes.extend(trials)
    pairs = compare(traces, episodes)
    eligible = [r for r in throughput if r["within_vram"] and r["no_logged_fatal_error"]]
    best = min(eligible, key=lambda r: r["warm_s_per_episode"], default=None)
    gate = dict(passed=bool(best and best["gate0n"]), best_workers=best["workers"] if best else None,
                best_s_per_episode=best["warm_s_per_episode"] if best else None,
                projected_five_s_per_episode=best["projected_five_s_per_episode"] if best else None,
                projected_five_episodes_per_hour=best["projected_five_episodes_per_hour"] if best else None,
                thresholds=dict(ready_s_per_episode_at_most=150, peak_gpu_gib_below=74,
                                zero_exit_required=True, no_logged_oom_or_crash=True))
    summary = dict(
        audit=audit_source, model="Amazon-FAR/Ora-BF16", revision=REVISION, abc_rigor=ABC,
        task=TASK, seeds=SEEDS, gpu=1, max_chunks=300, eval_sampling=SIM, gate0n=gate,
        preflight=dict(source=pre_source, path=preflight_path.name, **pre), timing=info, workers=runs,
        throughput=throughput, matched_pairs=len(pairs),
        identical_action_sequences=sum(p["actions_identical"] for p in pairs),
        identical_turn_sequences=sum(p["turns_identical"] for p in pairs),
        different_prompt_pairs=sum(not p["same_prompt"] for p in pairs),
        different_success_pairs=sum(not p["same_success"] for p in pairs),
        notes=[
            "Only selected completed runs. Worker and policy exits checked. Error screening covers their logs.",
            "Four shared scenario seeds per group, not independent replicates or a training sample.",
            "Ready makespan includes reset, tail and dispatch. Cold includes startup and cleanup, excludes file verification.",
            "Five-card and 16/24-rollout values are linear projections, excluding optimizer, transfer and queue overhead.",
            "Peak GPU memory is sampled on the whole device about once per second. Transients may be missed.",
            "CPU uses parent, station and policy time differences. Summed RSS can double count shared pages.",
            "Worker seconds overlap. Fractions use sum of episode wall times. Busy fraction uses workers times makespan.",
            "Generate times include prepared-input forwards and sampling. Text and done times include observation prefill.",
            "Client model latency includes preceding reasoning. A final done turn has no resulting action latency.",
            "Returned text IDs include control IDs. Visible counts reproduce _text_events. Done prefixes are separate.",
            "Turns match on kind and returned token sequences. Actions match on the five FSQ IDs, not physical states.",
            "Pair disagreement is disclosed separately from Gate 0N. Actual chunk and text lengths may differ.",
            "Numeric position statistics are recomputed from stored per-position summaries. No raw logits retained.",
            "No replay validation, training or additional GPU use in this audit."])
    assert shutil.disk_usage(ROOT).free >= 200 * GIB
    out = ROOT / f"audit-{time.time_ns()}"
    out.mkdir()
    for filename, rows in (("timing.csv", timing_rows), ("numeric.csv", numeric_rows),
                           ("throughput.csv", throughput), ("episodes.csv", episodes),
                           ("pairs.csv", pairs), ("turns.csv", details)):
        with (out / filename).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    dump(out / "summary.json", summary)
    outputs = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
    dump(out / "sha256.json", dict(input_root=str(RT), inputs=dict(sorted(HASHES.items())), outputs=outputs))
    print("AUDIT_OK", out, "gate0n", json.dumps(gate), flush=True)
    print("MANIFEST_SHA256", sha256((out / "sha256.json").read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
