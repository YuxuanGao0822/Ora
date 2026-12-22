"""Step A. Matched incremental, whole-turn and split-prefill replays of one fixed episode."""
import asyncio
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapters
import replay
import windows

ROOT = adapters.P
EP = ROOT / "workers-rl-1797874020453414819/worker-0/seed-20-policy-20000"
DIGEST = "d530279d20891048f89ec8bfb6b6794677cc8d4cfcee9700ab95374c79952823"
MODES = ("tokenwise", "whole", "split")


def forward(model, s, t, mode):
    assert mode in MODES
    pos = int(t["positions"][:, :t["n_input"]].max()) + len(t["steps"])
    with windows._private_writes(s):
        return replay.forward_turn(model, s, dict(t, canary_mode=mode), pos, tokenwise=mode == "tokenwise")


def logits(model, h, i):
    return model.get_base_model().lm_head(h[None, i:i+1])[0, 0]


def soft(logit, r, kernel):
    import torch
    ids = kernel._indices(r["kind"], r["slot"], logit.device)
    v = logit.index_select(0, ids).float() / r["temperature"]
    assert torch.isfinite(v).all()
    # FP64 normalization for full-support KL diagnostics.
    lp = torch.log_softmax(v.double(), 0)
    j = (ids == r["token"]).nonzero().item()
    return lp, j


def filtered(d, r):
    from distribution import compare
    v = compare(d, r)
    return dict(abs_diff=v["abs_diff"], lp=v["lp"], k3=v["k3"], kl=v["kl_to_ref"],
                changed=not v["support_equal"], infinite=v["kl_infinite"], missing=v["missing"])


def smooth(v, orig, j):
    kl = (orig.exp() * (orig - v)).sum().item()
    assert math.isfinite(kl) and kl >= -1.e-9
    gap = (v[j] - orig[j]).item()
    return dict(abs_diff=abs(gap), lp=v[j].item(), k3=math.expm1(gap)-gap, kl=max(0., kl),
                changed=False, infinite=False, missing=False)


def stats(label, mode, channel, rows):
    n = len(rows)
    assert n
    diffs = [v["abs_diff"] for v in rows if v["abs_diff"] is not None]
    finite = len(diffs) == n
    return dict(distribution=label, mode=mode, channel=channel, token_count=n,
                sampled_missing=sum(v["missing"] for v in rows),
                mean_abs_diff=statistics.mean(diffs) if finite else None,
                median_abs_diff=statistics.median(diffs) if finite else None,
                max_abs_diff=max(diffs) if finite else None,
                kl_ref_init=statistics.mean(v["k3"] for v in rows) if finite else None,
                support_changes=sum(v["changed"] for v in rows),
                infinite_exact_kl=sum(v["infinite"] for v in rows),
                exact_kl=statistics.mean(v["kl"] for v in rows) if all(v["kl"] is not None for v in rows) else None)


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def measure(model, policy, cfg, out, sha):
    import torch
    from distribution import Kernel
    from hf_session import HFSession
    import a2
    source, files, hashes, digest = replay.episode_info(EP)
    assert digest == DIGEST and source["policy_seed"] == 20000 and source["seed"] == 20
    kernel = Kernel(policy.protocol, policy.terminal_b_id, policy.newline_token_id, policy.terminal_id)
    sessions = {}
    for mode in MODES:
        s = HFSession(model, cfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id),
                      mode, source["policy_seed"])
        asyncio.run(s.open())
        sessions[mode] = s
    t0 = time.monotonic()
    records, split_counts, total_masked = [], 0, 0
    with (out/"scores.jsonl").open("x") as f:
        for name in files:
            t = replay.load_turn(EP/name, hashes[name])
            assert t["seed"] == 20 and t["policy_seed"] == 20000
            if t["turn"] == 2:
                control = a2.run(model, policy, cfg, sessions["tokenwise"], t, kernel, out)
                assert control["pass_checks"]
            hidden = {}
            for mode, s in sessions.items():
                replay.validate_turn(t, s, policy, kernel)
                hidden[mode] = forward(model, s, t, mode)
                assert torch.isfinite(hidden[mode]).all()
            split_counts += int(t["ids"].numel()-t["n_input"] >= 2)
            total_masked += t["policy_token_mask"].count(0)
            for i, r in enumerate(t["steps"]):
                if not r["mask"]:
                    continue
                record = dict(turn=t["turn"], step=i, channel=r["channel"], kind=r["kind"],
                              token=r["token"], recorded=r["lp"])
                for mode, h in hidden.items():
                    raw = logits(model, h, i)
                    hard = filtered(kernel.replay(raw, r), r)
                    full, j = soft(raw, r, kernel)
                    if mode == "tokenwise":
                        reference = full
                        record["soft_origin"] = full[j].item()
                        assert not hard["changed"] and hard["abs_diff"] < 1e-6, (t["turn"], i, hard)
                    reference_metrics = smooth(full, reference, j)
                    record[mode] = dict(hard=hard, soft=reference_metrics,
                                        v2=hard if r["kind"] == "text" else reference_metrics)
                records.append(record)
                print(json.dumps(record, allow_nan=False), file=f)
            f.flush()
            if t["turn"] < 3 or t["turn"] % 20 == 0 or t["kind"] != "action":
                print("A_TURN", t["turn"], t["kind"], len(records), round(time.monotonic()-t0, 2), flush=True)
    assert len(records) == 2608 and all(s.turn == len(files) for s in sessions.values())
    for s in sessions.values():
        asyncio.run(s.close())
    table = []
    for label in ("hard", "soft", "v2"):
        for mode in MODES:
            for channel in ("all", *replay.CHANNELS, "turn2"):
                vals = [r[mode][label] for r in records if channel in ("all", r["channel"]) or
                        (channel == "turn2" and r["turn"] == 2)]
                table.append(stats(label, mode, channel, vals))
    write(out/"shapes.csv", table)
    # Rank by pooled A1 sampled MAE. Require the old and proposed-law fixed-prefix gates.
    eligible = []
    for mode in ("whole","split"):
        rows = [r for r in table if r["mode"] == mode and r["channel"] != "turn2"
                and r["distribution"] in ("hard", "v2")]
        if all(not r["sampled_missing"] and r["kl_ref_init"] < .01 and
               (r["channel"] != "all" or r["mean_abs_diff"] < .025) for r in rows):
            eligible.append((rows[0]["mean_abs_diff"], mode))
    chosen = min(eligible)[1] if eligible else None
    result = dict(sha=sha, episode=str(EP), episode_sha256=digest, head_block=1, n=len(records),
                  n_turns=len(files), split_turns=split_counts, masked=total_masked,
                  a2=control["pass_checks"], gate_pass=chosen is not None, selected=chosen, chosen=chosen,
                  stats=table, elapsed=time.monotonic()-t0, gpu_peak_reserved=torch.cuda.max_memory_reserved(),
                  note="Soft and v2 re-score the observed decisions with the original prefixes. No resampling.")
    with (out/"summary.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print("A_GATE", chosen, eligible, flush=True)
    return chosen


if __name__ == "__main__":
    sha = sys.argv[1]
    adapters.check(sha)
    os.umask(0o077)
    out = ROOT / f"canary-a-{time.time_ns()}"
    out.mkdir()
    print("A_DIR", out, flush=True)
    model, policy, cfg = adapters.load_model("all_lm")
    import torch
    os.chdir(out)
    try:
        with model.disable_adapter(), torch.no_grad():
            if not measure(model, policy, cfg, out, sha):
                sys.exit(2)
    finally:
        policy.encoder.close()
