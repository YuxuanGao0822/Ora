"""Offline W411 Val cache interventions for Raw-Prefix Interference.

For each win/source, prefill the same Raw input once. Intervene *after* layer 32,
then teacher-force the identical observations and targets. GDN and KV refer to
the state carried across this boundary. Both were built by the coupled backbone
and both evolve during replay. These NLL effects do not identify a unique cause
of closed-loop failure.

Launch as a module from the repo in venv-native with --model, --video-budget
and --gpu. The launcher calls run_card.py once. No training or bank writes.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
import json
import math
import os
import random
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import torch
from transformers.cache_utils import DynamicLayer, LinearAttentionLayer

from research.ora_sim.hf_session import HFSession
from . import cf_dpo as cf
from . import wave4_1_1 as w

MODULE = "research.lifelong_memory.wave4_mem.raw_interference_ablation"
MODELS = ("base", "w411_raw_fail", "w411_raw_matched_fail")
BUDGETS = (w.RAW_VIDEO_BUDGET_FULL, w.RAW_VIDEO_BUDGET_MATCHED)
ARMS = ("empty", "pos_shift_only", "kv_only_gdn_reset", "gdn_only_kv_evict", "full_32l")
CHANNELS = ("fsq_nll", "route_nll", "text_nll", "act_nll")
SOURCES = ("rand_fail", "same_scene_fail")
# Each target is (environment seed, policy seed). Double wins count twice.
VAL_WINS = tuple((s, p) for s in (1050, 1051, 1053, 1055) for p in (0, 1)) + ((1058, 1), (1059, 0))


def validation_plan(index):
    """Match run_train_w411.evaluate_val, including the full Train failure pool."""
    wins, pool, failures = [], [], {}
    for task in w.PILOT_TASKS:
        for row in sorted(index["tasks"][task], key=lambda x: (x["seed"], x["policy_seed"])):
            seed = int(row["seed"])
            if row["saved_turns"] < 2:
                continue
            if row["final_success"]:
                if seed in w.FIXED_VAL_ENV_SEEDS:
                    wins.append(row)
            elif seed in w.FIXED_TRAIN_ENV_SEEDS:
                pool.append(row)
            elif seed in w.FIXED_VAL_ENV_SEEDS:
                failures.setdefault((task, seed), []).append(row)
    if tuple((int(x["seed"]), int(x["policy_seed"])) for x in wins) != VAL_WINS or len(pool) != 53:
        raise ValueError("Expected the fixed W411 pilot bank of 10 Val wins and 53 Train failures")
    plan = []
    for win in wins:
        seed = int(win["seed"])
        sources = {"rand_fail": random.Random(seed * 17 + 3).choice(pool)}
        same = [f for f in failures.get((win["task_id"], seed), [])
                if int(f["policy_seed"]) != int(win["policy_seed"])]
        if len(same) != int(seed in (1058, 1059)):
            raise ValueError(f"Unexpected Val pairing for {win['traj_dir']}")
        if same:
            sources["same_scene_fail"] = same[0]
        plan.append((win, sources))
    return plan


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _gdn(cursor):
    return [layer for layer in cursor.cache.layers if type(layer) is LinearAttentionLayer]


def check_cache(cursor, arm, l_mem, pos_span, *, reference=None):
    """Audit all layers, including flags that control actual GDN state reads."""
    if arm not in ARMS:
        raise ValueError(arm)
    keep_gdn = arm in ("gdn_only_kv_evict", "full_32l")
    keep_kv = arm in ("kv_only_gdn_reset", "full_32l")
    length = l_mem if keep_kv else 0
    position = 0 if arm == "empty" else pos_span
    _require(arm == "empty" or (l_mem > 0 and pos_span > 0), "Missing Raw prefix geometry")
    _require((cursor.resident_tokens, cursor.next_position, cursor.turn) == (length, position, 0),
             f"{arm}: unexpected resident_tokens, next_position or turn")
    gdn = _gdn(cursor)
    kv = [layer for layer in cursor.cache.layers if type(layer) is DynamicLayer]
    _require(len(gdn) == 24 and len(kv) == 8 and len(cursor.cache.layers) == 32
             and kv == cursor._kv, f"{arm}: unexpected cache layout")
    for i, layer in enumerate(kv):
        _require(layer.get_seq_length() == length, f"{arm}: KV length at {i}")
        for field in ("keys", "values"):
            t = getattr(layer, field)
            _require((t is None and length == 0) or (t is not None and t.shape[-2] == length),
                     f"{arm}: {field} shape at {i}")
            if keep_kv and reference is not None:
                _require(torch.equal(t, getattr(reference._kv[i], field)), f"{arm}: altered {field} at {i}")
    original = _gdn(reference) if reference is not None else None
    norms = []
    for i, layer in enumerate(gdn):
        _require(layer.has_previous_state == {0: keep_gdn}, f"{arm}: stale GDN flag at {i}")
        for field in ("conv_states", "recurrent_states"):
            t = getattr(layer, field)[0]
            if arm == "empty":
                _require(t is None, f"empty: initialized {field} at {i}")
                continue
            _require(t is not None, f"{arm}: missing {field} at {i}")
            norms.append(torch.linalg.vector_norm(t.float()))
            if keep_gdn and original is not None:
                _require(torch.equal(t, getattr(original[i], field)[0]), f"{arm}: altered {field} at {i}")
    values = torch.stack(norms).tolist() if norms else [0.]
    _require(all(math.isfinite(v) and (v > 0 if keep_gdn else v == 0) for v in values),
             f"{arm}: invalid conv/recurrent state norms")
    return dict(resident_tokens=length, next_position=position, gdn_norm_min=min(values),
                gdn_norm_max=max(values), kv_layers=len(kv), gdn_layers=len(gdn))


def intervene(full, arm, l_mem, pos_span):
    """Never replay on the source cache. _fork(detach=True) alone aliases tensors."""
    if arm not in ARMS[1:]:
        raise ValueError(arm)
    check_cache(full, "full_32l", l_mem, pos_span)
    branch = w._fork(full, detach=True)
    for i, layer in enumerate(branch.cache.layers):
        if type(layer) is LinearAttentionLayer:
            # Transformers updates both buffers in-place. reset() also clears
            # has_previous_state so the first observation follows fresh prefill.
            layer.conv_states[0] = layer.conv_states[0].clone()
            layer.recurrent_states[0] = layer.recurrent_states[0].clone()
            if arm in ("pos_shift_only", "kv_only_gdn_reset"):
                layer.reset()
        elif arm in ("pos_shift_only", "gdn_only_kv_evict"):
            branch.cache.layers[i] = DynamicLayer()
        else:
            layer.keys, layer.values = layer.keys.clone(), layer.values.clone()
    branch._kv = [layer for layer in branch.cache.layers if type(layer) is DynamicLayer]
    branch.resident_tokens = branch._kv[0].get_seq_length()
    audit = check_cache(branch, arm, l_mem, pos_span, reference=full)
    return branch, audit


@torch.no_grad()
def score(model, cursor, turns):
    """CF-DPO legal supports. The first FSQ and Act route share one token."""
    sums, counts = [0.] * 3, [0] * 3
    for pt in turns:
        hidden = w._forward_turn(model, cursor, pt)
        values, ns = cf.turn_nll(model, hidden, pt, cursor.protocol, cursor._route,
                                 cursor._slots, cursor.terminal_b_id)
        for i, (value, n) in enumerate(zip(values, ns, strict=True)):
            if n:
                sums[i] += value.item()
                counts[i] += n
    nf, nr, nt = counts
    na = nf + nr - nf // 5
    _require(nf > 0 and nr > 0 and (max(1, nt), na) == w.count_episode_tokens(turns),
             f"Unexpected W411 token counts {counts}")
    _require(all(map(math.isfinite, sums)), "Nonfinite NLL")
    return dict(fsq_nll=sums[0] / nf, route_nll=sums[1] / nr, text_nll=sums[2] / max(1, nt),
                act_nll=(sums[0] + sums[1]) / na, n_fsq=nf, n_route=nr, n_text=nt, n_act=na)


def decompose(arms):
    """Positive signed NLL effects indicate higher loss. Units are nats/token."""
    table = {}
    for channel in CHANNELS:
        empty, pos, kv, gdn, full = (arms[a][channel] for a in ARMS)
        parts = dict(pos_shift=pos - empty, gdn=gdn - pos, kv=kv - pos,
                     gdn_x_kv=full - kv - gdn + pos)
        total = full - empty
        _require(math.isclose(math.fsum(parts.values()), total, rel_tol=1e-12, abs_tol=1e-12),
                 f"Non-additive decomposition for {channel}")
        table[channel] = dict(**parts, full_minus_empty=total)
    return table


@torch.no_grad()
def replay_win(model, policy, scfg, turns, prefixes):
    """Share one Empty baseline across sources for this win only."""
    hf = HFSession(model, scfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id),
                   "raw-ablation", 0)
    asyncio.run(hf.open())
    try:
        empty_cache = check_cache(hf, "empty", 0, 0)
        empty = score(model, w._fork(hf), turns)
        rows = {}
        for name, prep in prefixes.items():
            full = w._fork(hf)
            check_cache(full, "empty", 0, 0)
            length = prep["input_ids"].numel()
            span = int(prep["position_ids"].max()) + 1
            w.prefill_raw_experience(model, full, prep, with_grad=False)
            audits, arms = {"empty": empty_cache}, {"empty": empty}
            for arm in ARMS[1:]:
                cursor, audits[arm] = intervene(full, arm, length, span)
                arms[arm] = score(model, cursor, turns)
                del cursor
            rows[name] = dict(l_mem=length, pos_span=span, cache=audits, arms=arms,
                              decomposition=decompose(arms))
        return rows
    finally:
        asyncio.run(hf.close())


def paired_utilities(row):
    """Positive utility means lower same-scene NLL on this exact win."""
    rand, same = (row[source]["arms"] for source in SOURCES)
    return {
        arm: {c: dict(u_fail_vs_empty=rand["empty"][c] - same[arm][c],
                      u_fail_vs_rand_fail=rand[arm][c] - same[arm][c]) for c in CHANNELS}
        for arm in ARMS
    }


def summarize(rows):
    """Average per-trajectory means, never token-pool or substitute all ten for paired Val."""
    result = {}
    for source in SOURCES:
        subset = [r[source]["arms"] for r in rows if source in r]
        means = {a: {c: math.fsum(s[a][c] for s in subset) / len(subset) for c in CHANNELS}
                 for a in ARMS}
        result[source] = dict(n=len(subset), arms=means, decomposition=decompose(means))

    paired = {r["win"]: paired_utilities(r) for r in rows if "same_scene_fail" in r}
    _require(len(paired) == 2, "Expected two distinct paired wins")
    utilities = {
        arm: {c: {name: math.fsum(u[arm][c][name] for u in paired.values()) / len(paired)
                  for name in ("u_fail_vs_empty", "u_fail_vs_rand_fail")} for c in CHANNELS}
        for arm in ARMS
    }
    result["paired"] = dict(n=len(paired), arms=utilities, by_win=paired)
    return result


def validation_reference(model, budget):
    # Epoch 0 has a zero LoRA delta. A cross-budget trained arm has no matched log.
    if model == "base":
        run = next(name for name in MODELS[1:] if w.W411_RUNS[name]["video_budget"] == budget)
        tag = "epoch0_init"
    elif w.W411_RUNS[model]["video_budget"] != budget:
        return None
    else:
        run, tag = model, "epoch4"
    data = w.native.read(w.ROOT / "checkpoints" / run / "train_summary.json")
    _require(data["run_name"] == run and data["config"]["video_budget"] == budget
             and data["n_val"] == len(VAL_WINS), "Unmatched W411 validation summary")
    return dict(run=run, metrics=next(m for m in data["history"] if m["tag"] == tag))


def compare_val(summary, reference):
    if reference is None:
        return dict(status="not_applicable", reason="No cross-budget W411 Val log")
    logged = reference["metrics"]
    rand = summary["rand_fail"]["arms"]
    same = summary["same_scene_fail"]["arms"]
    measured = dict(empty_act=rand["empty"]["act_nll"], rand_fail_act=rand["full_32l"]["act_nll"],
                    same_scene_fail_act=same["full_32l"]["act_nll"],
                    **summary["paired"]["arms"]["full_32l"]["act_nll"])
    delta = {k: v - logged[k] for k, v in measured.items()}
    # W411 logs four decimals. Allow 1e-7 extra for splitting the first action CE.
    tol = 0.0000501
    ok = all(abs(d) <= tol for d in delta.values())
    return dict(status="pass" if ok else "fail", run=reference["run"], tag=logged["tag"],
                tolerance=tol, measured=measured, logged={k: logged[k] for k in measured}, delta=delta)


def load_prefix(policy, source, budget):
    rich = cf.load_record(source, "rich_exp_v3.pt")
    _require(rich["schema"] == "rich_exp_v3_exact_1chunk" and not rich["is_win"],
             f"Invalid Raw failure at {source['traj_dir']}")
    return w.prepare_raw_experience_prefix(policy, rich, video_budget=budget)


@torch.no_grad()
def run(args, path):
    start = perf_counter()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=w.native.REPO, text=True).strip()
    plan = validation_plan(w.native.read(w.ROOT / "bank_index.json"))
    reference = validation_reference(args.model, args.video_budget)
    if args.model == "base":
        model, policy, scfg = w.load_trainable_ora("all_lm", dropout=0.)
        context = model.disable_adapter()
    else:
        # Reuse the W411 loader and its 304-tensor shape and finiteness checks.
        replay = cf.W411Replay(SimpleNamespace(model=args.model, init_mode="checkpoint"))
        model, policy, scfg = replay.model, replay.policy, replay.session
        context = nullcontext()
    model.requires_grad_(False).eval()
    rows = []
    with context:
        for win, sources in plan:
            pack = cf.load_record(win)
            _require(all(pack[k] == win[k] for k in ("task_id", "seed", "policy_seed", "final_success")),
                     f"Val trajectory mismatch at {win['traj_dir']}")
            turns = w.precompute_episode_inputs(model, policy, pack)
            prefixes = {k: load_prefix(policy, v, args.video_budget) for k, v in sources.items()}
            w.native.log(f"[{len(rows)+1}/{len(plan)}] {win['traj_dir']} "
                         f"prefix lengths {[(k, v['input_ids'].numel()) for k, v in prefixes.items()]}")
            row = replay_win(model, policy, scfg, turns, prefixes)
            for name, source in sources.items():
                row[name]["source_traj"] = source["traj_dir"]
                w.native.log(name, row[name]["decomposition"]["act_nll"])
            rows.append(dict(win=win["traj_dir"], seed=win["seed"], policy_seed=win["policy_seed"], **row))
            del turns, pack, prefixes
    summary = summarize(rows)
    parity = compare_val(summary, reference)
    result = dict(revision=revision, model=args.model, video_budget=args.video_budget, gpu=args.gpu,
                  scope="Offline W411 Val. Post-prefill cache paths, not closed-loop attribution.",
                  units="nats/token. Positive effects raise NLL. Positive utility reduces NLL.",
                  rows=rows, summary=summary, val_parity=parity, wall_s=perf_counter() - start,
                  peak_gib=torch.cuda.max_memory_allocated() / (1 << 30))
    payload = json.dumps(result, allow_nan=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(payload + "\n")
    for source in SOURCES:
        for channel, effects in summary[source]["decomposition"].items():
            print(source, channel, json.dumps(effects))
    print("paired", json.dumps(summary["paired"]["arms"]))
    print("val_parity", json.dumps(parity), path)
    _require(parity["status"] != "fail", f"W411 Val mismatch. Inspect {path} before interpretation")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    worker = argv[:1] == ["_worker"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--video-budget", type=int, choices=BUDGETS, required=True)
    parser.add_argument("--gpu", type=int, choices=w.native.GPUS, required=True)
    args = parser.parse_args(argv[1:] if worker else argv)
    path = w.ROOT / "logs" / f"raw-ablation-{args.model}-vb{args.video_budget}.json"
    if path.exists():
        raise FileExistsError(path)
    if worker:
        _require(os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu), "Expected run_card GPU binding")
        return run(args, path)
    n = w.native
    env = dict(os.environ, ORA_RUNTIME=str(n.R), ORA_REPO=str(n.REPO),
               PYTHONPATH=f"{n.SIM}/layout:{n.SIM}/abc-rigor:{n.REPO}",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    subprocess.run(["python3", "followup-01/run_card.py", str(args.gpu), str(n.NATIVE),
                    "-Bu", "-m", MODULE, "_worker", *argv], cwd=n.R, env=env, check=True)


if __name__ == "__main__":
    main()
