"""Step B: locked, frozen, full-trajectory backward tests using existing visual features.

Run once per arm via run_card.py 1, from ora-runtime, with the native venv's
python -IBu, then this file, HEAD, absolute A directory, arm, and optionally
the absolute all_lm summary.json path for either of the two ablations.

This is a gradient diagnostic. Four copies of one trajectory have no reward
variance. Use supervised policy-token NLL to obtain a nontrivial gradient.
No optimizer, adapter save, simulator, or allocation on another card.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapters import ARMS, P, REPO, check, load_model
from replay import CHANNELS, episode_info

GIB = 1 << 30
EPISODE = P / "workers-rl-1797874020453414819/worker-0/seed-20-policy-20000"
WINDOW = 2
SHORT = 6
RELATIVE_LIMIT = 1e-3
COSINE_FLOOR = 0.99999
EXPECTED = {"all_lm": 18112512, "full_attn_only": 3932160, "gdn_only": 14180352}
now = time.monotonic


def deterministic():
    """Process-local SDPA backward repeatability. Still require pairwise tests."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    torch.use_deterministic_algorithms(True, warn_only=False)
    print("DETERMINISTIC", torch.are_deterministic_algorithms_enabled(), flush=True)


def write(path, obj):
    with path.open("x") as f:
        print(json.dumps(obj, indent=2, allow_nan=False), file=f)


def room():
    if shutil.disk_usage(P).free < 200 * GIB:
        raise RuntimeError("Disk reserve below 200 GiB")


def prerequisites(args):
    check(args.sha)
    assert Path(sys.prefix).resolve() == P / "venv-native"
    directory = args.step_a
    assert directory.is_absolute() and directory.is_relative_to(P)
    path = directory / "summary.json"
    assert path.resolve(strict=True) == path
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    a = json.loads(raw)
    assert a["gate_pass"] is True and a["selected"] in ("split", "whole")
    assert Path(a["episode"]) == EPISODE
    subprocess.run(["git", "-C", REPO, "merge-base", "--is-ancestor", a["sha"], args.sha], check=True)
    prior = None
    if args.arm != "all_lm":
        candidates = ([args.all_lm] if args.all_lm else
                      sorted(P.glob("canary-b-all_lm-*/summary.json"), reverse=True))
        for candidate in candidates:
            assert candidate.is_relative_to(P) and candidate.resolve(strict=True) == candidate
            b = json.loads(candidate.read_bytes())
            if (b.get("gate_pass") is True and b["arm"] == "all_lm" and
                    b["step_a_sha256"] == digest and b["mode"] == a["selected"]):
                assert b["short"]["pass"] and b["group"]["memory"]["peak_gpu_gib"] < 75
                prior = str(candidate)
                break
        if not prior:
            raise RuntimeError("Need a passing all_lm result for this exact Step A")
    source, names, _, manifest = episode_info(EPISODE)
    assert source["seed"] == 20 and source["policy_seed"] == 20000
    assert source["turns"] == len(names) == 184 and source["chunks"] == 173
    return dict(sha=args.sha, step_a=str(directory), step_a_sha256=digest,
                all_lm_summary=prior, arm=args.arm, mode=a["selected"], episode=str(EPISODE),
                manifest=manifest, revision=source["revision"], episode_turns=len(names),
                token_counts={k: source["channels"][k]["token_count"] for k in CHANNELS},
                r=16, alpha=32, window_turns=WINDOW, head_block=1, updates=0, gpu=1,
                text_T=.6, text_k=20, action_T=.5, action_k=None, route_T=.5, route_k=None)


def score(model, kernel, hidden_i, record):
    """One FP32 masked categorical after an exact BF16 1-row vocabulary projection.

    Replay the original labels, using current legal-set logits for normalization.
    Only text (even a sampled 252173 *in text*) has a top-k cutoff. Membership
    is nondifferentiable. Gather again from live logits after making that choice.
    """
    import torch
    kind = record["kind"]
    assert hidden_i.ndim == 1 and record["mask"] == 1 and kind in ("text", "route", "action")
    logits = model.get_base_model().lm_head(hidden_i.reshape(1, 1, -1))[0, 0]
    legal = kernel._indices(kind, record["slot"], logits.device)
    temperature = .6 if kind == "text" else .5
    with torch.no_grad():
        search = logits.index_select(0, legal).float() / temperature
        if not torch.isfinite(search).all():
            raise FloatingPointError("Nonfinite legal logits")
        if kind == "text":
            threshold = search.topk(20).values[-1]
            legal = legal[search >= threshold]
    scores = logits.index_select(0, legal).float() / temperature
    logps = scores.log_softmax(-1)
    lp = logps.masked_fill(legal != record["token"], -torch.inf).amax()
    entropy = -(logps.exp() * logps).sum()
    return lp, entropy


@contextmanager
def counters():
    """Count successful autograd calls to both installed native implementations."""
    from fla.ops.gated_delta_rule.chunk import ChunkGatedDeltaRuleFunction
    from causal_conv1d.causal_conv1d_interface import CausalConv1dFn

    calls = Counter()

    def counted(fn, name):
        def invoke(*args, **kwargs):
            result = fn(*args, **kwargs)
            calls[name] += 1
            return result
        return staticmethod(invoke)

    with ExitStack() as stack:
        for cls in (ChunkGatedDeltaRuleFunction, CausalConv1dFn):
            stack.enter_context(patch.object(cls, "backward", counted(cls.backward, cls.__name__)))
        yield calls


@contextmanager
def monitor():
    """High-water allocator stats plus sampled total device use, including CUDA context."""
    import torch
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    samples, errors = [], []
    stop = threading.Event()
    info = {}

    def sample():
        free, total = torch.cuda.mem_get_info(0)
        samples.append((total - free) / GIB)

    def poll():
        try:
            while not stop.wait(.25):
                sample()
        except Exception as exc:
            errors.append(exc)

    sample()
    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield info
    finally:
        stop.set()
        thread.join()
        torch.cuda.synchronize()
        sample()
        info.update(peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / GIB,
                    peak_gpu_gib=max(samples), whole_gpu_samples=len(samples))
        print("MEMORY", info, flush=True)
    if errors:
        raise errors[0]


def comparison(ref, test):
    import torch
    a, b = ref.double(), test.double()
    n, m = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    if not (n > 0 and m > 0 and torch.isfinite(n + m)):
        raise FloatingPointError("Zero or nonfinite comparison gradient")
    return dict(relative_l2=float(torch.linalg.vector_norm(a-b) / n),
                cosine=float(a.dot(b) / (n * m)), reference_norm=float(n), test_norm=float(m))


class Objective:
    def __init__(self, model, total, focus):
        self.model, self.total, self.focus = model, total, focus
        self.counts, self.nll, self.entropy = Counter(), Counter(), Counter()

    def __call__(self, turn, hidden, kernel):
        import torch
        by_channel = {c: [] for c in CHANNELS}
        for i, decision in enumerate(turn["steps"]):
            if decision["mask"]:
                lp, ent = score(self.model, kernel, hidden[i], decision)
                by_channel[decision["channel"]].append((-lp, ent.detach()))
        loss = {}
        for ch, rows in by_channel.items():
            if not rows:
                continue
            nll = torch.stack([r[0] for r in rows]).sum()
            entropy = torch.stack([r[1] for r in rows]).sum()
            if not torch.isfinite(nll.detach() + entropy):
                raise FloatingPointError(f"Missing sampled token or invalid score, turn {turn['turn']}, {ch}")
            self.counts[ch] += len(rows)
            self.nll[ch] += float(nll.detach())
            self.entropy[ch] += float(entropy)
            # Keep the complete autograd path even on zero-weight windows.
            loss[ch] = nll * (float(self.focus in (None, ch)) / self.total)
        return loss

    def report(self):
        return {ch: dict(tokens=n, mean_entropy=self.entropy[ch]/n, mean_nll=self.nll[ch]/n)
                for ch, n in self.counts.items()}


def traverse(model, policy, cfg, params, out, n_turns, counts, checkpoint, focus=None, scale=1.):
    import torch
    from windows import train_windows
    assert n_turns % WINDOW == 0
    objective = Objective(model, sum(counts.values()), focus)
    stream = train_windows(model, policy, cfg, EPISODE, objective, window_turns=WINDOW,
                           checkpoint=checkpoint)
    torch.cuda.synchronize()
    start = now()
    backward_s = loss_sum = 0.
    with counters() as calls, closing(stream), (out / "windows.jsonl").open("a") as progress:
        for i in range(n_turns // WINDOW):
            room()
            receipt = next(stream)
            assert receipt.last_turn == (i+1) * WINDOW
            loss = receipt.loss * scale
            loss_sum += float(loss.detach())
            torch.cuda.synchronize()
            begin = now()
            loss.backward()
            torch.cuda.synchronize()
            backward_s += now() - begin
            detached = [p.grad.detach() for p in params if p.grad is not None]
            if len(detached) != len(params):
                raise RuntimeError(f"Disconnected LoRA tensors: {len(params)-len(detached)}")
            norms = torch.stack([torch.linalg.vector_norm(g) for g in detached])
            if not torch.isfinite(norms).all():
                raise FloatingPointError(f"Nonfinite gradient at turn {receipt.last_turn}")
            row = dict(focus=focus, turns=n_turns, checkpoint=checkpoint, through_turn=receipt.last_turn,
                       cumulative_grad_norm=float(torch.linalg.vector_norm(norms)),
                       elapsed=now()-start, backward_s=backward_s, calls=dict(calls),
                       reserved_gib=torch.cuda.max_memory_reserved()/GIB)
            room()
            print(json.dumps(row, allow_nan=False), file=progress, flush=True)
            if i == 0 or (i+1) % 20 == 0:
                print("WINDOW", row, flush=True)
            del receipt, loss, detached, norms
        if n_turns == 184:
            assert next(stream, None) is None
    assert calls["ChunkGatedDeltaRuleFunction"] > 0 and calls["CausalConv1dFn"] > 0
    assert objective.counts == Counter(counts), (objective.counts, counts)
    vector = torch.cat([p.grad.detach().reshape(-1) for p in params])
    torch.cuda.synchronize()
    result = dict(checkpoint=checkpoint, turns=n_turns, windows=n_turns//WINDOW, focus=focus,
                  scale=scale, elapsed_s=now()-start, backward_s=backward_s, loss=loss_sum,
                  channels=objective.report(), successful_backward_calls=dict(calls), finite=True)
    print("PASS_DONE", json.dumps(result, allow_nan=False), flush=True)
    return result, vector


def short_test(model, policy, cfg, params, out):
    from replay import episode_info, load_turn
    _, files, shas, _ = episode_info(EPISODE)
    counts = Counter()
    for name in files[:SHORT]:
        turn = load_turn(EPISODE / name, shas[name])
        counts.update(x["channel"] for x in turn["steps"] if x["mask"])
    rows, vectors = [], []
    # First six turns warm both backward kernels. Keep cold and all paired
    # measurements; require all warmed comparisons to pass original limits.
    for flag in (False, False, True, True, False):
        model.zero_grad(set_to_none=True)
        with monitor() as mem:
            row, grad = traverse(model, policy, cfg, params, out, SHORT, counts, flag)
            vectors.append(grad.cpu())
            del grad
        rows.append(dict(**row, memory=mem))
    comparisons = {f"{i}-{j}":comparison(vectors[i],vectors[j])
                   for i in range(len(vectors)) for j in range(i+1,len(vectors))}
    metrics = comparisons["1-2"]
    passed = all(m["relative_l2"] <= RELATIVE_LIMIT and m["cosine"] >= COSINE_FLOOR
                 for pair,m in comparisons.items() if not pair.startswith("0-"))
    result = dict(**metrics, measurements=rows, comparisons=comparisons,
                  max_relative_l2=RELATIVE_LIMIT, min_cosine=COSINE_FLOOR)
    result["pass"] = passed
    write(out / "short.json", result)
    print("SHORT", passed, metrics, flush=True)
    return result


def group_test(model, policy, cfg, params, out, info):
    import torch
    model.zero_grad(set_to_none=True)
    rows = []
    with monitor() as mem:
        start = now()
        previous = None
        for focus in (*CHANNELS, None):
            row, current = traverse(model, policy, cfg, params, out, info["episode_turns"],
                                    info["token_counts"], True, focus=focus, scale=.5)
            delta = current if previous is None else current - previous
            # Divide out the pass coefficient to report the gradient of each
            # channel's NLL sum normalized by the total trajectory token count.
            row["unscaled_grad_norm"] = float(torch.linalg.vector_norm(delta) * 2)
            rows.append(row)
            if focus is None:
                residual = comparison(delta, previous)
            previous = current
        elapsed = now() - start
        grad_norm = float(torch.linalg.vector_norm(current))
    assert all(math.isfinite(r["unscaled_grad_norm"]) for r in rows) and 0 < grad_norm < math.inf
    return dict(G=4, unique_trajectories=1, memory=mem, group_wall_s=elapsed,
                backward_s=sum(x["backward_s"] for x in rows), cumulative_grad_norm=grad_norm,
                grad_norm={r["focus"]:r["unscaled_grad_norm"] for r in rows[:3]},
                channel_sum_vs_full=residual, passes=rows, finite=True,
                loss=sum(r["loss"] for r in rows),
                objective="Policy-token mean NLL. Replay labels under the Step B distribution.",
                accumulation="All 184 turns on each pass. 0.5*(think + action + done + all). "
                             "Zero-weight decisions still traverse the graph. No parameter updates.",
                within_vram=max(mem["peak_gpu_gib"], mem["peak_reserved_gib"]) < 75)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    parser.add_argument("step_a", type=Path)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("all_lm", type=Path, nargs="?")
    args = parser.parse_args()
    info = prerequisites(args)
    out = P / f"canary-b-{args.arm}-{time.time_ns()}"
    out.mkdir()
    print("STEP_B_DIR", out, flush=True)
    write(out / "run.json", info)
    try:
        deterministic()
        import replay
        original = replay.load_turn

        def load(*a, **kw):
            turn = original(*a, **kw)
            turn["canary_mode"] = info["mode"]
            return turn

        model, policy, cfg = load_model(args.arm)
        try:
            os.chdir(out)
            params = [p for p in model.parameters() if p.requires_grad]
            versions = [p._version for p in params]
            info["trainable_params"] = sum(p.numel() for p in params)
            info["projections"] = len(params) // 2
            assert info["trainable_params"] == EXPECTED[args.arm]
            with patch.object(replay, "load_turn", load):
                if args.arm == "all_lm":
                    info["short"] = short_test(model, policy, cfg, params, out)
                    if not info["short"]["pass"]:
                        raise RuntimeError("Short checkpoint gradient comparison failed")
                info["group"] = group_test(model, policy, cfg, params, out, info)
            assert versions == [p._version for p in params]
            info["gate_pass"] = (info["group"]["finite"] and
                                 (args.arm != "all_lm" or info["group"]["within_vram"]))
        finally:
            policy.encoder.close()
    except Exception as exc:
        info.update(gate_pass=False, error_type=type(exc).__name__, error=str(exc)[:600])
        write(out / "summary.json", info)
        raise
    write(out / "summary.json", info)
    print("STEP_B_END", args.arm, info["gate_pass"], info["group"]["memory"],
          info["group"]["group_wall_s"], info["group"]["grad_norm"], flush=True)
    if not info["gate_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
