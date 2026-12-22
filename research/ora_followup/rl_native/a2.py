"""A2: paired first-action controls from the same incremental Turn 1 state.

The caller owns the native model, lock and no-grad/disable_adapter scopes.
Only the fourth branch substitutes the HF torch chunk rule. All use identical
convolution dispatch, attention backend and one-position vocabulary scoring.
"""
from __future__ import annotations

import csv
import inspect
import json
import shutil
import statistics
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch


def tensors(s):
    from transformers.cache_utils import DynamicLayer, LinearAttentionLayer
    for i, layer in enumerate(s.cache.layers):
        if type(layer) is DynamicLayer:
            yield (i, "keys"), layer.keys
            yield (i, "values"), layer.values
        else:
            assert type(layer) is LinearAttentionLayer
            yield (i, "conv_states"), layer.conv_states[0]
            yield (i, "recurrent_states"), layer.recurrent_states[0]


def isolated(s):
    from windows import _fork
    branch = _fork(s)
    for (i, name), v in tensors(s):
        layer = branch.cache.layers[i]
        if name in ("keys", "values"):
            setattr(layer, name, v.clone())
        else:
            getattr(layer, name)[0] = v.clone()
    return branch


def same_state(a, b, *, kv_only=False):
    import torch
    assert (a.resident_tokens, a.next_position) == (b.resident_tokens, b.next_position)
    count = 0
    for (k, x), (j, y) in zip(tensors(a), tensors(b), strict=True):
        assert k == j and x.data_ptr() != y.data_ptr(), k
        if not kv_only or k[1] in ("keys", "values"):
            assert torch.equal(x, y), ("changed cache", k)
            count += 1
    assert count == (16 if kv_only else 64)


@contextmanager
def audit_kernels(model, branch, label, lengths):
    """At actual kernel boundaries check the incoming state and outgoing write."""
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from timing import resolve

    indices = [i for i, layer in enumerate(model.get_base_model().model.language_model.layers)
               if hasattr(layer, "linear_attn")]
    assert len(indices) == 24
    keys = ("causal_conv1d_fn", "causal_conv1d_update",
            "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")
    saved = {k: getattr(qwen, k) for k in keys}
    ref, native = resolve(saved[keys[2]])
    assert native is not ref and native.__module__.startswith("fla")
    params = inspect.signature(ref).parameters
    calls = Counter()
    state = {}
    prior = {i: (branch.cache.layers[i].conv_states[0].clone(),
                 branch.cache.layers[i].recurrent_states[0].clone()) for i in indices}
    visits = Counter()

    def enter(layer, args):
        i = layer.layer_idx
        assert not state and i in prior and visits[i] < len(lengths)
        conv, rec = prior[i]
        state.update(index=i, n=lengths[visits[i]], old_conv=conv, old_rec=rec)
        visits[i] += 1

    def wrap(name):
        def call(*args, **kwargs):
            i, n = state["index"], state["n"]
            where = (label, i, visits[i], name)
            calls[name] += 1
            if name in keys[:2]:
                assert "conv_tail" not in state and (name == keys[1]) == (n == 1), where
                old, x = state["old_conv"], args[0]
                width = old.shape[-1]
                if n == 1:
                    assert torch.equal(args[1], old), ("conv update state", where)
                    full = torch.cat((old, x.reshape(*old.shape[:-1], 1)), dim=-1)
                else:
                    assert x.shape[-1] == width + n, ("conv prefix length", where)
                    assert torch.equal(x[..., :width], old), ("conv prefill state", where)
                    full = x
                state["conv_tail"] = full[..., -width:].clone()
            else:
                assert "out_rec" not in state and (name == keys[3]) == (n == 1), where
                assert args[0].shape[1] == n and kwargs["output_final_state"], where
                rec = kwargs["initial_state"]
                assert rec is not None and torch.equal(rec, state["old_rec"]), ("GDN initial_state", where)
            if label == "whole_torch" and name == keys[2]:
                value = ref(*args, **{k: v for k, v in kwargs.items() if k in params})
            else:
                value = saved[name](*args, **kwargs)
            if name in keys[2:]:
                state["out_rec"] = value[1].clone()
            return value
        return call

    def leave(layer, args, output):
        i = state["index"]
        cache = branch.cache.layers[i]
        assert layer.layer_idx == i
        conv, rec = cache.conv_states[0], cache.recurrent_states[0]
        assert torch.equal(conv, state["conv_tail"]), ("conv write", label, i, visits[i])
        assert torch.equal(rec, state["out_rec"].to(rec)), ("recurrent write", label, i, visits[i])
        prior[i] = (conv.clone(), rec.clone())
        state.clear()

    with ExitStack() as stack:
        for i in indices:
            gdn = model.get_base_model().model.language_model.layers[i].linear_attn
            stack.callback(gdn.register_forward_pre_hook(enter).remove)
            stack.callback(gdn.register_forward_hook(leave).remove)
        for key in keys:
            stack.enter_context(patch.object(qwen, key, wrap(key)))
        yield calls
    assert not state and all(visits[i] == len(lengths) for i in indices)
    for name, single in zip(keys, (False, True, False, True), strict=True):
        assert calls[name] == 24 * sum((n == 1) == single for n in lengths), (label, name, calls)


def perturb(t, j, kernel):
    """Replace a *consumed* future FSQ input without changing shape or positions."""
    changed = dict(t, ids=t["ids"].clone(), steps=list(t["steps"]))
    r = t["steps"][j]
    alt = next(k for k in r["support"] if k != r["token"] and k in kernel.slots[j])
    changed["ids"][t["n_input"] + j] = alt
    changed["steps"][j] = dict(r, token=alt, lp=r["logps"][r["support"].index(alt)])
    return changed


def control(model, snap, t, kernel, label, out):
    import torch
    from distribution import compare_many
    from replay import distributions
    # When launched as a script, use the caller's existing module.
    main = sys.modules["__main__"]
    if Path(getattr(main, "__file__", "")).name == "canary_a.py":
        forward = main.forward
    else:
        from canary_a import forward

    n = t["n_input"]
    mode = "whole" if label == "whole_torch" else label
    lengths = {"tokenwise": [n] + [1] * 7, "whole": [n + 7], "split": [n, 7]}[mode]

    def execute(turn):
        assert shutil.disk_usage(out).free >= 200 << 30
        s = isolated(snap)
        same_state(s, snap)
        with audit_kernels(model, s, label, lengths) as calls:
            result = forward(model, s, turn, mode)
        assert s.turn == 2 and result.shape[0] == len(t["steps"])
        same_state(s, snap, kv_only=True)
        assert torch.isfinite(result).all()
        return result, dict(calls)

    orig, calls = execute(t)
    again, _ = execute(t)
    repeat_max = (orig.float() - again.float()).abs().max().item()
    # For the decision at offset j, the token at input index n+j and all
    # later tokens are future. Compare hidden vectors before any head rounding.
    tests = []
    for j in range(5):
        changed, _ = execute(perturb(t, j, kernel))
        delta = (orig.float() - changed.float()).abs()
        early = delta[:j+1].max().item()
        later = delta[j+1].max().item()
        tests.append(dict(mutated_slot=j, checked_decisions=j+1,
                          prior_max_abs=early, next_hidden_max_abs=later))
        if repeat_max or early or not later:
            # A non-reproducible forward is inconclusive, not proof of leakage.
            raise AssertionError(("causal control", label, j, repeat_max, early, later))
    decisions = []
    for indices, records, ds in distributions(model, t, orig, kernel, block=1):
        rec, = records
        cmp, = compare_many(ds, records)
        decisions.append(dict(slot=indices[0], token=rec["token"], channel=rec["channel"],
                              rollout_lp=rec["lp"], **cmp))
    assert [d["slot"] for d in decisions] == list(range(5))
    diffs = [x["abs_diff"] for x in decisions]
    finite = all(x is not None for x in diffs)
    k3 = [x["k3"] for x in decisions]
    row = dict(mode=label, decisions=5, sampled_missing=sum(d["missing"] for d in decisions),
               mean_abs_diff=statistics.mean(diffs) if finite else None,
               median_abs_diff=statistics.median(diffs) if finite else None,
               max_abs_diff=max(diffs) if finite else None,
               route_abs_diff=diffs[0], action_mean_abs_diff=statistics.mean(diffs[1:]) if finite else None,
               kl_ref_init=statistics.mean(k3) if None not in k3 else None,
               support_changes=sum(not d["support_equal"] for d in decisions),
               repeat_hidden_max_abs=repeat_max, causal_prefix_max_abs=max(x["prior_max_abs"] for x in tests),
               conv_checks=24*len(lengths), recurrent_checks=24*len(lengths))
    return dict(metrics=row, lengths=lengths, kernel_calls_per_forward=calls, tokens=decisions,
                causal_controls=tests)


def run(model, policy, cfg, session, turn2, kernel, out):
    import torch
    from replay import validate_turn
    out = Path(out)
    assert __debug__ and not torch.is_grad_enabled()
    assert session.turn == 1 and session.resident_tokens > 0
    assert turn2["turn"] == 2 and turn2["kind"] == "action"
    assert turn2["ids"].numel() == turn2["n_input"] + 7
    validate_turn(turn2, session, policy, kernel)
    snap = isolated(session)
    rows = []
    result = dict(pass_checks=False, resident_before=snap.resident_tokens,
                  next_position_before=snap.next_position, head_block=1, branches=rows)
    try:
        for label in ("tokenwise", "split", "whole", "whole_torch"):
            same_state(session, snap)
            row = control(model, snap, turn2, kernel, label, out)
            same_state(session, snap)
            rows.append(row)
            print("A2", row["metrics"], flush=True)
        result["pass_checks"] = True
    except Exception as exc:
        result["failure"] = repr(exc)
        raise
    finally:
        with (out/"a2.json").open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        if rows:
            with (out/"a2.csv").open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]["metrics"]))
                writer.writeheader()
                writer.writerows(row["metrics"] for row in rows)
    return result
