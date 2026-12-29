"""Phase A.2. Offline preference learning on W411 pairs and a separate CFG probe.

check-data is CPU-only. verify replays a real pair with gradients and no step.
train starts from a completed W411 checkpoint. Run both via run_card.py.
cfg delegates to the isolated, two-session inference controller.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import random
import sys

from .cfg_probe import PairedDecode, guided_logits, run_retry

__all__ = ["PairedDecode", "guided_logits", "run_retry", "Objective", "verify", "train"]


@dataclass(frozen=True)
class Pair:
    win: dict
    fail: dict

    @property
    def seed(self):
        return int(self.win["seed"])


def training_pairs(index) -> list[Pair]:
    from . import wave4_1_1 as w

    pairs = []
    for task in w.PILOT_TASKS:
        scenes = {}
        for e in index["tasks"][task]:
            if int(e["seed"]) in w.FIXED_TRAIN_ENV_SEEDS and e["saved_turns"] >= 2:
                scenes.setdefault(int(e["seed"]), []).append(e)
        for _, rows in sorted(scenes.items()):
            rows.sort(key=lambda x: int(x["policy_seed"]))
            for win in (x for x in rows if x["final_success"]):
                fail = next((x for x in rows if not x["final_success"]
                             and int(x["policy_seed"]) != int(win["policy_seed"])), None)
                if fail:
                    pairs.append(Pair(win, fail))
    if len(pairs) != 25 or len({p.seed for p in pairs}) != 25:
        raise ValueError("Expected the 25 distinct Phase A training scenes")
    return pairs


def epoch_plan(pairs, rng, dropout=0.2, *, negative_rng, dropout_rng):
    """Draw negatives in canonical scene order, independently of shuffle and BC masks."""
    if len({id(rng), id(negative_rng), id(dropout_rng)}) != 3:
        raise ValueError("Shuffle, mismatch and dropout require independent generators")
    if not 0 <= dropout <= 1:
        raise ValueError("Invalid dropout fraction")
    canonical = sorted(pairs, key=lambda p: p.seed)
    other = {p.seed: negative_rng.choice([q.fail for q in canonical if q.seed != p.seed
                                          and q.fail["task_id"] == p.win["task_id"]])
             for p in canonical}
    drop = set(dropout_rng.sample([p.seed for p in canonical], round(len(pairs) * dropout)))
    return [(p, other[p.seed], p.seed in drop) for p in rng.sample(canonical, len(pairs))]


def load_record(entry, filename="turns.pt"):
    import torch
    from .collect import ROOT

    return torch.load(ROOT / entry["traj_dir"] / filename, map_location="cpu", weights_only=False)


def check_alignment(pair, win, fail, memory):
    """Check the actual bytes/state of o0 and the 16 one-chunk failure transitions."""
    for entry, pack in ((pair.win, win), (pair.fail, fail)):
        if any(pack[k] != entry[k] for k in ("task_id", "seed", "policy_seed", "final_success")):
            raise ValueError(f"Manifest/trajectory mismatch at {pair.seed}")
    if (not win["final_success"] or fail["final_success"] or memory["is_win"]
            or win["policy_seed"] == fail["policy_seed"]
            or any(win[k] != fail[k] for k in ("task_id", "seed", "prompt"))
            or win["obs_by_chunk"][1] != fail["obs_by_chunk"][1]):
        raise ValueError(f"Invalid counterfactual pair at {pair.seed}")
    observations = fail["obs_by_chunk"]
    actions = {t["chunk_idx"]: t["generated"][:5] for t in fail["turns"] if t["kind"] == "action"}
    chunks = memory["transition_chunks"]
    if len(chunks) != 16 or memory["prompt"] != fail["prompt"]:
        raise ValueError(f"Invalid failure record at {pair.seed}")
    for c, act in zip(chunks, memory["act_slots"].tolist(), strict=True):
        if c not in observations or c + 1 not in observations or actions.get(c) != act:
            raise ValueError(f"Misaligned failure action at {pair.seed}/{c}")


def checked_pair(pair):
    win, fail = load_record(pair.win), load_record(pair.fail)
    check_alignment(pair, win, fail, load_record(pair.fail, "rich_exp_v3.pt"))
    return win, fail


def initial_pair(win, fail):
    """Compare recorded actions by physical chunk. Only identical pre-action histories qualify."""
    if win["prompt"] != fail["prompt"] or win["obs_by_chunk"][1] != fail["obs_by_chunk"][1]:
        raise ValueError("Unmatched initial observation")
    actions, openings = [], []
    for pack in (win, fail):
        turns = pack["turns"]
        by_chunk = {}
        for i, t in enumerate(turns):
            if t["kind"] != "action":
                continue
            c = t["chunk_idx"]
            if c in by_chunk or len(t["generated"]) < 5:
                raise ValueError(f"Invalid action at chunk {c}")
            if not by_chunk:
                if c != 1 or any(h["chunk_idx"] != 1 for h in turns[:i]):
                    raise ValueError("Expected the first action at chunk 1")
                openings.append(turns[:i])
            by_chunk[c] = t["generated"][:5]
        if not by_chunk:
            raise ValueError("Missing initial action")
        actions.append(by_chunk)
    a, b = actions
    first_diff = next((c for c in sorted(a.keys() & b.keys()) if a[c] != b[c]), None)
    same = openings[0] == openings[1]
    return dict(opening_equal=same, distinct_init=a[1] != b[1],
                eligible_init=same and a[1] != b[1], first_diff_chunk=first_diff,
                chosen_fsq=a[1], rejected_fsq=b[1])


def audit_pairs(pairs):
    from collections import Counter

    rows = [dict(seed=p.seed, **initial_pair(*checked_pair(p))) for p in pairs]
    return dict(aligned_pairs=len(rows), seeds=[p.seed for p in pairs], failure_transitions=len(rows) * 16,
                n_shared_opening=sum(r["opening_equal"] for r in rows),
                n_distinct_init=sum(r["distinct_init"] for r in rows),
                n_eligible_init=sum(r["eligible_init"] for r in rows),
                first_diff_histogram=dict(Counter(str(r["first_diff_chunk"]) for r in rows)),
                pairs=rows)


def share_initial_context(chosen, rejected):
    """Use the very same prepared opening, o0 features and M-RoPE positions.

    The first action's teacher-forced inputs must still contain its OWN earlier
    FSQ slots. No observation after chunk 1 enters either initial likelihood.
    """
    import torch

    i = next(i for i, pt in enumerate(chosen) if pt["kind"] == "action")
    a, b = chosen[i], rejected[i]
    if b["kind"] != "action" or a["chunk_idx"] != 1 or b["chunk_idx"] != 1:
        raise ValueError("Unmatched first action turn")
    ids = a["full_ids"]
    tokens = torch.cat((ids[:a["n_input"]], ids.new_tensor(b["targets"][:-1])))
    return chosen[:i] + [dict(a, targets=b["targets"], full_ids=tokens)] + rejected[i+1:]


@dataclass(frozen=True)
class Objective:
    beta: float = 20.0
    lambda_dpo: float = 0.04
    lambda_ct: float = 0.2
    gamma: float = 0.015
    # Use a separate scale for just five tokens. A0 starts with a coefficient
    # of .02 at the frozen reference, bounded by .04 on the initial mean.
    beta_init: float = 2.0
    lambda_dpo_init: float = 0.0
    w_fsq: float = 1.0
    w_route: float = 1.0
    w_motor: float = 1.0
    w_think: float = 0.25
    score_mode: str = "motor_mean"
    bc_mode: str = "split"


def logp(stats, obj=Objective()):
    if obj.score_mode == "fsq_mean":
        return -stats["fsq_nll"]
    if obj.score_mode == "motor_mean":
        return -stats["act_nll"]
    if obj.score_mode == "weighted_mean":
        return -(obj.w_motor * stats["act_nll"] + obj.w_think * stats["text_nll"])
    raise ValueError(f"Unknown score mode: {obj.score_mode}")


def reference_record(stats, obj):
    record = dict(score_mode=obj.score_mode, w_motor=obj.w_motor, w_think=obj.w_think)
    for branch in ("chosen", "rejected"):
        s = stats[branch]
        record[branch] = dict(s, score=logp(s, obj))
        if "fsq_init_nll" in s:
            record[branch]["init_score"] = -s["fsq_init_nll"]
    return record


CHANNELS = ("fsq_nll", "route_nll", "text_nll", "fsq_init_nll")
COUNTS = ("n_fsq", "n_route", "n_text", "n_fsq_init")


def score_gradients(stats, reference, obj):
    """Weights on three channel means and an overlapping five-slot readout.

    dpo_traj uses two different rollout histories with a common memory.
    dpo_init uses only the common pre-action state. The label is eventual
    success, not an intervention establishing a causal effect of action 1.
    Keep the original two-channel interface for pre-A0 records and tests.
    """
    import torch
    from torch.nn import functional as F

    split = "fsq_nll" in stats["chosen"]
    channels = CHANNELS if split else ("act_nll", "text_nll")
    count_keys = COUNTS if split else ("n_act", "n_text")
    means = torch.tensor([[s[k] for k in channels] for s in stats.values()],
                         dtype=torch.float64, requires_grad=True)
    counts = [[s[k] for k in count_keys] for s in stats.values()]
    if any(n[0] <= 0 or min(n) < 0 or (split and (n[0] % 5 or n[1] < n[0] // 5 or n[3] != 5))
           for n in counts):
        raise ValueError(f"Invalid W411 token counts: {counts}")
    rows = {}
    for k, values in zip(stats, means, strict=True):
        row = dict(zip(channels, values, strict=True))
        if split:
            # One sampled token carries BOTH route and the first FSQ slot.
            nf, nr = stats[k]["n_fsq"], stats[k]["n_route"]
            row["act_nll"] = (nf * row["fsq_nll"] + nr * row["route_nll"]) / (nf + nr - nf // 5)
        rows[k] = row
    ll = {k: logp(row, obj) for k, row in rows.items()}
    bc = rows.get("empty", rows["chosen"])
    if split and obj.bc_mode == "split":
        fbc = obj.w_fsq * bc["fsq_nll"] + obj.w_route * bc["route_nll"] + obj.w_think * bc["text_nll"]
    else:
        fbc = obj.w_motor * bc["act_nll"] + obj.w_think * bc["text_nll"]
    if isinstance(reference, dict):
        if (reference["score_mode"] != obj.score_mode or
                (obj.score_mode == "weighted_mean" and
                 (reference["w_motor"], reference["w_think"]) != (obj.w_motor, obj.w_think))):
            raise ValueError("Reference and policy score definitions differ")
        ref = (reference["chosen"]["score"], reference["rejected"]["score"])
    else:
        ref = reference
    ratio = (ll["chosen"] - ref[0]) - (ll["rejected"] - ref[1])
    dpo = F.softplus(-obj.beta * ratio)
    terms = {"fbc": fbc, "dpo_traj" if split else "dpo": obj.lambda_dpo * dpo}
    if "random" in ll:
        gap = ll["chosen"] - ll["random"]
        ct = F.relu(obj.gamma - gap)
        terms["ct"] = obj.lambda_ct * ct
    elif obj.lambda_ct or set(stats) != {"chosen", "rejected"}:
        raise ValueError("Only a memory-free pair may omit the mismatch branch")
    init_ratio = dpo_init = means.sum() * 0
    eligible = False
    if split:
        flags = [stats[k]["eligible_init"] for k in ("chosen", "rejected")]
        if flags[0] != flags[1]:
            raise ValueError("Inconsistent initial pair mask")
        eligible = flags[0]
        if obj.lambda_dpo_init and isinstance(reference, dict) and any(
                reference[k].get("eligible_init") != eligible for k in ("chosen", "rejected")):
            raise ValueError("Reference initial mask differs")
        if eligible and obj.lambda_dpo_init:
            if not isinstance(reference, dict):
                raise ValueError("Missing paired initial reference")
            init_ratio = ((-rows["chosen"]["fsq_init_nll"] - reference["chosen"]["init_score"])
                          - (-rows["rejected"]["fsq_init_nll"] - reference["rejected"]["init_score"]))
            dpo_init = F.softplus(-obj.beta_init * init_ratio)
        terms["dpo_init"] = obj.lambda_dpo_init * dpo_init
    elif obj.lambda_dpo_init:
        raise ValueError("Initial DPO requires split FSQ statistics")
    loss = sum(terms.values())
    grads = {name: torch.autograd.grad(term, means, retain_graph=True)[0]
             for name, term in terms.items()}
    weights = sum(grads.values())
    by_term = {name: dict(zip(stats, grad.tolist(), strict=True))
               for name, grad in grads.items()}
    metrics = dict(loss=loss.item(), fbc=fbc.item(), dpo=dpo.item(), dpo_traj=dpo.item(),
                   preference=ratio.item(),
                   dpo_init=dpo_init.item(), preference_init=init_ratio.item(),
                   init_active=bool(eligible and obj.lambda_dpo_init),
                   score_mode=obj.score_mode, bc_mode=obj.bc_mode if split else "motor",
                   logp={k: x.item() for k, x in ll.items()},
                   counts=counts, count_channels=list(count_keys), branches=stats,
                   grad_channels=list(channels), grad_weights=by_term)
    if "random" in ll:
        metrics.update(ct=ct.item(), memory_gap=gap.item())
    if (not all(math.isfinite(metrics[name]) for name in ("loss", "preference", "preference_init"))
            or not math.isfinite(metrics.get("memory_gap", 0.0))
            or not torch.isfinite(means).all() or not torch.isfinite(weights).all()):
        raise FloatingPointError(metrics)
    return dict(zip(stats, weights.tolist(), strict=True)), metrics


def backward_pair(replay, reference, obj, *, drop=False, scale=1.0, memless=False):
    """Two passes, one window graph at a time. No optimizer step between branches."""
    if memless and (drop or obj.lambda_ct):
        raise ValueError("Memless-DPO has neither a BC context switch nor a margin")
    branches = ["chosen", "rejected"]
    if not memless:
        branches += ["random"] + (["empty"] if drop else [])
    stats = {k: replay(k, backward=False) for k in branches}
    if reference is None:
        reference = reference_record(stats, obj)
    weights, metrics = score_gradients(stats, reference, obj)
    split = "fsq_nll" in stats["chosen"]
    names = ("w_fsq", "w_route", "w_think", "w_init") if split else ("w_motor", "w_think")
    for k, coeff in weights.items():
        if not any(coeff):
            continue
        again = replay(k, backward=True, loss_scale=scale, **dict(zip(names, coeff, strict=True)))
        exact = (*COUNTS, "eligible_init", "n_act") if split else ("n_act", "n_text")
        floats = (*CHANNELS, "act_nll") if split else ("act_nll", "text_nll")
        if (any(stats[k][n] != again[n] for n in exact)
                or any(not math.isclose(stats[k][n], again[n], abs_tol=1e-8, rel_tol=1e-7)
                       for n in floats)):
            raise RuntimeError(f"Non-reproducible {k} replay: {stats[k]} vs {again}")
    return metrics


def turn_nll(model, hidden, pt, protocol, route_ids, slot_ids, terminal_b_id):
    """Return sums and counts in FSQ / Route / Think order, on legal supports.

    The first action token is also the route decision (HFSession._sample).
    Factor P(a0) = P(Act) P(a0 | Act) on the SAME logits. No extra token,
    and no Think/Done logits in the five conditional FSQ cross-entropies.
    """
    import torch
    from . import wave4_1_1 as w

    if pt["kind"] != "action":
        if pt["kind"] not in ("text", "done", "truncated"):
            raise ValueError(f"Unknown turn kind {pt['kind']}")
        text, nt, route, nr = w._legal_turn_nll(model, hidden, pt, protocol, route_ids,
                                               slot_ids, terminal_b_id)
        if nr != int(not pt["forced_opening"]):
            raise ValueError("Illegal non-action route")
        return (hidden.new_zeros(()), route, text), (0, nr, nt)
    if len(slot_ids) != 5 or len(pt["targets"]) < 5 or pt["forced_opening"]:
        raise ValueError("Expected five action slots after an unforced route")
    logits = model.get_base_model().lm_head(hidden[:5].unsqueeze(0))[0].float()
    slots = [row.index_select(0, ids) for row, ids in zip(logits, slot_ids, strict=True)]
    route = torch.logsumexp(logits[0].index_select(0, route_ids), 0) - torch.logsumexp(slots[0], 0)
    fsq = sum(torch.nn.functional.cross_entropy(x[None], (ids == token).nonzero(as_tuple=True)[0])
              for x, ids, token in zip(slots, slot_ids, pt["targets"][:5], strict=True))
    return (fsq, route, hidden.new_zeros(())), (5, 1, 0)


def _checkpoint_turn(model, cursor, pt):
    """Follow W411's private KV/GDN writes and non-reentrant checkpoint path."""
    import torch
    from torch.utils.checkpoint import checkpoint
    from transformers.cache_utils import LinearAttentionLayer
    from . import wave4_1_1 as w

    state = [x for lay in cursor._kv for x in (lay.keys, lay.values) if x is not None]
    for layer in cursor.cache.layers:
        if type(layer) is LinearAttentionLayer:
            for attr in ("conv_states", "recurrent_states"):
                d = getattr(layer, attr, None)
                if isinstance(d, dict) and d.get(0) is not None:
                    state.append(d[0])

    def run(*_args):
        branch = w._fork(cursor)
        with w._private_writes(branch):
            h = w._forward_turn(model, branch, pt)
        return h.clone(), branch

    args = state or [torch.empty(0, device=cursor.device)]
    return checkpoint(run, *args, use_reentrant=False, preserve_rng_state=True)


def replay_episode(model, policy, scfg, turns, *, window_turns, backward, eligible_init,
                   encoder=None, rich_exp=None, prep_raw=None, loss_scale=1.,
                   w_fsq=0., w_route=0., w_think=0., w_init=0.):
    """W411 hybrid truncated BPTT. Add the initial readout only at action 1."""
    import asyncio
    import torch
    from research.ora_sim.hf_session import HFSession
    from . import wave4_1_1 as w

    nf = 5 * sum(pt["kind"] == "action" for pt in turns)
    nr = sum(not pt["forced_opening"] for pt in turns)
    nt = sum(max(0, len(pt["targets"]) - (3 if pt["kind"] == "text" else 1))
             for pt in turns if pt["kind"] != "action")
    if not nf or not nr:
        raise ValueError("Missing action or route tokens")
    coeff = (w_fsq / nf, w_route / nr, w_think / max(1, nt))
    proto = policy.protocol
    hf = HFSession(model, scfg, proto, None, (policy.terminal_id, policy.terminal_b_id), "cf-dpo", 0)
    asyncio.run(hf.open())
    sums, seen = [0.] * 3, [0] * 3
    init, l_mem = None, 0
    try:
        cursor = w._fork(hf)
        with torch.set_grad_enabled(backward):
            if encoder is not None:
                z = encoder(rich_exp, model.get_input_embeddings())
                l_mem = w.prefill_latent_memory(model, policy, cursor, z, with_grad=backward)["l_mem"]
            elif prep_raw is not None:
                l_mem = w.prefill_raw_experience(model, cursor, prep_raw, with_grad=backward)["l_mem"]
            for idx, i in enumerate(range(0, len(turns), window_turns)):
                if backward and l_mem and idx and (encoder is not None or idx % 4 == 0):
                    w._reattach_mem_kv(model, policy, scfg, cursor, encoder=encoder,
                                       rich_exp=rich_exp, prep_raw=prep_raw, l_mem=l_mem)
                loss = None
                for pt in turns[i:i + window_turns]:
                    if backward:
                        h, cursor = _checkpoint_turn(model, cursor, pt)
                    else:
                        h = w._forward_turn(model, cursor, pt)
                    values, counts = turn_nll(model, h, pt, proto, hf._route, hf._slots, policy.terminal_b_id)
                    first = counts[0] and pt["chunk_idx"] == 1
                    if first:
                        if init is not None:
                            raise ValueError("Duplicate first action")
                        init = values[0].detach().item() / 5
                    for j, (value, n) in enumerate(zip(values, counts, strict=True)):
                        if not n:
                            continue
                        seen[j] += n
                        sums[j] += value.detach().item()
                        weight = coeff[j] + (w_init / 5 if first and j == 0 else 0.)
                        if backward and weight:
                            term = value * (weight * loss_scale)
                            loss = term if loss is None else loss + term
                if loss is not None:
                    loss.backward()
                cursor = w._fork(cursor, detach=True)
    finally:
        asyncio.run(hf.close())
    if seen != [nf, nr, nt] or init is None:
        raise RuntimeError(f"Unexpected channel counts: {seen}, init={init}")
    n_act = nf + nr - nf // 5
    return dict(fsq_nll=sums[0] / nf, route_nll=sums[1] / nr, text_nll=sums[2] / max(1, nt),
                fsq_init_nll=init, n_fsq=nf, n_route=nr, n_text=nt, n_fsq_init=5,
                act_nll=(sums[0] + sums[1]) / n_act, n_act=n_act, eligible_init=eligible_init)


def fresh_encoder(seed, out_scale, hidden_size=4096):
    """Reproduce the same CPU initialization regardless of LoRA construction RNG."""
    import torch
    from . import wave4_1_1 as w

    if not math.isfinite(out_scale) or out_scale <= 0:
        raise ValueError("A clean encoder needs a finite positive out_scale")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        encoder = w.RichLatentMemoryFormer(hidden_size=hidden_size, k_lat=32)
        encoder.out_scale.fill_(out_scale)
    return encoder


def adapter_state(folder):
    import torch
    from safetensors.torch import load_file

    cfg = json.loads((folder / "adapter_config.json").read_text())
    state = load_file(str(folder / "adapter_model.safetensors"), device="cpu")
    if (len(state) != 304 or cfg["peft_type"] != "LORA" or cfg["r"] != 16 or cfg["lora_alpha"] != 32
            or not all(torch.isfinite(x).all() for x in state.values())):
        raise ValueError(f"Invalid W411 LoRA checkpoint: {folder}")
    return state


class W411Replay:
    """One resident model. Freeze the reference by scoring all pairs before any update."""

    def __init__(self, args):
        import torch
        from peft import set_peft_model_state_dict, get_peft_model_state_dict
        from . import wave4_1_1 as w

        self.clean = args.init_mode == "clean_memless"
        # A0 needs the latent optimizer group. The Memless run has enc_lr=0.
        self.cfg = dict(w.W411_RUNS["w411_latent_fail" if self.clean else args.model])
        self.cfg.pop("gpu", None)
        folder = w.ROOT / "checkpoints" / args.model / "final"
        state = adapter_state(folder)
        self.model, self.policy, self.session = w.load_trainable_ora(self.cfg["arm"], dropout=0.0)
        expected = get_peft_model_state_dict(self.model, save_embedding_layers=False)
        if state.keys() != expected.keys() or any(x.shape != expected[k].shape for k, x in state.items()):
            raise ValueError(f"LoRA projection mismatch for {folder}")
        set_peft_model_state_dict(self.model, state)
        self.model.eval()
        self.encoder = None
        self.initial_geometry = None
        if self.cfg["rep"] == "latent":
            if self.clean:
                from .cf_encoder_audit import audit_encoder
                self.encoder = fresh_encoder(args.seed, args.init_out_scale, self.policy.hidden_size)
                self.initial_geometry = audit_encoder(self.encoder)
            else:
                self.encoder = w.RichLatentMemoryFormer(hidden_size=self.policy.hidden_size, k_lat=self.cfg["k_lat"])
                self.encoder.load_state_dict(torch.load(folder / "rich_encoder.pt", map_location="cpu", weights_only=True))
            # Disable the no_grad-only MHA fast path during both passes. Dropout is zero.
            self.encoder.to(self.model.get_input_embeddings().weight.device).train()

    def groups(self):
        yield dict(params=[p for p in self.model.parameters() if p.requires_grad], lr=self.cfg["lr"])
        if self.encoder is not None:
            yield dict(params=list(self.encoder.parameters()), lr=self.cfg["enc_lr"])

    def prepare(self, pair, random_failure=None):
        from . import wave4_1_1 as w

        win, fail = checked_pair(pair)
        init = initial_pair(win, fail)
        chosen, rejected = (w.precompute_episode_inputs(self.model, self.policy, p) for p in (win, fail))
        if init["opening_equal"]:
            rejected = share_initial_context(chosen, rejected)

        def memory(entry):
            rich = load_record(entry, "rich_exp_v3.pt")
            if self.encoder is not None:
                return dict(encoder=self.encoder, rich_exp=rich)
            return dict(prep_raw=w.prepare_raw_experience_prefix(self.policy, rich, video_budget=self.cfg["video_budget"]))

        if self.cfg["rep"] == "none" and random_failure is not None:
            raise ValueError("A memory-free replay cannot use a mismatched prefix")
        actual = {} if self.cfg["rep"] == "none" else memory(pair.fail)
        context = dict(chosen=actual, rejected=actual, empty={})
        if random_failure is not None:
            context["random"] = memory(random_failure)

        def run(branch, *, initial_only=False, **kw):
            turns = rejected if branch == "rejected" else chosen
            if initial_only:
                turns = [pt for pt in turns if pt["chunk_idx"] == 1]
            return replay_episode(self.model, self.policy, self.session, turns,
                                  window_turns=self.cfg["window_turns"],
                                  eligible_init=init["eligible_init"], **context[branch], **kw)
        return run

    def reference(self, pair, obj):
        run = self.prepare(pair)
        stats = {k: run(k, backward=False) for k in ("chosen", "rejected")}
        return reference_record(stats, obj)

    def save(self, path):
        import torch

        self.model.save_pretrained(str(path), save_embedding_layers=False)
        if self.encoder is not None:
            torch.save(self.encoder.state_dict(), path / "rich_encoder.pt")


def verify(engine, pairs, obj):
    """Real model gate. No optimizer step, no reference drift, no new episodes."""
    import torch

    pair = pairs[0]
    if obj.lambda_dpo_init:
        # Exercise the initial gradient in the real gate even if pair order changes.
        pair = next((p for p in pairs if initial_pair(*checked_pair(p))["eligible_init"]), pair)
    negative = next(p for p in pairs if p.seed != pair.seed)
    groups = list(engine.groups())
    try:
        run = engine.prepare(pair, negative.fail)
        metrics = backward_pair(run, None, obj)
        if getattr(engine, "clean", False):
            # Same Train observation and teacher-forced history. A small latent
            # norm does not remove the wrapper or guarantee closed-loop parity.
            empty = run("empty", initial_only=True, backward=False)
            first = metrics["branches"]["chosen"]["fsq_init_nll"]
            metrics["train_init_check"] = dict(empty_fsq=empty["fsq_init_nll"], memory_fsq=first,
                                               delta_fsq=first - empty["fsq_init_nll"])
        norms = {}
        for key, group in zip(("lora", "encoder"), groups):
            norms[key] = float(torch.nn.utils.clip_grad_norm_(group["params"], math.inf, error_if_nonfinite=True))
            if norms[key] <= 0:
                raise RuntimeError(f"No gradient in {key}")
        return dict(seed=pair.seed, random_seed=negative.seed, norms=norms, **metrics)
    finally:
        for group in groups:
            for p in group["params"]:
                p.grad = None


def optimizer_schedule(groups, steps):
    """Shared policy optimizer and step indexing for the A0 control."""
    import torch

    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    warmup = max(2, int(steps * 0.1))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.55 + 0.45 * math.cos(math.pi * (step - warmup) / max(1, steps - warmup))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)


def train(engine, pairs, obj, args, gate):
    import subprocess
    import torch
    from . import wave4_1_1 as w

    out = w.ROOT / "checkpoints" / f"cf_dpo_{args.model}_{args.run_id}"
    out.mkdir(parents=True, exist_ok=False)
    cfg = engine.cfg
    pair_audit = audit_pairs(pairs)
    rng_seeds = dict(order=args.seed, mismatches=args.seed + 1, bc_dropout=args.seed + 2)
    manifest = dict(source=args.model, args=vars(args), objective=asdict(obj), gate=gate,
                    sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=w.native.REPO, text=True).strip(),
                    train_config=cfg, train_seeds=[p.seed for p in pairs], rng_seeds=rng_seeds,
                    pair_audit=pair_audit, n_distinct_init=pair_audit["n_distinct_init"],
                    n_eligible_init=pair_audit["n_eligible_init"], initial_geometry=engine.initial_geometry,
                    spans="Conditional FSQ (5 slots), unforced route (Act/Think/Done), sampled text",
                    dropout_target="MC-FBC only", regularizers=[],
                    dpo_traj="Exploratory legal-support teacher-forced trajectory proxy. "
                             "Later observations differ. No sampling temperature, top-k or repeat-guard correction.",
                    dpo_init="Conditional mean over five chunk-1 FSQ slots given identical memory, o0, "
                             "prompt and pre-action turns. Zero for equal actions or unequal contexts. "
                             "Terminal labels do not establish a causal effect of the first action.",
                    eval=dict(rep=cfg["rep"], k_lat=cfg.get("k_lat"), video_budget=cfg.get("video_budget")))
    w.native.write(out / "manifest.json", manifest)
    order = random.Random(rng_seeds["order"])
    negatives = random.Random(rng_seeds["mismatches"])
    masks = random.Random(rng_seeds["bc_dropout"])
    refs = {p.seed: engine.reference(p, obj) for p in pairs}
    w.native.write(out / "reference.json", refs)
    groups = list(engine.groups())
    parameters = [p for g in groups for p in g["params"]]
    size = cfg["grad_accum"]
    steps = args.epochs * math.ceil(len(pairs) / size)
    opt, sched = optimizer_schedule(groups, steps)
    step = 0
    with (out / "updates.jsonl").open("w") as log:
        for epoch in range(1, args.epochs + 1):
            plan = epoch_plan(pairs, order, args.dropout, negative_rng=negatives, dropout_rng=masks)
            for start in range(0, len(plan), size):
                batch = plan[start:start + size]
                opt.zero_grad(set_to_none=True)
                detail = []
                for pair, other, drop in batch:
                    report = backward_pair(engine.prepare(pair, other), refs[pair.seed], obj,
                                           drop=drop, scale=1 / len(batch))
                    detail.append(dict(win=pair.win["traj_dir"], fail=pair.fail["traj_dir"],
                                       random=other["traj_dir"], empty_bc=drop, **report))
                norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
                lr = sched.get_last_lr()
                opt.step()
                sched.step()
                step += 1
                row = dict(epoch=epoch, step=step, grad_norm=norm, lr=lr, pairs=detail)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                w.native.log(f"[{out.name}] epoch={epoch} step={step}/{steps} gnorm={norm:.4f}")
            engine.save(out / f"epoch_{epoch}")
            if engine.encoder is not None:
                from .cf_encoder_audit import append_epoch
                geometry = append_epoch(out, epoch)
                w.native.log("Train encoder", json.dumps(geometry, allow_nan=False))
    engine.save(out / "final")
    w.native.write(out / "train_summary.json", dict(**manifest, opt_steps=step, n_train=len(pairs)))


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["check-data", "verify", "train"])
    p.add_argument("--model", choices=["w411_latent_fail", "w411_raw_fail", "w411_memless_fail"])
    p.add_argument("--init-mode", choices=["checkpoint", "clean_memless"])
    p.add_argument("--init-out-scale", type=float, default=0.02, help="Fresh encoder pre-tanh scale")
    p.add_argument("--run-id", default="v1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.2)
    for k, default in asdict(Objective()).items():
        if k == "score_mode":
            p.add_argument("--score-mode", choices=["fsq_mean", "motor_mean", "weighted_mean"],
                           help="A0 defaults to conditional FSQ. Older checkpoints default to motor_mean.")
        elif k == "bc_mode":
            p.add_argument("--bc-mode", choices=["split", "motor"],
                           help="Separate FSQ/Route/Think for A0, legacy joint motor BC for old recipes.")
        else:
            p.add_argument("--" + k.replace("_", "-"), type=float,
                           default=None if k == "lambda_dpo_init" else default)
    args = p.parse_args(argv)
    clean = args.init_mode == "clean_memless" or args.model == "w411_memless_fail"
    if clean and (args.init_mode == "checkpoint" or args.model == "w411_raw_fail"):
        p.error("clean_memless requires the Memless adapter and a fresh latent encoder")
    args.model = "w411_memless_fail" if clean else args.model or "w411_latent_fail"
    args.init_mode = "clean_memless" if clean else "checkpoint"
    args.score_mode = args.score_mode or ("fsq_mean" if clean else "motor_mean")
    args.bc_mode = args.bc_mode or ("split" if clean or args.score_mode == "fsq_mean" else "motor")
    if args.lambda_dpo_init is None:
        args.lambda_dpo_init = .02 if clean else 0.
    if (any(not math.isfinite(x) or x < 0 for x in vars(args).values() if isinstance(x, float))
            or args.dropout > 1 or args.epochs <= 0 or not args.init_out_scale
            or not args.beta_init or not args.beta or not args.run_id or "/" in args.run_id):
        p.error("Invalid run ID or objective, initialization or training parameters")
    return args, Objective(**{k: getattr(args, k) for k in asdict(Objective())})


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["cfg"]:
        from . import cfg_probe
        return cfg_probe.main(argv[1:])
    args, obj = parse_args(argv)
    from . import wave4_1_1 as w

    pairs = training_pairs(w.native.read(w.ROOT / "bank_index.json"))
    if args.mode == "check-data":
        report = audit_pairs(pairs)
        report.update(model=args.model, init_mode=args.init_mode, objective=asdict(obj))
        if args.init_mode == "clean_memless":
            from .cf_encoder_audit import audit_encoder
            folder = w.ROOT / "checkpoints" / args.model / "final"
            report["adapter_tensors"] = len(adapter_state(folder))
            report["initial_geometry"] = audit_encoder(fresh_encoder(args.seed, args.init_out_scale))
        print(json.dumps(report, allow_nan=False))
        return
    w.torch.manual_seed(args.seed)
    engine = W411Replay(args)
    gate = verify(engine, pairs, obj)
    print(json.dumps(gate, allow_nan=False), flush=True)
    if args.mode == "train":
        train(engine, pairs, obj, args, gate)


if __name__ == "__main__":
    main()
