"""Rerank complete FSQ blocks at a native HFSession action route.

The observation has already been consumed. Only the selected IDs subsequently
run through HFSession's real cache, suffix, repeat guard and eviction path.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import numpy as np
import torch


@dataclass
class Candidates:
    reranker: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, dict]] | None = None
    last: dict | None = None


def _fork(cache, rows, device):
    # Transformers 5.19 reorder_cache handles both layer types. Its linear
    # layers replace entries in per-state dicts, then update tensors in place.
    branch = copy(cache)
    branch.layers = [copy(layer) for layer in cache.layers]
    for layer in branch.layers:
        for key, value in vars(layer).items():
            if isinstance(value, dict):
                setattr(layer, key, value.copy())
    branch.reorder_cache(torch.zeros(rows, dtype=torch.long, device=device))
    return branch


def _distribution(scores, temperature, top_k):
    if temperature == 0 or top_k == 1:
        return torch.zeros_like(scores).scatter_(1, scores.argmax(1, keepdim=True), 1)
    scores = scores / temperature
    if 0 < top_k < scores.shape[1]:
        cutoff = scores.topk(top_k).values[:, -1:]
        scores.masked_fill_(scores < cutoff, -torch.inf)
    return scores.softmax(-1)


def _batch(hf, logits, pos, rows, rule, guard, native=None):
    """Roll out a batch of independent prefixes on one temporary hybrid cache."""
    cache = _fork(hf.cache, rows, hf.device)
    ids = torch.empty((rows, hf.n_slots), device=hf.device, dtype=torch.long)
    logp = torch.empty_like(ids, dtype=torch.float32)
    logq = torch.empty_like(logp)
    fired = torch.zeros(rows, dtype=torch.bool, device=hf.device)
    logits = logits.expand(rows, -1)
    for slot, support in enumerate(hf._slots):
        if slot:
            logits = hf.engine(
                input_ids=ids[:, slot-1:slot].contiguous(),
                position_ids=torch.full((3, rows, 1), pos + slot - 1, device=hf.device),
                past_key_values=cache, use_cache=True, return_dict=True, logits_to_keep=1,
            ).logits[:, -1]
        scores = logits.index_select(1, support).float()
        # p is the untempered model conditional on the legal FSQ vocabulary.
        # q includes sampling temperature, top-k and the native guard redraw.
        if native is not None:
            first, sample = native
            token, hit = first if not slot else sample(
                logits[0], ids[0, :slot].tolist(), rule, chat=False, guard=guard
            )
            index = torch.searchsorted(support, token).reshape(1, 1)
            fired |= hit
        if native is not None and not slot:
            logq[:, slot] = 0.0  # the native route token is greedy
        else:
            q = _distribution(scores, *rule[2:])
            if native is None:
                index = torch.multinomial(q, 1, generator=hf._rng)
            if guard is not None and slot == guard[0]:
                previous = torch.tensor(guard[1:], device=hf.device)
                same = (ids[:, :slot] == previous[:slot]).all(1, keepdim=True)
                banned = support == previous[slot]
                redraw = _distribution(scores.masked_fill(banned, -torch.inf), *rule[2:])
                if native is None:
                    hits = same & banned[index]
                    replacement = torch.multinomial(redraw, 1, generator=hf._rng)
                    index = torch.where(hits, replacement, index)
                    fired |= hits[:, 0]
                mass = (q * banned).sum(1, keepdim=True)
                q = torch.where(same, q.masked_fill(banned, 0) + mass * redraw, q)
            logq[:, slot] = q.gather(1, index).squeeze(1).log()
        ids[:, slot] = support[index[:, 0]]
        logp[:, slot] = scores.log_softmax(-1).gather(1, index).squeeze(1)
    return ids, logp, logq, fired


def _rank(hf, decoder, reranker, logits, pos, rule, guard, native, k, batch_size, temperature, top_k):
    start = perf_counter()
    # Full attention holds 32 KiB/token per row for Ora-BF16. Keep at most
    # ~2 GiB of temporary replicated KV per worker, even after long reasoning.
    batch_size = min(batch_size, max(1, 65536 // max(1, hf.resident_tokens)))
    # Preserve the single-row kernels and RNG order of B0 for candidate zero.
    batches = [_batch(hf, logits, pos, 1, rule, guard, native)]
    proposal = [*rule[:2], temperature, top_k]
    for i in range(1, k, batch_size):
        batches.append(_batch(hf, logits, pos, min(batch_size, k-i), proposal, guard))
    ids, lp, lq, fired = [torch.cat(parts).cpu().numpy() for parts in zip(*batches)]
    sampled = perf_counter()
    token_ids = ids.tolist()
    actions = np.stack([decoder.decode(row) for row in token_ids])
    decoded = perf_counter()
    logp = lp.sum(1)
    scores, metadata = reranker(actions, logp.copy())
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (k,) or not np.isfinite(scores).all():
        raise ValueError(f"Expected {k} finite FSQ ranking scores")
    choice = int(scores.argmax())
    result = dict(
        token_ids=token_ids, logp=logp.tolist(), slot_logp=lp.tolist(), slot_logq=lq.tolist(),
        scores=scores.tolist(), selected=choice, metadata=metadata, guard_fired=fired.tolist(),
        temperature=temperature, top_k=top_k, native_temperature=rule[2], native_top_k=rule[3],
        batch_size=batch_size, distinct=len(set(map(tuple, token_ids))),
        changed_slots=(ids[choice] != ids[0]).tolist(),
        sample_ms=1000 * (sampled - start), decode_ms=1000 * (decoded - sampled),
        rank_ms=1000 * (perf_counter() - decoded),
    )
    result["extra_ms"] = 1000 * (perf_counter() - start)
    return result


def install(stream, *, k=8, batch_size=2, temperature=0.30, top_k=50) -> Candidates:
    """Install once after FreshOra.start. Set reranker=None to bypass branching.

    reranker(actions[K,5,20], logp[K]) returns final scores[K] and JSON metadata.
    last is the current turn's record or None for a bypass, text or done turn.
    """
    control = Candidates()
    hf, decoder = stream.session, stream.backend.policy.decoder
    generate, sample = hf._generate, hf._sample

    def turn(prepared, rule, force, chat, guard, prefill, base, evict):
        control.last = None
        args = (prepared, rule, force, chat, guard, prefill, base, evict)
        if control.reranker is None or force is not None:
            return generate(*args)

        def choose(logits, ids, rule, *, chat, guard):
            if not ids:
                first = sample(logits, ids, rule, chat=chat, guard=guard)
                if first[0] not in hf.protocol.action_schedule[0]:
                    return first
                offset = hf.next_position if base is None else base
                pos = int(prepared.position_ids.max()) + offset + 1
                control.last = _rank(hf, decoder, control.reranker, logits, pos, rule, guard,
                                     (first, sample), k, batch_size, temperature, top_k)
            record = control.last
            if record is None or len(ids) == hf.n_slots:
                return sample(logits, ids, rule, chat=chat, guard=guard)
            row = record["selected"]
            return record["token_ids"][row][len(ids)], record["guard_fired"][row] and guard[0] == len(ids)

        hf._sample = choose
        try:
            return generate(*args)
        finally:
            del hf._sample

    hf._generate = turn
    return control
