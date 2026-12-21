"""Native RL categorical distributions. No evaluation heuristics or chat.

The route chooses among think, done and the first FSQ slot jointly. Every
sampled route belongs to the decision ('done') channel, never two channels.
Count actual task completions separately using token == protocol.done_token_id.
Log probabilities and entropy are in nats. Replay recomputes its own support.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import torch


CHANNELS = ("think", "action", "done")
RULE = (0.6, 20, 0.5, 25)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Dist:
    lp: torch.Tensor
    entropy: torch.Tensor
    support: torch.Tensor
    logps: torch.Tensor


class Kernel:
    """Use on raw, untempered LM logits, including the task-done row."""

    def __init__(self, protocol, terminal_b_id, newline_token_id=None, terminal_id=None):
        self.p = self.protocol = p = protocol
        self.terminal_b_id = int(terminal_b_id)
        self.newline_token_id = newline_token_id
        self.terminal_id = terminal_id
        _require(p.done_token_id == 252173 and len(p.action_schedule) == 5, "Unexpected Ora protocol")
        self.slots = tuple(frozenset(slot) for slot in p.action_schedule)
        self.route = self.slots[0] | {p.think_token_id, p.done_token_id}
        _require(self.route == set(p.route.allowed_token_ids), "Wrong route support")
        self._cache = {}

    def _legal(self, kind, slot, token):
        if kind == "text":
            return (0 <= token < self.p.text_vocabulary_size or token == self.p.done_token_id
                    ) and token != self.terminal_b_id
        return token in (self.route if kind == "route" else self.slots[slot])

    def _channel(self, kind, token):
        if kind == "route" or token == self.p.done_token_id:
            return "done"
        return "think" if kind == "text" else "action"

    def _decision(self, ids):
        if not ids:
            return "route", 0
        if ids[0] == self.p.think_token_id:
            _require(ids[-1] not in (self.p.done_token_id, self.p.stop_token_id), "Text after stop")
            return "text", None
        _require(ids[0] in self.slots[0] and len(ids) <= len(self.slots), "Invalid action route")
        if len(ids) == len(self.slots):
            return "forced", None
        return "action", len(ids)

    @staticmethod
    def _rule(kind):
        return RULE[:2] if kind == "text" else RULE[2:]

    @staticmethod
    def forced(token, reason):
        _require(reason in ("opening", "stop", "newline", "terminal"), "Unknown forced token")
        return dict(token=int(token), kind="forced", channel=None, mask=0, reason=reason,
                    slot=None, lp=None, entropy=None, support=[], logps=[], temperature=None, top_k=None)

    def _indices(self, kind, slot, device):
        key = kind, slot, device
        if key not in self._cache:
            # Replay gradients may index_select using these indices later.
            with torch.inference_mode(False):
                if kind == "text":
                    ids = torch.arange(self.p.text_vocabulary_size, device=device)
                    if self.p.done_token_id >= self.p.text_vocabulary_size:
                        ids = torch.cat([ids, ids.new_tensor([self.p.done_token_id])])
                    ids = ids[ids != self.terminal_b_id]
                else:
                    ids = torch.tensor(sorted(self.route if kind == "route" else self.slots[slot]),
                                       device=device, dtype=torch.long)
                self._cache[key] = ids
        return self._cache[key]

    def _supports(self, logits, rows, kind, slot):
        """Yield row indices and sorted token ids, including all ties at k.

        Determine discrete membership outside autograd. Re-gather retained
        logits for the differentiable normalization. Never use rollout indices
        to decide which logits survive the replay truncation.
        """
        temp, k = self._rule(kind)
        legal = self._indices(kind, slot, logits.device)
        row = torch.as_tensor(rows, device=logits.device)
        scores = logits.detach()[row[:, None], legal[None, :]].float() / temp
        vals, ix = scores.topk(min(k + 1, scores.shape[-1]), dim=-1)
        invalid = ~torch.isfinite(scores).all(dim=1)
        tied = vals[:, k] == vals[:, k - 1] if vals.shape[1] > k else torch.zeros_like(invalid)
        bad, ties = torch.stack((invalid.any(), tied.any())).tolist()
        if bad:
            raise FloatingPointError("Non-finite legal logits before top-k")
        if not ties:
            yield rows, legal[ix[:, :k].sort(dim=1).values]
            return
        # BF16 threshold ties are common. Group unequal widths; do not pad
        # with -inf and then multiply 0 by -inf during entropy reduction.
        keep = scores >= vals[:, k - 1:k]
        lengths = keep.sum(dim=1).tolist()
        groups = defaultdict(list)
        for i, n in enumerate(lengths):
            groups[n].append(i)
        for n, group in groups.items():
            pick = torch.tensor(group, device=logits.device)
            selected = keep.index_select(0, pick).nonzero(as_tuple=True)[1]
            yield [rows[i] for i in group], legal[selected].reshape(len(group), n)

    @torch.no_grad()
    def sample(self, logits, ids, rng):
        """One HFSession._sample decision. The caller appends forced suffixes."""
        kind, slot = self._decision(ids)
        if kind == "forced":
            token = self.p.stop_token_id
            return token, self.forced(token, "stop")
        _require(logits.ndim == 1 and logits.numel() >= self.p.vocabulary_size, "Wrong LM logits")
        temp, k = self._rule(kind)
        _, support = next(self._supports(logits[None], [0], kind, slot))
        support = support[0]
        scores = logits.index_select(0, support).float() / temp
        logps = scores.log_softmax(dim=-1)
        probs = scores.softmax(dim=-1)
        # Ascending token ids determine the enumeration of the retained set.
        # This samples the same law as a dense masked categorical, though the
        # generator does not consume the same number of random draws.
        choice = int(torch.multinomial(probs, 1, generator=rng).item())
        support, logps = support.tolist(), logps.tolist()
        token = support[choice]
        entropy = -math.fsum(math.exp(x) * x for x in logps)
        return token, dict(token=token, kind=kind, slot=slot, channel=self._channel(kind, token),
                           mask=1, reason=None, temperature=temp, top_k=k, support=support,
                           logps=logps, lp=logps[choice], entropy=entropy)

    def replay_many(self, logits, records):
        """[N,V] decision-aligned logits, with N sampled records only."""
        _require(logits.ndim == 2 and logits.shape[0] == len(records)
                 and logits.shape[1] >= self.p.vocabulary_size, "Wrong replay shape")
        groups = defaultdict(list)
        for i, rec in enumerate(records):
            kind, slot = rec["kind"], rec["slot"]
            _require(rec["mask"] == 1 and kind in ("route", "text", "action")
                     and (rec["temperature"], rec["top_k"]) == self._rule(kind)
                     and self._legal(kind, slot, rec["token"]), "Invalid replay decision")
            groups[kind, slot].append(i)
        output = [None] * len(records)
        for (kind, slot), indices in groups.items():
            temp, _ = self._rule(kind)
            for rows, support in self._supports(logits, indices, kind, slot):
                row = torch.tensor(rows, device=logits.device)
                logps = (logits[row[:, None], support].float() / temp).log_softmax(dim=-1)
                target = torch.tensor([records[i]["token"] for i in rows], device=logits.device)
                match = support == target[:, None]
                lp = logps.masked_fill(~match, -torch.inf).amax(dim=1)
                ent = -(logps.exp() * logps).sum(dim=1)
                for i, val, h, ids, lps in zip(rows, lp.unbind(), ent.unbind(), support.unbind(),
                                               logps.unbind(), strict=True):
                    output[i] = Dist(val, h, ids, lps)
        return output

    def replay(self, logits, rec):
        return self.replay_many(logits.reshape(1, -1), [rec])[0]


def _audit_sample(k, rec, kind, slot):
    p, token = k.p, rec["token"]
    temp, top_k = k._rule(kind)
    _require((rec["kind"], rec["slot"], rec["temperature"], rec["top_k"]) ==
             (kind, slot, temp, top_k), "Wrong decision, FSQ slot or sampling rule")
    _require(rec["mask"] == 1 and rec["reason"] is None and
             rec["channel"] == k._channel(kind, token), "Wrong decision channel or mask")
    ids, lps = rec["support"], rec["logps"]
    if kind == "text":
        size = p.text_vocabulary_size + int(p.done_token_id >= p.text_vocabulary_size)
        size -= int(0 <= k.terminal_b_id < p.text_vocabulary_size)
    else:
        size = len(k.route if kind == "route" else k.slots[slot])
    _require(len(ids) == len(lps) and min(top_k, size) <= len(ids) <= size and
             ids == sorted(set(ids)) and token in ids and
             all(k._legal(kind, slot, t) for t in ids), "Invalid policy support")
    _require(all(math.isfinite(lp) and lp <= 0 for lp in lps) and
             rec["lp"] == lps[ids.index(token)], "Invalid selected log probability")
    if len(ids) > top_k:
        _require(sum(lp > min(lps) for lp in lps) < top_k, "Invalid top-k tie")
    _require(abs(math.fsum(math.exp(lp) for lp in lps) - 1.) < 5e-6 and
             abs(rec["entropy"] + math.fsum(math.exp(lp) * lp for lp in lps)) < 5e-6,
             "Invalid distribution normalization or entropy")


def audit_turn(k, records, n_input, force, kind):
    """Rebuild the mask from the causal protocol, including the unconsumed output.

    Align decision i with the logit at n_input - 1 + i. Never use the mask
    stored by the sampler itself to decide which positions are trainable.
    """
    p = k.p
    _require(n_input > 0 and records and force in (None, p.think_token_id), "Invalid turn")
    ids, mask = [], [0] * n_input
    for i, rec in enumerate(records):
        token = rec["token"]
        forced = None
        if not ids and force is not None:
            forced = k.forced(force, "opening")
        elif ids and ids[-1] == p.stop_token_id:
            forced = k.forced(token if k.newline_token_id is None else k.newline_token_id, "newline")
        elif len(ids) >= 2 and ids[-2] == p.stop_token_id:
            forced = k.forced(token if k.terminal_id is None else k.terminal_id, "terminal")
            _require(i + 1 == len(records) and token not in (p.done_token_id, k.terminal_b_id),
                     "Unexpected terminal")
        else:
            decision, slot = k._decision(ids)
            if decision == "forced":
                forced = k.forced(p.stop_token_id, "stop")
            else:
                _audit_sample(k, rec, decision, slot)
        if forced is not None:
            _require(all(rec[key] == value for key, value in forced.items()), "Forced token mismatch")
        _require(token != p.done_token_id or i + 1 == len(records), "Tokens after task completion")
        mask.append(int(forced is None))
        ids.append(token)
    closed = records[-1]["reason"] == "terminal"
    if ids[0] in k.slots[0]:
        _require(kind == "action" and len(ids) == len(k.slots) + 3 and closed, "Action suffix")
    elif ids[-1] == p.done_token_id:
        _require(kind == "done", "Unrecognized sampled done")
    else:
        _require(ids[0] == p.think_token_id and kind == ("text" if closed else "truncated"),
                 "Text suffix")
    return mask


def _compare(lp, entropy, support, logps, rec):
    """KL(rollout || replay) and the separate one-sample Schulman k3.

    Hard top-k means the measures may lack common support. A dropped old
    token makes the exact forward KL infinite even if the sampled token
    survives. k3 is not an unbiased KL estimate under support mismatch.
    """
    old = dict(zip(rec["support"], rec["logps"], strict=True))
    new = dict(zip(support, logps, strict=True))
    dropped, added = len(old.keys() - new.keys()), len(new.keys() - old.keys())
    missing = rec["token"] not in new
    _require(math.isfinite(entropy) and all(math.isfinite(x) for x in new.values()) and
             lp == new.get(rec["token"], -math.inf), "Non-finite or inconsistent replay")
    kl = k3 = diff = None
    if dropped == 0:
        # Re-normalize fp32 log-softmax values in double precision. Use the
        # sum of p_i * (q_i/p_i - 1 - log(q_i/p_i)) plus unmatched q mass
        # in its equivalent linear form to avoid overflow at large ratios.
        z_old = math.log(math.fsum(math.exp(x) for x in old.values()))
        z_new = math.log(math.fsum(math.exp(x) for x in new.values()))
        kl = math.fsum(math.exp(x - z_old) * ((x - z_old) - (new[t] - z_new))
                       for t, x in old.items())
        _require(math.isfinite(kl) and kl >= -1e-12, "Invalid forward KL")
        kl = max(0., kl)
    if not missing:
        delta = lp - rec["lp"]
        diff = abs(delta)
        try:
            k3 = math.expm1(delta) - delta
        except OverflowError:
            k3 = None
    return dict(lp=None if missing else lp, entropy=entropy, abs_diff=diff, kl_to_ref=kl,
                kl_infinite=bool(dropped), k3=k3, k3_undefined=k3 is None,
                support_equal=not (dropped or added), dropped=dropped, added=added, missing=missing)


def compare_many(ds, records):
    """Batched CPU transfer for detached diagnostics. Infinite values map to null + flag."""
    _require(len(ds) == len(records), "Missing replay distributions")
    if not ds:
        return []
    lengths = [d.support.numel() for d in ds]
    ids = torch.cat([d.support.detach() for d in ds]).tolist()
    lps = torch.cat([d.logps.detach() for d in ds]).tolist()
    stats = torch.stack([torch.stack([d.lp.detach(), d.entropy.detach()]) for d in ds]).tolist()
    out, pos = [], 0
    for n, (lp, entropy), rec in zip(lengths, stats, records, strict=True):
        out.append(_compare(lp, entropy, ids[pos:pos+n], lps[pos:pos+n], rec))
        pos += n
    return out


def compare(dist, rec):
    return compare_many([dist], [rec])[0]
