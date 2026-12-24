"""Observable episode summaries and a causal, two-polarity prototype bank."""
from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import dataclass, field
import json
from pathlib import Path
import re

import numpy as np


PREFIX_TOKENS = 220
MATCH = 0.45
MERGE = 0.90


def _pack(x):
    x = np.asarray(x, np.float32)
    return b64encode((x / np.linalg.norm(x)).astype("<f2").tobytes()).decode("ascii")


def _unpack(key):
    vectors = []
    for name in ("k_task", "k_vis"):
        x = np.frombuffer(b64decode(key[name]), "<f2").astype(np.float32)
        vectors.append(x / np.linalg.norm(x))
    return vectors


def make_key(ora, instruction, images):
    """Only the instruction and three initial RGB views enter either frozen encoder."""
    import torch
    from ora.inference.streaming.backend import StreamingObservation
    from ora.robot.protocol import decode_jpeg_rgb

    model, policy = ora.backend.engine, ora.backend.policy
    if hasattr(model, "get_base_model"):
        model = model.get_base_model()
    rgb = tuple(decode_jpeg_rgb(j, shape) for j, shape in zip(images, ora.native.SHAPES, strict=True))
    obs = StreamingObservation(0, 0, 2000., rgb, np.empty(0, np.float32), proprioception_enabled=False)
    with torch.inference_mode():
        emb = model.get_input_embeddings()
        ids = policy.tokenizer.encode(instruction, add_special_tokens=False)
        task = emb(torch.tensor(ids, device=emb.weight.device)).float().mean(0)
        turn = policy.prepare_gpu(obs, instruction)
        features = model.model.get_image_features(
            pixel_values=turn.pixel_values, image_grid_thw=turn.image_grid_thw.to(emb.weight.device),
            return_dict=True,
        ).pooler_output
        if not torch.is_tensor(features):
            features = torch.cat(tuple(features), dim=0)
        vis = features.reshape(-1, features.shape[-1]).float().mean(0)
        return dict(k_task=_pack(task.cpu().numpy()), k_vis=_pack(vis.cpu().numpy()))


def _tokens(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _clip(tokenizer, text, length):
    # Keep recalled reasoning as plain text, outside the robot control vocabulary.
    plain = re.sub(r"<[^>]*>", " ", text)
    ids = _tokens(tokenizer, " ".join(plain.split()))
    return tokenizer.decode(ids[:length]).strip()


def make_entry(key, tokenizer, thoughts, states, success, done, chunks):
    """Summarize measured 20-D poses at decision times (ora/data/robots.py)."""
    arms = np.asarray(states, dtype=float).reshape(-1, 2, 10)
    path = np.linalg.norm(np.diff(arms[:, :, :3], axis=0), axis=-1).sum(0)
    closed = (arms[:, :, 9] >= .5).astype(int)
    closes = (np.diff(closed, axis=0, prepend=0) == 1).sum(0)
    dominant = "both" if path.max() <= 1.5 * path.min() else ("left", "right")[path.argmax()]
    motor = dict(chunks=int(chunks), path_m=path.round(4).tolist(), dominant=dominant,
                 closes=closes.tolist(), self_assessment="declared_done" if done else "unfinished")
    plan = dict(opening=_clip(tokenizer, thoughts[0], 60) if thoughts else "",
                final=_clip(tokenizer, thoughts[-1], 40) if thoughts else "")
    return dict(key=key, outcome="success" if success else "failure",
                failure_mode=None if success else ("premature_done" if done else "budget_exhausted"),
                plan_summary=plan, motor_summary=motor)


@dataclass
class Hit:
    prefix: str = ""
    ids: list[int] = field(default_factory=list)
    tokens: int = 0
    scores: list[float] = field(default_factory=list)
    polarities: list[str] = field(default_factory=list)


def _line(proto, sim, tokenizer, limit):
    plan, motor = proto["plan_summary"], proto["motor_summary"]
    label = "[high]" if sim > MERGE else "[medium]"
    if proto["outcome"] == "success":
        label += f" Success, {motor['dominant']} arm(s), {sum(motor['closes'])} closes."
        if proto["counterexample"]:
            label += " Avoid " + proto["counterexample"].replace("_", " ") + "."
    else:
        label += " AVOID " + proto["failure_mode"].replace("_", " ") + ". Failed plan."
    final = plan["final"] if not plan["opening"].startswith(plan["final"]) else ""
    tail = min(limit // 3, len(_tokens(tokenizer, final)))
    opening = _clip(tokenizer, plan["opening"], limit - tail)
    end = " / " + _clip(tokenizer, final, tail) if tail else ""
    return (label + " " + opening + end).strip()


def _render(hits, tokenizer):
    # Fit the summaries jointly so all retrieved warnings survive the token budget.
    while hits:
        limit = 100
        while limit >= 0:
            lines = [_line(p, s, tokenizer, limit) for p, s in hits]
            prefix = ("[Cross-Episode Experience]\n" + "\n".join(lines)
                      + "\nAdapt to the current scene. Verify completion.\nCurrent task\n")
            size = len(_tokens(tokenizer, prefix))
            if size <= PREFIX_TOKENS:
                return Hit(prefix, [p["id"] for p, _ in hits], size, [s for _, s in hits],
                           [p["outcome"] for p, _ in hits])
            limit -= max(1, (size - PREFIX_TOKENS) // len(hits))
        hits.pop()
    return Hit()


class Bank:
    """Single-writer snapshots. Prototype IDs remain stable across asynchronous completions."""

    def __init__(self, positive_only=False):
        self.positive_only = positive_only
        self.episodes = 0
        self.revisions = 0
        self.prototypes = []
        self.entries = []

    @property
    def positive(self):
        return sum(p["outcome"] == "success" for p in self.prototypes)

    @property
    def negative(self):
        return len(self.prototypes) - self.positive

    def _matches(self, key):
        t, v = _unpack(key)
        for p in self.prototypes:
            a, b = _unpack(p["key"])
            score = .6 * float(t @ a) + .4 * float(v @ b)
            if score >= MATCH:
                yield p, min(score, 1.)

    def retrieve(self, key, tokenizer, dropout=False):
        if dropout:
            return Hit()
        pos, neg = [], []
        for p, s in self._matches(key):
            (pos if p["outcome"] == "success" else neg).append((p, s))
        pos.sort(key=lambda h: (h[1] * h[0]["reliability"], bool(h[0]["counterexample"]),
                                h[0]["last_ep"]), reverse=True)
        neg.sort(key=lambda h: (h[1], h[0]["last_ep"]), reverse=True)
        return _render(pos[:2] + neg[:2], tokenizer)

    def _count(self, proto, outcome):
        proto["n_succ" if outcome == "success" else "n_fail"] += 1
        proto["reliability"] = (proto["n_succ"] + 1) / (proto["n_succ"] + proto["n_fail"] + 2)
        proto["last_ep"] = self.episodes

    def update(self, entry, ids=()):
        """Commit one outcome and revise only positive prototypes actually injected."""
        self.episodes += 1
        outcome = entry["outcome"]
        if outcome == "failure":
            if self.positive_only:
                return None
            for i in ids:
                p = self.prototypes[i]
                if p["outcome"] == "success":
                    self._count(p, outcome)
                    self.revisions += 1

        key = entry["key"]
        neighbors = sorted(self._matches(key), key=lambda h: h[1], reverse=True)
        close = [p for p, s in neighbors if s > MERGE]
        proto = next((p for p in close if p["outcome"] == outcome), None)
        if proto is None:
            proto = dict(id=len(self.prototypes), key=key, outcome=outcome,
                         n_succ=0, n_fail=0, counterexample=None)
            self.prototypes.append(proto)
        else:
            # A failed retrieval changes reliability, never the positive centroid.
            n = proto["n_succ" if outcome == "success" else "n_fail"]
            x, y = _unpack(proto["key"])
            u, v = _unpack(key)
            proto["key"] = dict(k_task=_pack(n*x + u), k_vis=_pack(n*y + v))
        if outcome == "success":
            warning = next((p for p in close if p["outcome"] == "failure"), None)
            if warning:
                proto["counterexample"] = warning["failure_mode"]
        summary = {k: entry[k] for k in ("outcome", "plan_summary", "motor_summary", "failure_mode")}
        proto.update(summary)
        self._count(proto, outcome)
        self.entries.append(dict(ep=self.episodes, prototype=proto["id"], used=list(ids), **summary))
        return proto["id"]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(vars(self), separators=(",", ":"), ensure_ascii=False, allow_nan=False))
        tmp.replace(path)

    @classmethod
    def load(cls, path, positive_only=None):
        path = Path(path)
        if not path.exists():
            return cls(bool(positive_only))
        state = json.loads(path.read_text())
        if positive_only is not None and state["positive_only"] != positive_only:
            raise ValueError(f"Wrong experience arm for {path}")
        bank = cls()
        vars(bank).update(state)
        return bank
