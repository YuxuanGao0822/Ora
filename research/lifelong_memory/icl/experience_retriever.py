"""Once-per-episode frozen retrieval and the two length-matched controls."""
from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import dataclass, field
import random
import re

import numpy as np


PREFIX_TOKENS = 260
HEADER = "Notes for this task.\n"
CUE = "I will check the current scene and reason from what I see.\n"

# Select whole sentences in this fixed order using only the target token count.
GENERIC = (
    "Read the instruction carefully and identify the desired final arrangement.",
    "Look across the available views to locate the relevant objects and the robot's hands.",
    "Use the current scene to decide which movements are needed.",
    "Check that the chosen hand has a clear path before approaching an object.",
    "Choose a stable approach direction and allow enough clearance around nearby surfaces.",
    "Compare the wrist views with the wide view to refine alignment.",
    "When grasping, check the position of the fingers relative to the intended contact area.",
    "Make a controlled movement and inspect its effect before continuing.",
    "If the object moves unexpectedly, locate it again and adjust the next movement.",
    "Keep the other hand clear unless assistance is needed.",
    "For a transfer, verify that the object moves with the gripper after contact.",
    "Approach the destination with care and monitor the surrounding space.",
    "Release only after checking alignment and support.",
    "Preserve parts of the scene that already meet the goal.",
    "Track which requirements are complete and which still need attention.",
    "If a movement fails, inspect what changed before trying again.",
    "Avoid repeating ineffective motions without checking the new view.",
    "Choose the next reachable step from the current image and hand positions.",
    "Double-check which objects should move and which should stay where they are.",
    "Before withdrawing a hand, check whether the surrounding space is clear.",
    "Look for any remaining mismatch between the scene and the instruction.",
    "Verify completion before stopping.",
    "Check both hands.",
    "Work steadily.",
)


def _pack(x):
    x = np.asarray(x, dtype=np.float32)
    return b64encode((x / np.linalg.norm(x)).astype("<f2").tobytes()).decode("ascii")


def _unpack(key):
    for name in ("k_task", "k_vis"):
        x = np.frombuffer(b64decode(key[name]), "<f2").astype(np.float32)
        yield x / np.linalg.norm(x)


def make_key(ora, instruction, images):
    """Mean token embedding and pooled three-view features, with no proprioceptive tokens."""
    import torch
    from ora.inference.streaming.backend import StreamingObservation
    from ora.robot.protocol import decode_jpeg_rgb

    model, policy = ora.backend.engine, ora.backend.policy
    views = tuple(decode_jpeg_rgb(j, shape) for j, shape in zip(images, ora.native.SHAPES, strict=True))
    obs = StreamingObservation(0, 0, 2000., views, np.empty(0, np.float32), proprioception_enabled=False)
    with torch.inference_mode():
        emb = model.get_input_embeddings()
        ids = policy.tokenizer.encode(instruction, add_special_tokens=False)
        text = emb(torch.tensor(ids, device=emb.weight.device)).float().mean(0)
        prepared = policy.prepare_gpu(obs, instruction)
        features = model.model.get_image_features(
            pixel_values=prepared.pixel_values, image_grid_thw=prepared.image_grid_thw.to(emb.weight.device),
            return_dict=True,
        ).pooler_output
        if not torch.is_tensor(features):
            features = torch.cat(tuple(features), dim=0)
        visual = features.reshape(-1, features.shape[-1]).float().mean(0)
    return dict(k_task=_pack(text.cpu().numpy()), k_vis=_pack(visual.cpu().numpy()))


@dataclass
class Hit:
    prefix: str = ""
    tokens: int = 0
    ids: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    outcomes: list[str] = field(default_factory=list)
    target_tokens: int = 0
    target_ids: list[str] = field(default_factory=list)
    overlap: int = 0


def _size(tok, text):
    return len(tok.encode(text, add_special_tokens=False))


def _generic(tok, target):
    notes = ""
    for sentence in GENERIC:
        candidate = notes + sentence + " "
        if _size(tok, HEADER + candidate.strip() + "\n" + CUE) <= target:
            notes = candidate
    return HEADER + notes.strip() + "\n" + CUE


def _card(tok, card, limit):
    """Fit complete fields, protecting observed outcomes and inferred lessons."""
    def plain(name):
        text = re.sub(r"<[^>]*>", " ", card[name])
        # A compact writer field can end mid-word. Omit that fragment
        # from the prefill, preserving the raw model response in the log.
        text = re.sub(r"\s+\S*…\.?", "…", text)
        return " ".join(text.split())

    check = plain("lesson").rstrip("?. ")
    fields = [f"Scene | {plain('situation')}", f"Tried | {plain('attempted_action')}",
              f"Observed | {plain('observed_outcome')}", f"Check (inferred) | {check}?",
              f"Applies | {plain('applicability')}"]
    line = "\n".join(fields) + "\n"
    for optional in (4, 0, 1):
        if _size(tok, line) <= limit:
            break
        fields[optional] = ""
        line = "\n".join(filter(None, fields)) + "\n"
    return line


def _matched_draw(cards, target, render, target_tokens, seed):
    """Uniform sampling within outcome strata, including natural overlap with the neighbors."""
    rng = random.Random(seed)
    best, gap = None, float("inf")
    for _ in range(32):
        chosen = []
        for j in target:
            pool = [i for i, c in enumerate(cards)
                    if i not in chosen and c["outcome_type"] == cards[j]["outcome_type"]]
            chosen.append(rng.choice(pool))
        _, count = render(chosen)
        distance = abs(count - target_tokens)
        if distance <= 10:
            return chosen
        if distance < gap:
            best, gap = chosen, distance
    return best


def retrieve(bank, key, tokenizer, arm, seed=0):
    """IDs, source episodes and similarity scores are audit metadata only."""
    if arm == "B0" or not bank.cards:
        return Hit()
    cards = bank.cards
    q_text, q_rgb = _unpack(key)
    scores = []
    for card in cards:
        text, rgb = _unpack(card["key"])
        scores.append(.5 * float(q_text @ text) + .5 * float(q_rgb @ rgb))
    target = sorted(range(len(cards)), key=scores.__getitem__, reverse=True)[:3]
    limit = (PREFIX_TOKENS - _size(tokenizer, HEADER + CUE) - 3) // len(target)
    lines = [_card(tokenizer, c, limit) for c in cards]

    def render(indices):
        prefix = HEADER + "".join(lines[i] for i in indices) + CUE
        count = _size(tokenizer, prefix)
        if count > PREFIX_TOKENS:
            raise ValueError(f"Experience prefix exceeded the token budget ({count})")
        return prefix, count

    _, target_tokens = render(target)
    hit = Hit(target_tokens=target_tokens, target_ids=[cards[i]["experience_id"] for i in target])
    if arm == "B1":
        hit.prefix = _generic(tokenizer, target_tokens)
        hit.tokens = _size(tokenizer, hit.prefix)
        return hit
    if arm == "B2":
        chosen = _matched_draw(cards, target, render, target_tokens, seed)
    elif arm == "B3":
        chosen = target
    else:
        raise ValueError(f"Unknown arm {arm}")
    hit.prefix, hit.tokens = render(chosen)
    hit.ids = [cards[i]["experience_id"] for i in chosen]
    hit.outcomes = [cards[i]["outcome_type"] for i in chosen]
    hit.scores = [scores[i] for i in chosen]
    hit.overlap = len(set(target).intersection(chosen))
    return hit
