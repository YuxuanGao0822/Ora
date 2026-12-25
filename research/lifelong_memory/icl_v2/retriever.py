"""V2.1 Spatial-grid mean-centered visual retriever with B1 control, direct Top-K, and abstention gate."""
from __future__ import annotations

from base64 import b64encode
from dataclasses import dataclass, field
import random
import re

import numpy as np

from .bank import ExperienceBank, unpack_vec


MAX_SUFFIX_TOKENS = 240
HEADER = (
    "\n\nPrior episode experience "
    "(historical evidence only, not the current scene; verify from current views):\n"
)
GENERIC_ADVICE_BODY = (
    "[General Guidance | Tabletop Manipulation]\n"
    "Context: Varied object layouts and bimanual tabletop manipulation tasks.\n"
    "Strategy: Choose a clean left/right arm sequence, align the gripper stably before lifting or "
    "placing, and keep objects supported until cleanly seated.\n"
    "Verification: Confirm all required objects are properly placed in the current views before resting.\n"
)


def pack_vec(x: np.ndarray) -> str:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(x))
    if norm > 1e-12:
        x = x / norm
    return b64encode(x.astype("<f2").tobytes()).decode("ascii")


def _pool_spatial_grid(tokens: np.ndarray, grid_h: int, grid_w: int, bins: int = 2) -> np.ndarray:
    """Pool a camera's [H*W, D] ViT patch tokens into a [bins*bins, D] spatial descriptor."""
    d = tokens.shape[-1]
    if grid_h * grid_w != tokens.shape[0] or grid_h < bins or grid_w < bins:
        mean = tokens.mean(axis=0, keepdims=True)
        return np.repeat(mean, bins * bins, axis=0).reshape(-1)
    grid = tokens.reshape(grid_h, grid_w, d)
    h_edges = np.linspace(0, grid_h, bins + 1, dtype=int)
    w_edges = np.linspace(0, grid_w, bins + 1, dtype=int)
    quads = []
    for r in range(bins):
        for c in range(bins):
            quads.append(grid[h_edges[r]:h_edges[r + 1], w_edges[c]:w_edges[c + 1]].mean(axis=(0, 1)))
    return np.concatenate(quads, axis=0)


def make_key(ora, instruction: str, images: list[bytes]) -> dict:
    """Task-specific + 2x2 spatial-grid base RGB + dual-wrist visual descriptor (no unused fields)."""
    import torch
    from ora.inference.streaming.backend import StreamingObservation
    from ora.robot.protocol import decode_jpeg_rgb

    model, policy = ora.backend.engine, ora.backend.policy
    views = tuple(decode_jpeg_rgb(j, shape) for j, shape in zip(images, ora.native.SHAPES, strict=True))
    obs = StreamingObservation(0, 0, 2000.0, views, np.empty(0, np.float32), proprioception_enabled=False)
    merge = int(getattr(model.config.vision_config, "spatial_merge_size", 2))

    with torch.inference_mode():
        emb = model.get_input_embeddings()
        ids = policy.tokenizer.encode(instruction, add_special_tokens=False)
        text = emb(torch.tensor(ids, device=emb.weight.device)).float().mean(0).cpu().numpy()

        prepared = policy.prepare_gpu(obs, instruction)
        grid_thw = prepared.image_grid_thw.to(emb.weight.device)
        features = model.model.get_image_features(
            pixel_values=prepared.pixel_values,
            image_grid_thw=grid_thw,
            return_dict=True,
        ).pooler_output
        if not torch.is_tensor(features):
            features = torch.cat(tuple(features), dim=0)
        feats_np = features.reshape(-1, features.shape[-1]).float().cpu().numpy()
        grids = prepared.image_grid_thw.cpu().tolist()

    parts = []
    offset = 0
    for cam_idx, (t, h, w) in enumerate(grids):
        hm, wm = max(1, int(h) // merge), max(1, int(w) // merge)
        count = int(t) * hm * wm
        cam_tokens = feats_np[offset: offset + count]
        offset += count
        if cam_idx == 0:
            parts.append(_pool_spatial_grid(cam_tokens, hm, wm, bins=2))
        else:
            parts.append(cam_tokens.mean(axis=0))
    vis_grid = np.concatenate(parts, axis=0) if parts else feats_np.mean(axis=0)
    return dict(k_task=pack_vec(text), k_vis_grid=pack_vec(vis_grid))


def _centered_cosines(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Mean-center against the bank's background vector so object layout differences drive cosine."""
    if len(matrix) == 0:
        return np.zeros((0,), dtype=np.float32)
    if len(matrix) == 1:
        return np.asarray([float(np.dot(query, matrix[0]))], dtype=np.float32)
    mean = matrix.mean(axis=0)
    q = query - mean
    m = matrix - mean
    q_norm = float(np.linalg.norm(q))
    m_norms = np.linalg.norm(m, axis=1)
    if q_norm < 1e-8:
        return np.zeros((len(matrix),), dtype=np.float32)
    denom = np.maximum(q_norm * m_norms, 1e-8)
    return (m @ q) / denom


def score_bank(bank: ExperienceBank, key: dict) -> np.ndarray:
    """Relevance scores from centered 2x2 spatial-grid visual cosine (+ task text only if diverse)."""
    if not bank.cards:
        return np.zeros((0,), dtype=np.float32)
    q_vis = unpack_vec(key["k_vis_grid"])
    s_vis = _centered_cosines(q_vis, bank.vis_matrix())
    if bank.has_diverse_instructions():
        q_task = unpack_vec(key["k_task"])
        s_task = _centered_cosines(q_task, bank.task_matrix())
        return 0.5 * s_vis + 0.5 * s_task
    return s_vis


def leave_one_out_stats(bank: ExperienceBank) -> dict:
    """Zero-leakage LOO similarity diagnostics strictly on the Support bank."""
    n = len(bank.cards)
    if n < 2:
        return dict(n=n, top1_scores=[], min=None, p25=None, median=None, p75=None, max=None)
    vis = bank.vis_matrix()
    task = bank.task_matrix()
    diverse = bank.has_diverse_instructions()
    top1 = []
    all_pair = []
    for i in range(n):
        mask = [j for j in range(n) if j != i]
        s_vis = _centered_cosines(vis[i], vis[mask])
        scores = 0.5 * s_vis + 0.5 * _centered_cosines(task[i], task[mask]) if diverse else s_vis
        top1.append(float(scores.max()))
        all_pair.extend(float(x) for x in scores)
    arr = np.asarray(top1, dtype=np.float32)
    return dict(
        n=n,
        top1_scores=[round(x, 4) for x in top1],
        min=round(float(arr.min()), 4),
        p25=round(float(np.percentile(arr, 25)), 4),
        p35=round(float(np.percentile(arr, 35)), 4),
        median=round(float(np.percentile(arr, 50)), 4),
        p75=round(float(np.percentile(arr, 75)), 4),
        max=round(float(arr.max()), 4),
        pair_std=round(float(np.std(all_pair)), 4),
    )


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _lesson_jaccard(a: dict, b: dict) -> float:
    sa = _word_set(a.get("inferred_lesson") or a.get("lesson", ""))
    sb = _word_set(b.get("inferred_lesson") or b.get("lesson", ""))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def format_card(card: dict, index: int) -> str:
    """Render grounded V2.1 record separating verified facts, attempted plan, and inferred lesson."""
    tag = "Success" if card["outcome_type"] == "success" else "Failure"
    plan = card.get("intended_action") or card.get("executed_action", "")
    motion = card.get("motion_facts", "")
    plan_hdr = f"Attempted ({motion})" if motion else "Attempted"
    verified = card.get("verified_terminal_outcome", "")
    final_obs = card.get("observed_final_state", "")
    outcome = f"{verified} {final_obs}".strip() if verified else card.get("observed_outcome", "")
    lesson = card.get("inferred_lesson") or card.get("lesson", "")
    return (
        f"[Exp {index} | {tag} | {card.get('stage', 'manipulation')}]\n"
        f"Context: {card['context']}\n"
        f"{plan_hdr}: {plan}\n"
        f"Outcome: {outcome}\n"
        f"Lesson (inferred): {lesson}\n"
    )


def _token_len(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


@dataclass
class RetrievalHit:
    suffix: str = ""
    tokens: int = 0
    ids: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    outcomes: list[str] = field(default_factory=list)
    top1_score: float | None = None
    top2_score: float | None = None
    injected_count: int = 0
    abstained: bool = False
    target_ids: list[str] = field(default_factory=list)
    target_tokens: int = 0


def _select_indices(
    cards: list[dict],
    scores: np.ndarray,
    top_k: int,
    min_score: float,
    use_mmr: bool = False,
    max_jaccard: float = 0.70,
) -> list[int]:
    order = sorted(range(len(cards)), key=lambda i: float(scores[i]), reverse=True)
    chosen: list[int] = []
    for idx in order:
        if float(scores[idx]) < min_score:
            break
        if use_mmr and any(_lesson_jaccard(cards[idx], cards[prev]) >= max_jaccard for prev in chosen):
            continue
        chosen.append(idx)
        if len(chosen) >= top_k:
            break
    return chosen


def _render_indices(cards: list[dict], indices: list[int], tok, max_tokens: int = MAX_SUFFIX_TOKENS) -> tuple[str, int, list[int]]:
    if not indices:
        return "", 0, []
    kept: list[int] = []
    body = ""
    for idx in indices:
        chunk = format_card(cards[idx], len(kept) + 1)
        cand = HEADER + body + chunk
        if _token_len(tok, cand) <= max_tokens or not kept:
            body += chunk
            kept.append(idx)
        else:
            break
    text = HEADER + body
    n_tok = _token_len(tok, text)
    if n_tok > max_tokens:
        ids = tok.encode(text, add_special_tokens=False)[:max_tokens]
        text = tok.decode(ids, skip_special_tokens=True).rstrip() + "\n"
        n_tok = _token_len(tok, text)
    return text, n_tok, kept


def retrieve(
    bank: ExperienceBank,
    key: dict,
    tok,
    arm: str,
    *,
    seed: int = 0,
    top_k: int = 2,
    min_score: float = 0.15,
    max_tokens: int = MAX_SUFFIX_TOKENS,
    use_mmr: bool = False,
) -> RetrievalHit:
    """Retrieve Top-K concrete V2.1 records with optional relevance abstention gate.

    Arms:
      - B0: native Ora (zero injection)
      - B1: fixed generic tabletop manipulation guidance (same User suffix slot)
      - B2: matched-count random cards from same bank (respects B3's abstention pattern on same seed)
      - B3: retrieved direct Top-K + LOO-calibrated relevance abstention gate
      - B3_always: retrieved direct Top-K without abstention gate (min_score=-inf, ablates gate)
    """
    if arm == "B0":
        return RetrievalHit()

    if arm == "B1":
        text = HEADER + GENERIC_ADVICE_BODY
        n_tok = _token_len(tok, text)
        return RetrievalHit(
            suffix=text,
            tokens=n_tok,
            ids=["generic_advice"],
            scores=[],
            outcomes=["generic"],
            injected_count=1,
            abstained=False,
        )

    if not bank.cards:
        return RetrievalHit(abstained=True)

    cards = bank.cards
    scores = score_bank(bank, key)
    ranked_scores = sorted((float(x) for x in scores), reverse=True)
    top1 = round(ranked_scores[0], 4) if ranked_scores else None
    top2 = round(ranked_scores[1], 4) if len(ranked_scores) > 1 else None

    gate_threshold = float("-inf") if arm == "B3_always" else float(min_score)
    target = _select_indices(cards, scores, top_k=top_k, min_score=gate_threshold, use_mmr=use_mmr)
    if not target:
        return RetrievalHit(top1_score=top1, top2_score=top2, injected_count=0, abstained=True)

    target_text, target_tokens, target = _render_indices(cards, target, tok, max_tokens=max_tokens)
    target_ids = [cards[i]["experience_id"] for i in target]

    if arm in ("B3", "B3_always"):
        chosen = target
        suffix, n_tok = target_text, target_tokens
    elif arm == "B2":
        rng = random.Random(seed)
        best, best_gap = None, float("inf")
        for _ in range(32):
            draw: list[int] = []
            for j in target:
                pool = [i for i, c in enumerate(cards)
                        if i not in draw and c["outcome_type"] == cards[j]["outcome_type"]]
                if not pool:
                    pool = [i for i in range(len(cards)) if i not in draw]
                if pool:
                    draw.append(rng.choice(pool))
            cand_text, cand_tok, draw_kept = _render_indices(cards, draw, tok, max_tokens=max_tokens)
            gap = abs(cand_tok - target_tokens)
            if gap <= 15 and len(draw_kept) == len(target):
                best = (draw_kept, cand_text, cand_tok)
                break
            if gap < best_gap:
                best_gap = gap
                best = (draw_kept, cand_text, cand_tok)
        chosen, suffix, n_tok = best
    else:
        raise ValueError(f"Unknown arm: {arm}")

    return RetrievalHit(
        suffix=suffix,
        tokens=n_tok,
        ids=[cards[i]["experience_id"] for i in chosen],
        scores=[round(float(scores[i]), 4) for i in chosen],
        outcomes=[cards[i]["outcome_type"] for i in chosen],
        top1_score=top1,
        top2_score=top2,
        injected_count=len(chosen),
        abstained=False,
        target_ids=target_ids,
        target_tokens=target_tokens,
    )
