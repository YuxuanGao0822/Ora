"""Concrete Action-Outcome Experience Writer using frozen Ora-BF16.

Preserves observable hands, objects, actions, and actionable manipulation lessons
while strictly separating verified factual outcomes from transferable hypotheses.
"""
from __future__ import annotations

import json
import re
from time import perf_counter


STAGES = ("search", "approach", "grasp", "transport", "alignment", "release", "verification")

_SPECIAL = re.compile(r"<\|[^|>]+\|>|</?think>", re.I)
_GROUNDING_JSON = re.compile(r"`?\{[^{}]*(?:bbox_2d|point_2d|path_2d)[^{}]*\}`?", re.I)


def clean_text(text: str) -> str:
    """Remove protocol tags and raw 2D coordinate JSON while keeping concrete words."""
    text = _SPECIAL.sub(" ", text)
    text = _GROUNDING_JSON.sub(" ", text)
    text = re.sub(r"[`<>]", " ", text)
    return " ".join(text.split()).strip()


def clip_tokens(tok, text: str, limit: int) -> str:
    text = clean_text(text)
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= limit:
        return text
    prefix = tok.decode(ids[: max(1, limit - 1)], skip_special_tokens=True)
    if " " in prefix and not text.startswith(prefix + " "):
        prefix = prefix.rpartition(" ")[0]
    return prefix.rstrip(".,;: ") + "."


def factual_outcome_header(evidence: dict) -> str:
    first = evidence.get("first_success_chunk")
    total = int(evidence.get("total_chunks", 0))
    if evidence.get("success"):
        timing = f"first reached goal at chunk {first}/{total}" if first is not None else f"completed in {total} chunks"
        return f"Success ({timing})."
    if first is not None:
        return f"Failure (briefly reached goal at chunk {first} but lost it before chunk {total})."
    return f"Failure (did not reach goal within {total} chunks)."


def build_writer_prompt(tok, instruction: str, thoughts: list[str], evidence: dict) -> str:
    """Ask frozen Ora to summarize concrete context, action, outcome, and lesson."""
    if thoughts:
        indices = sorted({0, len(thoughts) // 2, len(thoughts) - 1})
        excerpts = "\n".join(f"- Step excerpt {k + 1}: {clip_tokens(tok, thoughts[i], 140)}"
                             for k, i in enumerate(indices))
    else:
        excerpts = "- No recorded reasoning."
    paths = [round(float(x), 2) for x in evidence.get("arm_path_m", [0.0, 0.0])]
    closes = evidence.get("closes", [0, 0])
    outcome_fact = factual_outcome_header(evidence)

    if evidence.get("success"):
        lesson_hint = (
            "Write one concrete, actionable manipulation lesson explaining what sequence, "
            "grasp/alignment choice, or bimanual coordination made this attempt work well and faster."
        )
    else:
        lesson_hint = (
            "Write one concrete, actionable manipulation lesson identifying what likely went wrong "
            "or was missed (e.g., grasp slip, misalignment, premature release, skipped verification, "
            "or repeating an ineffective motion) and what concrete adjustment to try on a future run."
        )

    return f"""Summarize this robot manipulation episode as a concrete Action-Outcome Experience Record.
The first three camera images show the initial tabletop scene. The fourth image shows the final overhead view.

Task instruction: {clean_text(instruction)}
Verified evaluator result: {outcome_fact}
Measured left/right arm travel (m): {paths}. Left/right gripper closures: {closes}.
Robot reasoning excerpts (chronological):
{excerpts}

Return a single JSON object with six short, concrete English string fields (no markdown fences):
- "stage": main phase involved, one of {", ".join(STAGES)}
- "context": what objects, layout, and hand setup were involved in this episode (1 sentence, <= 22 words; concrete details allowed, no pixel coordinates)
- "executed_action": what manipulation sequence the robot actually attempted with its left/right arms (1 sentence, <= 24 words)
- "observed_outcome": observable physical result visible in the final view and trajectory, strictly consistent with the verified evaluator result (1 sentence, <= 22 words)
- "lesson": {lesson_hint} Do NOT write a generic yes/no check question; write a direct, useful behavioral takeaway (1 sentence, <= 26 words).
- "applicability": when a future episode should retrieve and apply this experience (<= 14 words)"""


def parse_writer_output(raw: str) -> dict[str, str]:
    """Parse JSON or key-value lines without brittle rejections."""
    raw = clean_text(raw) if "<think>" in raw else raw.strip()
    fields: dict = {}
    if "{" in raw:
        try:
            obj, _ = json.JSONDecoder().raw_decode(raw[raw.index("{"):])
            if isinstance(obj, dict):
                fields = obj
        except ValueError:
            pass
    if not fields:
        pairs = re.findall(
            r'(?im)^\W*(stage|context|executed_action|observed_outcome|lesson|applicability)\W*[:=]\s*(.+)$',
            raw,
        )
        fields = dict(pairs)
    out: dict[str, str] = {}
    for key in ("stage", "context", "executed_action", "observed_outcome", "lesson", "applicability"):
        val = fields.get(key)
        if isinstance(val, str):
            out[key] = clean_text(val.strip(' ",*'))
    stage = out.get("stage", "").lower().strip(" .")
    out["stage"] = stage if stage in STAGES else "verification"
    return out


async def _query_ora(ora, prompt: str, initial: list[bytes], final: list[bytes]) -> dict:
    from ora.inference.streaming.backend import StreamingChat, StreamingObservation
    from ora.robot.protocol import ChatAttachment, decode_jpeg_rgb

    p, native = ora.backend.policy, ora.native
    rgb = tuple(decode_jpeg_rgb(j, shape) for j, shape in zip(initial, native.SHAPES, strict=True))
    obs = StreamingObservation(
        0, 0, 2000.0, rgb, native.np.empty(0, native.np.float32),
        proprioception_enabled=False, text_temperature=0.0, text_top_k=1,
    )
    chat = StreamingChat(prompt, obs, ChatAttachment("image", "final.jpg", final[0]), enable_thinking=False)
    start = await ora.start("", 0)
    try:
        hf = ora.stream.session
        hf.cfg = hf.cfg.model_copy(update={"max_text_tokens": 320})
        hf.trace = []
        async for _ in ora.stream.infer_chat(chat):
            pass
        reply = hf.trace[-1]
        ids = reply["ids"]
        body = ids[1:-1] if ids[-1] == p.protocol.stop_token_id else ids[1:]
        raw = p.tokenizer.decode(body, skip_special_tokens=False).strip()
    finally:
        end = await ora.close_episode()
    return dict(
        reset=start["fresh"] and end["released"],
        raw=raw,
        kind=reply["kind"],
        direct_reply=(ids[0] == p.reply_start_id and p.protocol.think_token_id not in body),
        tokens=end["tokens"],
    )


async def write_experience_card(
    ora,
    instruction: str,
    thoughts: list[str],
    evidence: dict,
    initial: list[bytes],
    final: list[bytes],
) -> tuple[dict | None, dict]:
    """Generate a concrete Action-Outcome Experience Record in a fresh isolated session."""
    t0 = perf_counter()
    tok = ora.backend.policy.tokenizer
    prompt = build_writer_prompt(tok, instruction, thoughts, evidence)
    attempts = []
    fields: dict[str, str] = {}
    log: dict = {}

    for extra in (
        "",
        "\nRespond ONLY with six lines starting with stage:, context:, executed_action:, observed_outcome:, lesson:, applicability:.",
    ):
        log = await _query_ora(ora, prompt + extra, initial, final)
        fields = parse_writer_output(log["raw"])
        ok = (
            log["reset"]
            and log["kind"] == "text"
            and bool(fields.get("executed_action"))
            and bool(fields.get("lesson"))
        )
        log["ok"] = ok
        if ok:
            break
        attempts.append(log)

    log.update(elapsed_s=perf_counter() - t0, rejected_attempts=attempts)
    if not log.get("ok"):
        return None, log

    fact_head = factual_outcome_header(evidence)
    obs_tail = clip_tokens(tok, fields.get("observed_outcome", ""), 26)
    observed_outcome = f"{fact_head} {obs_tail}".strip() if obs_tail else fact_head

    card = dict(
        task=clean_text(instruction),
        stage=fields["stage"],
        outcome_type="success" if evidence.get("success") else "failure",
        context=clip_tokens(tok, fields.get("context") or instruction, 28),
        executed_action=clip_tokens(tok, fields["executed_action"], 30),
        observed_outcome=clip_tokens(tok, observed_outcome, 36),
        lesson=clip_tokens(tok, fields["lesson"], 34),
        applicability=clip_tokens(tok, fields.get("applicability") or "Similar manipulation configuration.", 18),
    )
    return card, log
