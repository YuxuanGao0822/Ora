"""V2.1 Concrete Action-Outcome Experience Writer using frozen Ora-BF16.

Strictly separates:
  1. Programmatically verified facts (proprioception motion_facts + official evaluator
     verified_terminal_outcome & chunk_log progress trajectory);
  2. CoT-derived intended_action (explicitly labeled as attempted strategy, never
     claiming unobserved mid-episode kinematics);
  3. Final overhead visual observation (observed_final_state);
  4. Transferable behavioral hypothesis (inferred_lesson + applicability).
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


def summarize_chunk_log(chunk_log: list[dict] | None) -> dict:
    """Extract purely factual progress peaks/drops from the official chunk log."""
    if not chunk_log:
        return {}
    peak_key, peak_val, peak_chunk, end_val = None, -1, None, None
    for row in chunk_log:
        prog = row.get("progress") or {}
        for k, v in prog.items():
            iv = int(v)
            if iv > peak_val:
                peak_key, peak_val, peak_chunk = k, iv, int(row.get("chunk", 0))
    if peak_key is not None:
        end_prog = chunk_log[-1].get("progress") or {}
        end_val = int(end_prog.get(peak_key, 0))
        return dict(
            metric=peak_key,
            peak_value=peak_val,
            peak_chunk=peak_chunk,
            end_value=end_val,
            regressed=end_val < peak_val,
        )
    return {}


def format_motion_facts(evidence: dict) -> str:
    """Compact factual motion summary from recorded proprioception only."""
    paths = [float(x) for x in evidence.get("arm_path_m", [0.0, 0.0])]
    closes = [int(x) for x in evidence.get("closes", [0, 0])]
    return f"L {paths[0]:.1f}m/{closes[0]}c, R {paths[1]:.1f}m/{closes[1]}c"


def factual_outcome_header(evidence: dict) -> str:
    """Programmatically verified terminal outcome from official evaluator & chunk log."""
    first = evidence.get("first_success_chunk")
    total = int(evidence.get("total_chunks", 0))
    prog = evidence.get("progress_summary") or {}
    prog_note = ""
    if prog.get("metric"):
        short = prog["metric"].replace("num_", "").replace("_count", "")
        if prog.get("regressed"):
            prog_note = f"; {short} peaked {prog['peak_value']}@{prog['peak_chunk']}->ended {prog['end_value']}"
        else:
            prog_note = f"; {short}={prog['end_value']}"

    if evidence.get("success"):
        timing = f"fsc={first}/{total}" if first is not None else f"{total} chunks"
        return f"Success ({timing}{prog_note})."
    if first is not None:
        return f"Failure (reached goal@{first} then lost before {total}{prog_note})."
    return f"Failure (0/{total} chunks{prog_note})."


def build_writer_prompt(tok, instruction: str, thoughts: list[str], evidence: dict) -> str:
    """Ask frozen Ora to summarize concrete context, intended attempt, final view, and lesson."""
    if thoughts:
        indices = sorted({0, len(thoughts) // 2, len(thoughts) - 1})
        excerpts = "\n".join(
            f"- CoT excerpt {k + 1}: {clip_tokens(tok, thoughts[i], 130)}"
            for k, i in enumerate(indices)
        )
    else:
        excerpts = "- No recorded reasoning."
    motion_str = format_motion_facts(evidence)
    outcome_fact = factual_outcome_header(evidence)

    if evidence.get("success"):
        lesson_hint = (
            "Write one concrete, actionable lesson hypothesis explaining what strategy, "
            "bimanual split, or alignment choice helped this episode succeed cleanly."
        )
    else:
        lesson_hint = (
            "Write one concrete, actionable lesson hypothesis stating what concrete adjustment "
            "to try next time given the final state and failed attempt. Do NOT invent unobserved "
            "mid-episode collisions or slips unless supported by the final view or verified outcome."
        )

    return f"""Summarize this robot manipulation episode as an honest Action-Outcome Experience Record.
Images 1-3 show the initial three camera views. Image 4 shows the final overhead view.
Keep verified facts separate from inferred lessons. Do NOT invent unobserved mid-episode kinematics.

Task instruction: {clean_text(instruction)}
Verified evaluator outcome: {outcome_fact}
Measured proprioception motion (left/right travel in meters & gripper closes): {motion_str}
Model CoT plan excerpts (chronological — note CoT reflects intended plan, not guaranteed motion):
{excerpts}

Return a single JSON object with six short, concrete English string fields (no markdown fences, third-person wording):
- "stage": main phase involved, one of {", ".join(STAGES)}
- "context": concrete objects, colors/counts, and spatial setup visible in the initial views (1 sentence, <= 18 words, no pixel coordinates)
- "intended_action": third-person summary of what manipulation plan the robot's CoT attempted with its left/right arms (1 sentence, <= 20 words; do NOT copy first-person "I'll" quotes)
- "observed_final_state": ONLY what is visibly observed in the final overhead image (Image 4), strictly consistent with the verified outcome (1 sentence, <= 18 words)
- "inferred_lesson": {lesson_hint} Do NOT write a yes/no question (1 sentence, <= 22 words).
- "applicability": when a future episode should retrieve this record (<= 12 words)"""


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
            r'(?im)^\W*(stage|context|intended_action|executed_action|observed_final_state|observed_outcome|inferred_lesson|lesson|applicability)\W*[:=]\s*(.+)$',
            raw,
        )
        fields = dict(pairs)

    aliases = {
        "stage": ("stage",),
        "context": ("context",),
        "intended_action": ("intended_action", "executed_action"),
        "observed_final_state": ("observed_final_state", "observed_outcome"),
        "inferred_lesson": ("inferred_lesson", "lesson"),
        "applicability": ("applicability",),
    }
    out: dict[str, str] = {}
    for canonical, keys in aliases.items():
        for k in keys:
            val = fields.get(k)
            if isinstance(val, str) and val.strip():
                out[canonical] = clean_text(val.strip(' ",*'))
                break
        out.setdefault(canonical, "")
    stage = out["stage"].lower().strip(" .")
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
        hf.cfg = hf.cfg.model_copy(update={"max_text_tokens": 300})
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
    chunk_log: list[dict] | None = None,
) -> tuple[dict | None, dict]:
    """Generate a fact-grounded V2.1 Action-Outcome Experience Record in an isolated session."""
    t0 = perf_counter()
    tok = ora.backend.policy.tokenizer
    ev = dict(evidence)
    if chunk_log is not None and "progress_summary" not in ev:
        ev["progress_summary"] = summarize_chunk_log(chunk_log)

    prompt = build_writer_prompt(tok, instruction, thoughts, ev)
    attempts = []
    fields: dict[str, str] = {}
    log: dict = {}

    for extra in (
        "",
        "\nRespond ONLY with six lines starting with stage:, context:, intended_action:, observed_final_state:, inferred_lesson:, applicability:.",
    ):
        log = await _query_ora(ora, prompt + extra, initial, final)
        fields = parse_writer_output(log["raw"])
        ok = (
            log["reset"]
            and log["kind"] == "text"
            and bool(fields.get("intended_action"))
            and bool(fields.get("inferred_lesson"))
        )
        log["ok"] = ok
        if ok:
            break
        attempts.append(log)

    log.update(elapsed_s=perf_counter() - t0, rejected_attempts=attempts)
    if not log.get("ok"):
        return None, log

    motion_facts = format_motion_facts(ev)
    verified_outcome = factual_outcome_header(ev)
    final_obs = clip_tokens(tok, fields.get("observed_final_state", ""), 22)
    lesson = clip_tokens(tok, fields["inferred_lesson"], 26)
    intended = clip_tokens(tok, fields["intended_action"], 24)
    context = clip_tokens(tok, fields.get("context") or instruction, 22)

    card = dict(
        schema_version="v2.1",
        task=clean_text(instruction),
        stage=fields["stage"],
        outcome_type="success" if ev.get("success") else "failure",
        context=context,
        intended_action=intended,
        motion_facts=motion_facts,
        verified_terminal_outcome=verified_outcome,
        observed_final_state=final_obs,
        inferred_lesson=lesson,
        applicability=clip_tokens(tok, fields.get("applicability") or "Similar manipulation configuration.", 14),
        # Compatibility aliases for audits
        lesson=lesson,
        observed_outcome=f"{verified_outcome} {final_obs}".strip() if final_obs else verified_outcome,
    )
    return card, log
