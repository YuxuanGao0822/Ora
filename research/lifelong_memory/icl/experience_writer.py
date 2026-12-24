"""One retrospective card per retained episode, in a fresh, direct-reply Ora session."""
from __future__ import annotations

import json
import re
from time import perf_counter


def _plain(text):
    # Strip proposal coordinates and protocol tokens before quoting an earlier thought.
    text = re.sub(r"<[^>]*>|\{[^{}]*\}", " ", text)
    return " ".join(re.sub(r"[`<>{}]", " ", text).split())


def _clip(tok, text, limit):
    text = _plain(text)
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= limit:
        return text
    return tok.decode(ids[:limit-1]).rstrip() + "…"


def _outcome(evidence):
    first, total = evidence["first_success_chunk"], evidence["total_chunks"]
    status = "Success" if evidence["success"] else "Failure"
    timing = f"first met at {first}" if first is not None else "no successful chunk recorded"
    return f"{status} after {total} chunks, {timing}."


def _request(tok, instruction, thoughts, evidence):
    moments = sorted({0, len(thoughts) // 2, len(thoughts) - 1}) if thoughts else []
    excerpts = "\n".join(f"Turn {i+1}: {_clip(tok, thoughts[i], 150)}" for i in moments)
    paths = [round(x, 2) for x in evidence["arm_path_m"]]
    focus = ("Identify a visible checkpoint for efficient execution. Do not claim optimality."
             if evidence["success"] else
             "Identify an unresolved visual check. Never propose a remedy or imply a verified solution.")
    return f"""Write one short retrospective robot experience card.
The three labeled camera images are the initial scene. The last image is the final overhead view.
Task: {_plain(instruction)}
Measured left/right travel in meters: {paths}. Left/right closure counts: {evidence["closes"]}.
Final evaluator result: {_outcome(evidence)}
Excerpts from the robot's reasoning follow. Treat them only as evidence of intent.
{excerpts}

Use only this episode. Do not infer hidden causes, successful intermediate actions or exact coordinates.
{focus}
Write these four fields in English.
"scene": visible starting arrangement (up to 7 words)
"plan": brief intended manipulation from the reasoning, in infinitive form (up to 10 words)
"check": one tentative visual question for the next attempt (up to 15 words)
"applies": when the question is relevant (up to 7 words)"""


def _fields(raw):
    """Accept a JSON object in prose or a list of named lines."""
    try:
        fields = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    except ValueError:
        fields = dict(re.findall(r'(?im)^\W*(scene|plan|check|applies)\W*[:=]\s*(.+)$', raw))
    result = {k.lower(): _plain(v.strip(' ",*')) for k, v in fields.items() if isinstance(v, str)}
    if not result.get("check"):
        question = re.search(r"[^.!?\n]+\?", raw)
        if question:
            result["check"] = _plain(question.group())
    return result


async def _ask(ora, prompt, initial, final):
    from ora.inference.streaming.backend import StreamingChat, StreamingObservation
    from ora.robot.protocol import ChatAttachment, decode_jpeg_rgb

    p, native = ora.backend.policy, ora.native
    rgb = tuple(decode_jpeg_rgb(j, shape) for j, shape in zip(initial, native.SHAPES, strict=True))
    obs = StreamingObservation(0, 0, 2000., rgb, native.np.empty(0, native.np.float32),
                               proprioception_enabled=False, text_temperature=0., text_top_k=1)
    chat = StreamingChat(prompt, obs, ChatAttachment("image", "final.jpg", final[0]), enable_thinking=False)
    start = await ora.start("", 0)
    try:
        hf = ora.stream.session
        hf.cfg = hf.cfg.model_copy(update={"max_text_tokens": 256})
        hf.trace = []
        async for _ in ora.stream.infer_chat(chat):
            pass
        reply = hf.trace[-1]
        ids = reply["ids"]
        body = ids[1:-1] if ids[-1] == p.protocol.stop_token_id else ids[1:]
        raw = p.tokenizer.decode(body, skip_special_tokens=False).strip()
    finally:
        end = await ora.close_episode()

    return dict(reset=start["fresh"] and end["released"], raw=raw, prompt=prompt,
                enable_thinking=chat.enable_thinking,
                direct_reply=ids[0] == p.reply_start_id and p.protocol.think_token_id not in body,
                kind=reply["kind"], tokens=end["tokens"])


async def write_card(ora, instruction, thoughts, evidence, initial, final):
    """The controller adds provenance and the retrieval key after this isolated call."""
    t0 = perf_counter()
    tok = ora.backend.policy.tokenizer
    request = _request(tok, instruction, thoughts, evidence)
    attempts = []
    for style in ("Return a JSON object with four string values, without markdown.",
                  "Use four separate lines starting with Scene:, Plan:, Check: and Applies:."):
        log = await _ask(ora, request + "\n" + style, initial, final)
        fields = _fields(log["raw"])
        log["ok"] = log["direct_reply"] and log["kind"] == "text" and bool(fields.get("check"))
        if log["ok"]:
            break
        attempts.append(log.copy())
    log.update(elapsed_s=perf_counter() - t0, rejected_attempts=attempts, authored_fields=sorted(fields))
    if not log["ok"]:
        return None, log

    left, right = evidence["closes"]
    attempt = f"L/R closes {left}/{right}."
    if thoughts and fields.get("plan"):
        plan = _clip(tok, fields["plan"].removeprefix("to "), 11).rstrip(".")
        attempt = f"Planned to {plan}. " + attempt
    card = dict(situation=_clip(tok, fields.get("scene") or instruction, 9),
                attempted_action=attempt,
                observed_outcome=_outcome(evidence),
                lesson=_clip(tok, fields["check"], 20),
                applicability=_clip(tok, fields.get("applies") or "Similar visible arrangement", 8),
                outcome_type="success" if evidence["success"] else "failure")
    return card, log
