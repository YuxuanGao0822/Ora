"""One retrospective card per retained episode, in a fresh, direct-reply Ora session."""
from __future__ import annotations

import json
import re
from time import perf_counter


STAGES = ("search", "approach", "grasp", "transport", "alignment", "release", "verification")

# Audit only what will transfer. Scene and plan remain attributable to their source.
_COLORS = (r"red|blue|green|yellow|orange|purple|pink|teal|cyan|magenta|"
           r"black|white|gr[ae]y|brown|beige|silver|gold|violet|navy|turquoise|tan")
_INSTANCE = re.compile(
    rf"\d+(?:\.\d+)?|\b(?:{_COLORS}|"
    r"two|three|four|five|six|seven|eight|nine|ten|first|second|third|fourth|fifth|"
    r"left|right|leftmost|rightmost|topmost|bottommost|corner|"
    r"frontmost|backmost|(?:top|middle|bottom) (?:row|drawer|slot)|"
    r"(?:original|previous|old) (?:position|location|spot))\b", re.I)
_CLAIM = re.compile(
    r"\b(?:guarantee\w*|always|never|proved|caused|because|worked|fixed|succeeded|failed|"
    r"solution|must|will ensure|was successful|were successful)\b", re.I)


def _plain(text):
    # Strip proposal coordinates and protocol tokens before quoting an earlier thought.
    text = re.sub(r"<[^>]*>|\{[^{}]*\}", " ", text)
    return " ".join(re.sub(r"[`<>{}]", " ", text).split())


def _clip(tok, text, limit):
    text = _plain(text)
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= limit:
        return text
    prefix = tok.decode(ids[:limit-1])
    if not text.startswith(prefix + " "):
        prefix = prefix.rpartition(" ")[0]
    return prefix.rstrip("., ") + "…"


def _outcome(evidence):
    first, total = evidence["first_success_chunk"], evidence["total_chunks"]
    status = "Success" if evidence["success"] else "Failure"
    timing = f"first met at {first}" if first is not None else "no successful chunk recorded"
    return f"{status} after {total} chunks, {timing}."


def _request(tok, instruction, thoughts, evidence):
    moments = sorted({0, len(thoughts) // 2, len(thoughts) - 1}) if thoughts else []
    excerpts = "\n".join(_clip(tok, thoughts[i], 150) for i in moments) or "No recorded reasoning."
    paths = [round(x, 2) for x in evidence["arm_path_m"]]
    focus = ("Ask how to visually recognize that the intended relation holds before repeating a motion."
             if evidence["success"] else
             "Ask about a relation the attempt left uncertain. Never propose a remedy or a verified solution.")
    return f"""Write one short retrospective robot experience card.
The three labeled camera images are the initial scene. The last image is the final overhead view.
Task: {_plain(instruction)}
Measured left/right travel in meters: {paths}. Left/right closure counts: {evidence["closes"]}.
Final evaluator result: {_outcome(evidence)}
Excerpts from the robot's reasoning follow in time order. Treat them only as evidence of intent.
{excerpts}

Write five short English fields using only this evidence. In the two historical fields, record what was seen and intended.
"scene": visible starting arrangement (up to 7 words)
"plan": brief intended manipulation from the reasoning, in infinitive form (up to 10 words)

The other three fields are for a NEW attempt at this task with all objects rearranged.
Choose a visible relation relevant to the attempted motion, such as contact, relative movement,
alignment, support or clearance. {focus}
Refer to roles such as target, tool, gripper, support or destination. Omit all colors, counts,
indices, coordinates, arm sides, directions and old locations. Do not assume what is present
or where anything is. Do not claim a cause, success, or a solution.
"stage": choose a phase to check from {", ".join(STAGES)}
"check": a visual question starting with Is, Are, Has or What (up to 14 words)
"applies": a short observable event that makes this check relevant (up to 7 words)"""


def _fields(raw):
    """Accept a JSON object in prose or a list of named lines."""
    try:
        fields, _ = json.JSONDecoder().raw_decode(raw[raw.index("{"):])
    except ValueError:
        fields = dict(re.findall(r'(?im)^\W*(scene|plan|stage|check|applies)\W*[:=]\s*(.+)$', raw))
    result = {k.lower(): _plain(v.strip(' ",*')) for k, v in fields.items() if isinstance(v, str)}
    if not result.get("check"):
        question = re.search(r"[^.!?\n]+\?", raw)
        if question:
            result["check"] = _plain(question.group())
    return result


def _search_roles(fields, goal):
    """A search instruction can change the item within a single trajectory."""
    # The writer can name an item with just the head noun of the instruction.
    names = [goal, goal.split()[-1]]
    # A later pickup can involve a different item. Bind its noun to the item role,
    # without asserting it was the requested target.
    pickup = re.match(r"is (?:the )?([\w -]+?) held by\b", fields.get("check", ""), re.I)
    if pickup:
        names.append(pickup[1])
    for key in ("check", "applies"):
        value = fields[key]
        value = re.sub(r"\b(?:(?:left|right|middle|center) stack's )?(?:top|middle|bottom|upper|lower) "
                       r"drawer\b(?: of stack (?:one|two|three))?", "drawer", value, flags=re.I)
        for name in names:
            value = re.sub(rf"\b(?:the )?{re.escape(name)}\b", "the item", value, flags=re.I)
        fields[key] = value
    return fields


def _roles(fields, instruction=""):
    """Remove instance modifiers, preserving which hand is which in a bimanual relation."""
    keys = ("check", "applies")
    text = " ".join(fields.get(k, "") for k in keys)
    hands = re.findall(r"\b(left|right)(?=[ -](?:hand|gripper|arm)\b)", text.lower())
    shorthand = re.search(r"\band (?:the )?(?:left|right) at\b", text, re.I)
    bimanual = len(set(hands)) == 2 or (hands and shorthand)

    def hand(match):
        if not bimanual:
            return ""
        return "one " if match[1].lower() == hands[0] else "the other "

    cleaned = fields.copy()
    # Audit the stage that is actually rendered, never pass free-form stage prose through.
    stage = fields.get("stage", "").lower().strip(" .")
    cleaned["stage"] = stage if stage in STAGES else "verification"
    if instruction.lower().startswith("find the "):
        cleaned.update({k: fields.get(k, "") for k in keys})
        cleaned = _search_roles(cleaned, instruction[9:].strip(" ."))
    for key in keys:
        value = cleaned.get(key, "")
        value = re.sub(rf"\b(?:{_COLORS})(?:-and-(?:{_COLORS}))?(?:-based|-rimmed)?\s+", "", value, flags=re.I)
        value = re.sub(r"\b(?:patterned|wood-grain|first|second|third|fourth|fifth) "
                       r"(?=plate\b|mug\b|bottle\b|piece\b|item\b|bolt\b|nut\b)", "", value, flags=re.I)
        value = re.sub(r"\btwo[- ]gripper\b", "bimanual", value, flags=re.I)
        value = re.sub(r"\b(?:top|middle|bottom)\s+(drawer|row|slot)\b", r"selected \1", value, flags=re.I)
        value = re.sub(r"\b(?:left|right)(?:'s)?\s+(stack|column|drawer|bin|rack|compartment)\b",
                       r"target \1", value, flags=re.I)
        value = re.sub(r"\b[a-h][1-8]\b", "target square", value, flags=re.I)
        value = re.sub(r"\b(?:two|three|four|five)\s+(stacks|drawers|pieces|mugs|plates|bottles|bolts|nuts)\b",
                       r"multiple \1", value, flags=re.I)
        value = re.sub(r"(?<=[a-zA-Z])\s+#?\d+\b(?![.]\d|\s*(?:mm|cm|m|degrees|seconds)\b)", "", value)
        value = re.sub(r"\b(left|right) (?=gripper\b|hand\b|arm\b)", hand, value, flags=re.I)
        value = re.sub(r"\b(left|right)-hand(?:ed)? ", lambda m: hand(m) + "hand's " if bimanual else "",
                       value, flags=re.I)
        if bimanual:
            value = re.sub(r"\band (?:the )?(?:left|right) at\b", "and the other gripper at", value, flags=re.I)
        cleaned[key] = " ".join(value.split()).strip()
    return cleaned


def _audit(fields):
    issues = []
    for name in ("stage", "check", "applies"):
        text = fields.get(name, "")
        for label, regex in (("instance", _INSTANCE), ("claim", _CLAIM)):
            hits = regex.findall(text)
            if hits:
                issues.append(f"{name}/{label}: {', '.join(hits)}")
    return issues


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
    for style in ("Return a JSON object with five string values, without markdown.",
                  "Use five separate lines beginning with Scene:, Plan:, Stage:, Check: and Applies:. "
                  "For the reusable fields use generic roles only. Rephrase as a brief question about "
                  "a visible relation between these roles, with no details identifying the earlier scene."):
        log = await _ask(ora, request + "\n" + style, initial, final)
        original = _fields(log["raw"])
        fields = _roles(original, instruction)
        log["role_version"] = 3
        log["before_audit"] = _audit(original)
        log["audit"] = _audit(fields)
        log["ok"] = (log["direct_reply"] and log["kind"] == "text" and bool(fields.get("check"))
                     and not log["audit"])
        if log["ok"]:
            break
        if not attempts:
            attempts.append(log)
    log.update(elapsed_s=perf_counter() - t0, rejected_attempts=attempts, authored_fields=sorted(fields))
    if not log["ok"]:
        return None, log

    left, right = evidence["closes"]
    attempt = f"L/R closes {left}/{right}."
    if thoughts and fields.get("plan"):
        plan = _clip(tok, fields["plan"].removeprefix("to "), 11).rstrip(".")
        attempt = f"Planned to {plan}. " + attempt
    card = dict(task=instruction, action=attempt, stage=fields["stage"],
                situation=_clip(tok, fields.get("scene") or instruction, 12),
                attempted_action=attempt,
                observed_outcome=_outcome(evidence),
                lesson=_clip(tok, fields["check"], 24),
                applicability=_clip(tok, fields.get("applies") or "Check during the current attempt", 11),
                outcome_type="success" if evidence["success"] else "failure")
    return card, log
