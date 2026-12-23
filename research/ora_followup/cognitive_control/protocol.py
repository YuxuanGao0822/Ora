"""Model-facing instructions and the single-reply grammar shared by rollout and SFT."""
from __future__ import annotations

import json
import math
import re

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")

_OPENING = "Inspect the current views. Give one short plaintext robot plan in <plan>...</plan>."
_CHECK = (
    "Check the current views against every task requirement. Reply <done/> only if visibly complete. "
    "Otherwise give one short sentence per field using these exact labels: "
    "<fold>Completed: ... | Remaining/Error: ... | Next: ...</fold>."
)
_TOOLS = (
    "If necessary, request one tool instead and wait for its result. "
    'Crop format: <tool:zoom>{"camera":"base_0_rgb","bbox_2d":[x1,y1,x2,y2]}</tool:zoom> '
    f"(x1,y1,x2,y2 in 0-1000, cameras in order: {', '.join(CAMERAS)}). "
    "Compute with <tool:python>print(2 + 3)</tool:python> "
    "(math, numpy, itertools, collections, fractions, statistics only)."
)


def instructions(stage: str, tools_left: int) -> str:
    goal = {"opening": _OPENING, "check": _CHECK}[stage]
    tools = (f" {_TOOLS} Calls left: {tools_left}. Use Python to check nontrivial calculations; "
             "zoom if visual details are unclear.") if tools_left else ""
    choices = "<tool:python> or <tool:zoom> or " if tools_left else ""
    choices += "<plan>" if stage == "opening" else "<fold>Completed: or <done/>"
    return f"{goal}{tools}\nReturn ONE XML command. Begin with {choices}."


def operator_prompt(task: str) -> str:
    return ("You are a visual planning assistant. You can send exactly one XML command per message "
            "to a robot controller. No other text is understood.\n"
            "The three images in order are base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb.\n"
            f"Robot task: {task}")


_TAG = re.compile(r"<(?:tool:(zoom|python)|(plan|fold|done))(?=[\s/>]|$)")
_FOLD = re.compile(r"Completed:\s*(.+?)\s*\|\s*Remaining/Error:\s*(.+?)\s*\|\s*Next:\s*(.+)", re.S)


def _box(body: str) -> dict | None:
    obj = json.loads(body)
    if not isinstance(obj, dict) or set(obj) != {"camera", "bbox_2d"} or obj["camera"] not in CAMERAS:
        return None
    xy = obj["bbox_2d"]
    if isinstance(xy, list) and len(xy) == 4 and all(type(x) in (int, float) and math.isfinite(x) for x in xy):
        return obj
    return None


def parse(text: str) -> dict:
    """Keep malformed calls in the diagnostics, never execute tags quoted in earlier thinking."""
    reply = text.rsplit("</think>", 1)[-1].strip().removeprefix("<think>").strip()
    reply = reply.removesuffix("<|im_end|>").strip()
    tags = list(_TAG.finditer(reply))
    kind = (tags[0][1] or tags[0][2]) if tags else "invalid"
    bad = dict(kind=kind, valid=False, value=None)
    if len(tags) != 1:
        return bad
    if kind == "done":
        return dict(kind=kind, valid=reply == "<done/>", value=None)
    name = f"tool:{kind}" if kind in ("zoom", "python") else kind
    match = re.fullmatch(fr"<{name}>(.*?)</{name}>", reply, re.S)
    if not match or not (body := match[1].strip()) or re.search(r"</?(?:tool:|plan\b|fold\b|done\b|think\b)", body):
        return bad
    if kind == "zoom":
        try:
            body = _box(body)
        except (ValueError, OverflowError, RecursionError):
            return bad
        if body is None:
            return bad
    if kind == "fold":
        fields = _FOLD.fullmatch(body)
        if not fields or not all(x.strip() for x in fields.groups()):
            return bad
    return dict(kind=kind, valid=True, value=body)
