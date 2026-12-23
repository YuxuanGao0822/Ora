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
    "For nontrivial calculations write short code in <tool:python>...</tool:python> and print the "
    "computed result. Do not use Python for trivial arithmetic or simple pick-and-place "
    "(math, numpy, itertools, collections, fractions, statistics only)."
)


def instructions(stage: str, tools_left: int) -> str:
    goal = {"opening": _OPENING, "check": _CHECK}[stage]
    tools = f" {_TOOLS} Calls left: {tools_left}. Zoom only if details are unclear." if tools_left else ""
    choices = "<tool:python> or <tool:zoom> or " if tools_left else ""
    choices += "<plan>" if stage == "opening" else "<fold>Completed: or <done/>"
    return f"{goal}{tools}\nThink briefly, then return ONE XML command. Begin with {choices}."


def operator_prompt(task: str) -> str:
    return ("You are a visual planning assistant. You can send exactly one XML command per message "
            "to a robot controller. No other text is understood.\n"
            "The three images in order are base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb.\n"
            f"Robot task: {task}")


_TAG = re.compile(r"<(tool:zoom|tool:python|plan|fold)>|<done\s*/>")
_FOLD = re.compile(r"Completed:\s*.+?\s*\|\s*Remaining/Error:\s*.+?\s*\|\s*Next:\s*.+", re.S)


def _box(body: str) -> dict | None:
    obj = json.loads(body.strip("`"))
    if not isinstance(obj, dict) or obj.get("camera") not in CAMERAS:
        return None
    xy = obj.get("bbox_2d")
    if isinstance(xy, list) and len(xy) == 4 and all(type(x) in (int, float) and math.isfinite(x) for x in xy):
        return dict(camera=obj["camera"], bbox_2d=xy)
    return None


def answer(text: str) -> str:
    """Only a visible answer may call tools or be carried to a motor session."""
    if "<think>" in text and "</think>" not in text:
        return ""
    return text.rsplit("</think>", 1)[-1].partition("<|im_end|>")[0].strip()


def parse(text: str) -> dict:
    """Recover commands in prose while measuring strict formatting independently."""
    reply = answer(text)
    tag = _TAG.search(reply)
    if not tag:
        return dict(kind="invalid", valid=False, strict_tag=False, value=None)
    if not tag[1]:
        return dict(kind="done", valid=True, strict_tag=reply == "<done/>", value=None)
    name = tag[1]
    kind = name.removeprefix("tool:")
    bad = dict(kind=kind, valid=False, strict_tag=False, value=None)
    end = f"</{name}>"
    body, closed, rest = reply[tag.end():].partition(end)
    body = body.strip()
    if not body or (not closed and (kind not in ("fold", "plan") or "<|im_end|>" not in text)):
        return bad
    strict = bool(closed and tag.start() == 0 and not rest.strip())
    if kind == "zoom":
        try:
            body = _box(body)
        except (ValueError, OverflowError, RecursionError):
            return bad
        if body is None:
            return bad
    if kind == "fold":
        strict = strict and bool(_FOLD.match(body))
    return dict(kind=kind, valid=True, strict_tag=strict, value=body)
