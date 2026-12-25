"""Fixed Step 1 design; no retrieval, fitting, or closed-loop continuation."""
from __future__ import annotations

ARMS = tuple(f"P{i}" for i in range(6))
CUE = "In the current scene, I'll"
GENERIC = "Prior attempts worked best when checking hand alignment and stable contact before moving or releasing objects, inspecting the result of each step, and verifying completion before resting."
ORACLE = {
    "sort_nuts_and_bolts": "Prior attempts sometimes stopped with loose fasteners still unsorted. Sort every nut and bolt into its matching bin and verify the tabletop is completely clear before resting.",
    "multi_drawer_search": "Prior attempts sometimes missed targets by revisiting the same drawer or failing to pull handles cleanly. Open drawers systematically, close empty ones, and confirm each requested item.",
    "hang_mug_on_mug_rack": "Prior attempts often dropped mugs when withdrawing before the handle hooked the peg. Seat each handle firmly over a peg before releasing, and re-grasp any fallen mug.",
    "load_plates_into_dish_rack": "Prior attempts worked best when staging flat plates to the center pickup area, lifting one edge to grasp the rim, and seating each plate upright in an open rack slot.",
    "sweep_away_paper_scraps_from_table": "Prior attempts worked best when moving the disposal bin back first, aligning the dustpan lip flat beside each scrap, sweeping scraps cleanly inside, and emptying into the bin.",
}
TASKS = tuple(ORACLE)
SEEDS = range(2100, 2120)


def injection(task, arm, prompt):
    if task not in TASKS or arm not in ARMS:
        raise ValueError((task, arm))
    note = GENERIC if arm in ("P2", "P4") else ORACLE[task] if arm in ("P3", "P5") else ""
    prefix = CUE if arm == "P1" else note + "\n" if arm in ("P2", "P3") else ""
    suffix = "\nPrior note: " + note if arm in ("P4", "P5") else ""
    return dict(note=note, prefix=prefix, suffix=suffix, effective_prompt=prompt + suffix)


def token_audit(tok):
    """Count exact fixed literals; never silently pad or rewrite the user's text."""
    rows = []
    for task in TASKS:
        for arm in ARMS:
            row = dict(task_id=task, arm=arm, **injection(task, arm, ""))
            for field in ("note", "prefix", "suffix"):
                ids = tok.encode(row[field], add_special_tokens=False)
                if set(ids).intersection(tok.all_special_ids):
                    raise ValueError(f"Special token in {task}/{arm}/{field}")
                row[field + "_tokens"] = len(ids)
            row["note_in_28_36"] = not row["note"] or 28 <= row["note_tokens"] <= 36
            rows.append(row)
    return rows


def opening_metrics(trace, tok, stop_id):
    """V1 counts strip the whole opening, then partition at the first close tag.

    For a truncated opening V1 did not retain text: preserve the raw trace here,
    but keep its primary character/bbox statistics missing for comparability.
    """
    first = trace[0] if trace else {"kind": None, "ids": []}
    ids = [i for i in first["ids"][1:] if i != stop_id]
    raw = tok.decode(ids, skip_special_tokens=False).strip()
    before, tag, after = raw.partition("</think>")
    action = next((x["ids"] for x in trace if x["kind"] == "action"), [])
    measured = first["kind"] == "text"
    return dict(opening_kind=first["kind"], opening_think=raw,
                opening_new_before_close=before, opening_after_close=after,
                opening_clean=bool(measured and before.strip() and tag and len(action) == 5),
                immediate_close=bool(tag and not before.strip()),
                truncated=first["kind"] == "truncated", closed_think=bool(tag),
                chars_preclose=len(before) if measured else None,
                boxes_preclose=before.count("bbox_2d") if measured else None,
                raw_chars_preclose=len(before), raw_boxes_preclose=before.count("bbox_2d"),
                first_action=action, continued_ids=len(ids))
