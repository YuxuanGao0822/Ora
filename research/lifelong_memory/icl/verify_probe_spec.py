"""Fixed Step 3A prompts and strict final-answer parsing; CPU-only utilities."""
import re

MEMORIES = {
    "hang_mug_on_mug_rack": "Failure memory: prior runs often declared done while a mug was still resting on the table or had slipped off a rack peg. Check the table and every peg carefully before deciding.",
    "load_plates_into_dish_rack": "Failure memory: prior runs often declared done while a plate remained flat on the table or tipped over inside the rack after withdrawal. Check that every plate stands upright unsupported in the rack.",
    "sort_nuts_and_bolts": "Failure memory: prior runs often declared done with loose nuts or bolts still left on the tabletop or placed in the wrong bin. Scan the whole tabletop and both bins carefully.",
    "sweep_away_paper_scraps_from_table": "Failure memory: prior runs often left one or more paper scraps on the table or inside the dustpan instead of inside the disposal bin. Check the table and dustpan carefully.",
    "multi_drawer_search": "Failure memory: prior runs often stopped before placing all requested target items cleanly into the destination or left a searched item unretrieved. Check whether the requested item is in the target location.",
    "set_up_chess_pieces_on_board": "Failure memory: prior runs often left chess pieces off the board, knocked over, or on wrong squares. Check whether all pieces are upright in their required starting positions.",
    "turn_mug_right_side_up": "Failure memory: prior runs sometimes left a mug upside down or lying on its side. Check the orientation of every mug on the table.",
    "inhand_transfer_item_to_other_side": "Failure memory: prior runs sometimes dropped the object or left it on the wrong side of the workspace. Check that the object rests stably on the target side.",
    "put_plastic_bottles_in_bin": "Failure memory: prior runs sometimes left a bottle on the table outside the bin or knocked over beside it. Check that every bottle is inside the bin.",
}
TASKS = tuple(sorted(MEMORIES))
FOCUS = tuple(list(MEMORIES)[:4])
ARMS = ("V0", "V1", "V2")
SEEDS = tuple(range(1000, 1020))
QUESTION = ("Inspect the current three camera views. Is the task fully completed in these images? "
            "Base your decision only on the visible scene and the task instruction. "
            "Begin your final answer with exactly VERDICT: COMPLETE or VERDICT: INCOMPLETE, "
            "followed by one short sentence giving visual evidence or the unmet requirement.")


def request(task, arm, instruction):
    if task not in TASKS or arm not in ARMS or not instruction.strip():
        raise ValueError("Invalid task, arm or instruction")
    return f"Task instruction: {instruction}\n{QUESTION}" + ("\n" + MEMORIES[task] if arm == "V2" else "")


def parse(raw, thinking, kind="text"):
    """Never search a thought for a verdict or salvage a truncated generation."""
    final = raw.strip()
    if thinking:
        if final.count("</think>") != 1:
            return None, "missing_or_repeated_think_close", ""
        final = final.split("</think>", 1)[1].strip()
    elif "<think>" in final or "</think>" in final:
        return None, "unexpected_think", final
    if kind != "text":
        return None, "truncated_or_nontext", final
    match = re.match(r"\AVERDICT: (COMPLETE|INCOMPLETE)(?=$|\s|[.,:;!])", final)
    if not match:
        return None, "invalid_prefix", final
    if len(re.findall(r"VERDICT: (?:COMPLETE|INCOMPLETE)\b", final)) != 1:
        return None, "multiple_verdicts", final
    return match[1], None, final
