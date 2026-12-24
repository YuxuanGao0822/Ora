"""One JSONL file per task and split. Only the controller commits cards."""
from __future__ import annotations

import json
from pathlib import Path


TIERS = {
    "set_up_chess_pieces_on_board": 1,
    "hang_mug_on_mug_rack": 1,
    "multi_drawer_search": 1,
    "sweep_away_paper_scraps_from_table": 2,
    "load_plates_into_dish_rack": 2,
    "sort_nuts_and_bolts": 2,
    "turn_mug_right_side_up": 3,
    "inhand_transfer_item_to_other_side": 3,
    "put_plastic_bottles_in_bin": 3,
}


def accepts(task_id, success):
    tier = TIERS[task_id]
    return tier == 2 or (tier == 1 and not success) or (tier == 3 and success)


class Bank:
    """Immutable during a query. A repeated commit cannot increase support."""

    def __init__(self, task_id, path):
        self.task_id = task_id
        self.path = Path(path)
        self.cards = []
        if self.path.exists():
            with self.path.open(encoding="utf-8") as stream:
                for line in stream:
                    self.add(json.loads(line))

    def add(self, card):
        if card["task_id"] != self.task_id:
            raise ValueError(f"Foreign task in bank for {self.task_id}")
        success = {"success": True, "failure": False}[card["outcome_type"]]
        if not accepts(self.task_id, success):
            return False
        if any(c["source_episode"] == card["source_episode"] for c in self.cards):
            return False
        self.cards.append(card)
        return True

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as stream:
            for card in self.cards:
                print(json.dumps(card, ensure_ascii=False, allow_nan=False), file=stream)
        tmp.replace(self.path)
