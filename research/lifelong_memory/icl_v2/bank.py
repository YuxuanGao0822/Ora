"""Persistent JSONL Experience Bank with tier filtering and Support-only feature centering."""
from __future__ import annotations

from base64 import b64decode
import json
from pathlib import Path

import numpy as np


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


def accepts(task_id: str, success: bool) -> bool:
    tier = TIERS[task_id]
    return tier == 2 or (tier == 1 and not success) or (tier == 3 and success)


def unpack_vec(encoded: str) -> np.ndarray:
    x = np.frombuffer(b64decode(encoded), dtype="<f2").astype(np.float32)
    norm = float(np.linalg.norm(x))
    return x / norm if norm > 1e-12 else x


class ExperienceBank:
    """Task-scoped persistent bank of concrete Action-Outcome Experience Records."""

    def __init__(self, task_id: str, path: Path | str):
        self.task_id = task_id
        self.path = Path(path)
        self.cards: list[dict] = []
        if self.path.exists():
            with self.path.open(encoding="utf-8") as stream:
                for line in stream:
                    line = line.strip()
                    if line:
                        self.add(json.loads(line))

    def add(self, card: dict) -> bool:
        if card["task_id"] != self.task_id:
            raise ValueError(f"Foreign task {card['task_id']} for bank {self.task_id}")
        success = {"success": True, "failure": False}[card["outcome_type"]]
        if not accepts(self.task_id, success):
            return False
        if any(c["source_episode"] == card["source_episode"] for c in self.cards):
            return False
        self.cards.append(card)
        return True

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as stream:
            for card in self.cards:
                stream.write(json.dumps(card, ensure_ascii=False, allow_nan=False) + "\n")
        tmp.replace(self.path)

    def has_diverse_instructions(self) -> bool:
        prompts = {str(c.get("task", "")).strip().lower() for c in self.cards}
        return len(prompts) > 1

    def vis_matrix(self) -> np.ndarray:
        if not self.cards:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([unpack_vec(c["key"]["k_vis_grid"]) for c in self.cards], axis=0)

    def task_matrix(self) -> np.ndarray:
        if not self.cards:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([unpack_vec(c["key"]["k_task"]) for c in self.cards], axis=0)
