"""Protocol shared by the controller, stations and reporting code."""
from __future__ import annotations

import json
import os
from pathlib import Path

RUNTIME = Path(os.environ.get("ORA_RUNTIME", "/data1/workspace/gaoyuxuan2/ora-runtime"))
ROOT = RUNTIME / "lifelong-exp-roma"
REPO = Path(__file__).resolve().parents[3]
ABC = RUNTIME / "sim-v1/abc-rigor"
STATION = RUNTIME / "sim-v1/station/bin/python"
NATIVE = RUNTIME / "followup-05-rl-native/venv-native/bin/python"
PACKAGE = "research.lifelong_memory.exp_roma"
GPUS = (1, 3, 4, 5, 6)
LEARN = {"A2", "A3", "A4"}
MEMORY = {"A1", "A3", "A4"}
EXPLORATION = (.70, 20, .35, 25)
TASKS = {
    "T1": ("abc_crank", "load_plates_into_dish_rack"),
    "T2": ("abc_crank", "sweep_away_paper_scraps_from_table"),
    "T3": ("v1", "reasoning_pnp_a_mirror_image"),
    "T4": ("v1", "reasoning_pnp_d_knapsack"),
    "T5": ("v1", "reasoning_pnp_c_make_pairs"),
    "T6": ("v1", "reasoning_pnp_b_sort_by_shape"),
    "G1": ("abc_crank", "put_plastic_bottles_in_bin"),
    "G2": ("abc_crank", "pouring"),
    "U1": ("v1", "reasoning_pnp_a_half_turn"),
    "U2": ("v1", "reasoning_pnp_b_correct_misclassified"),
    "U3": ("v1", "reasoning_pnp_e_fix_sequence_error"),
    "U4": ("puzzles_v1", "reasoning_pnp_occluded_color_recall"),
}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def manifest(arm):
    """Two exploration draws per scene. Paired official policy seeds for evaluation."""
    def row(split, task, seed, draw=0, stream=0, ep=0):
        suite, name = TASKS[task]
        policy_seed = (100000 + 2 * seed + draw if split == "collect" else
                       0 if suite == "abc_crank" else 10000 + seed)
        return dict(arm=arm, split=split, stage=stage, task=task, name=name, suite=suite,
                    seed=seed, policy_seed=policy_seed, draw=draw, stream=stream, ep=ep)

    for stage in range(1, 7):
        if arm == "A0" and stage > 1:
            continue  # stationary reference, indexed by (task, seed) at every checkpoint
        if arm != "A0":
            base = 1000 + 40 * (stage - 1)
            for seed in range(base, base + 40):
                for draw in range(2):
                    yield row("collect", f"T{stage}", seed, draw)
        # Once for the frozen reference, otherwise only after the last task.
        evaluate_guard = arm == "A0" or stage == 6
        for task in list(TASKS)[:8 if evaluate_guard else 6]:
            for seed in range(2000, 2020):
                yield row("eval", task, seed)
    for task in list(TASKS)[8:]:
        for index in range(30):
            yield row("held", task, 3000 + index, stream=index // 10 + 1, ep=index % 10 + 1)


def episode_id(row):
    return f"{row['task']}-{row['seed']}-{row['draw']}"


def stage_dir(root, row):
    return root / row["arm"] / f"T{row['stage']}"


def result_file(root, row):
    parent = root / row["arm"] if row["split"] == "held" else stage_dir(root, row)
    return parent / row["split"] / (episode_id(row) + ".json")


def checkpoint(root, row):
    k = row["stage"] - int(row["split"] == "collect")
    return str(root / row["arm"] / f"T{k}/adapter.pt") if k and row["arm"] in LEARN else None
