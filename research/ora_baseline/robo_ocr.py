"""Offline Ora adapters for RoboSpatial-Home (combined) and OCRBench (test).

Adapted from lmms_eval/tasks/{robo_spatial,ocrbench} in EvolvingLMMs-Lab/lmms-eval
at a6f96fe9069e1054e27ebfc2863d6589987220a6. Copyright 2025 LMMs-Lab.
Licensed under Apache-2.0 (see the repository LICENSE).
Uses Ora's point sanitizer. Decode masks in memory, with no shared temporary files.
"""

from __future__ import annotations

import io
import json
import re
from collections import Counter

import numpy as np
from PIL import Image
from robo_spatial_flex_utils import _sanitize_point_json

# Whitespace, including the four trailing spaces, is part of the pinned prompts.
_POINT = (
    "Your task is to identify specific points in the image based on the question. "
    "Respond with a brief explanation if needed, followed by a list of 2D point coordinates.\n\n"
    "    The points should be in JSON format and normalized to the range [0, 1000].\n\n"
    "    Do not include additional text after this line.\n    "
)
_BINARY = (
    "Your task is to answer the question above. Respond with a brief explanation if needed, "
    "followed by a yes or no answer in the last line of your response.\n\n"
    "    Format your final answer strictly as follows on the last line of your response:\n"
    "    Answer: yes or no\n\n"
    "    Do not include additional text after this line.\n    "
)
_SUFFIXES = (
    "Your answer should be formatted as a list of tuples, i.e. [(x1, y1), ...], "
    "where each tuple contains the x and y coordinates of a point satisfying the conditions above. "
    "The coordinates should be between 0 and 1, indicating the normalized pixel locations of the points.",
    "Answer yes or no.",
)
_FOLD_ASCII = {i: i - 0xFEE0 for i in range(0xFF01, 0xFF5F)} | {0x3000: 0x20}


def _image(value) -> Image.Image:
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict):
        value = value.get("bytes")
    if not isinstance(value, (bytes, memoryview, bytearray)):
        raise ValueError("Expected embedded image bytes in the benchmark parquet")
    with Image.open(io.BytesIO(value)) as image:
        return image.copy()


def prepare(task: str, doc: dict) -> tuple[str, list[Image.Image], int, str | list[str], str]:
    if task == "ocr":
        return doc["question"].strip(), [_image(doc["image"]).convert("RGB")], 128, doc["answer"], doc["question_type"]
    if task != "robo":
        raise ValueError(f"Unsupported task {task!r}")
    question = doc["question"]
    for suffix in _SUFFIXES:
        question = question.replace(suffix, "").strip()
    post = _POINT if doc["category"] == "context" else _BINARY
    # No generation_kwargs in robo_spatial_all_flex.yaml. The pinned OpenAI model defaults to 1024.
    return f"{question}\n{post}", [_image(doc["img"]).convert("RGB")], 1024, doc.get("answer", ""), doc["category"]


def _remove_think(text: str) -> str:
    for tag in ("think", "thought"):
        text = re.sub(rf"^.*?</{tag}>", "", text, flags=re.DOTALL)
    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip()


def _points(text: str) -> list:
    match = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(1).strip())
    except json.JSONDecodeError:
        return []
    return [item["point_2d"] for item in items]


def _score_robo(doc: dict, output: str) -> dict:
    # Ora's wrapper strips thought tags before sanitizing, then the upstream scorer strips them again.
    text = _remove_think(_sanitize_point_json(_remove_think(output)))
    gold = doc.get("answer", "").strip().lower()
    if gold in {"yes", "no"}:
        last = text.lower().split("\n")[-1]
        labels = [label for label in ("yes", "no") if label in last]
        pred = labels[0] if len(labels) == 1 else ""
        return {"prediction": pred, "correct": pred == gold}

    # Missing or corrupt masks are dataset errors. Fail the run rather than publishing a bogus rate.
    mask = np.asarray(_image(doc["mask"]))
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    h, w = mask.shape
    points = _points(text)
    hits = []
    for u, v in points:
        x, y = int(u / 1000 * w), int(v / 1000 * h)
        hits.append(0 <= x < w and 0 <= y < h and bool(mask[y, x] > 0))
    # Official any-point credit. Keep first-point credit separate for failure analysis.
    return {"prediction": points, "correct": any(hits), "first_point_correct": bool(hits and hits[0])}


def score(task: str, doc: dict, output: str) -> dict:
    if task == "robo":
        return _score_robo(doc, output)
    if task != "ocr":
        raise ValueError(f"Unsupported task {task!r}")

    def normalize(text: str) -> str:
        if doc["dataset"] == "HME100k":
            return text.strip().replace("\n", "").replace(" ", "")
        return text.translate(_FOLD_ASCII).lower().strip().replace("\n", " ")

    gold = doc["answer"]
    targets = [normalize(s) for s in (gold if isinstance(gold, list) else [gold])]
    pred = normalize(output.strip())
    return {
        "prediction": output.strip(),
        "correct": any(target in pred for target in targets),
        "exact_match": pred in targets,
        "dataset": doc["dataset"],
    }


def aggregate(task: str, records: list[dict]) -> dict:
    if task not in ("ocr", "robo") or not records:
        raise ValueError(f"Expected a nonempty OCRBench or RoboSpatial run, got {task!r} with {len(records)} rows")
    counts = Counter(r["category"] for r in records)
    hits = Counter(r["category"] for r in records if r["correct"])
    # Upstream OCRBench always divides the point total by 1000, even for a partial run.
    total = sum(hits.values())
    metrics = {
        "score": total / (1000 if task == "ocr" else len(records)),
        "sample_accuracy": total / len(records),
        "by_category": {key: hits[key] / n for key, n in sorted(counts.items())},
        "category_counts": dict(counts),
    }
    if task == "ocr":
        metrics["ocrbench_points"] = total
    else:
        metrics["overall"] = metrics["score"]
        metrics.update(metrics["by_category"])
    return metrics
