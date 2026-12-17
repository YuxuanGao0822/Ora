"""MMMU validation and MMBench EN dev static for the Ora image baseline.

Adapted from https://github.com/EvolvingLMMs-Lab/lmms-eval at a6f96fe9069e1054e27ebfc2863d6589987220a6,
lmms_eval/tasks/{mmmu,mmbench,_task_utils} with the default OpenAI chat adapter.
Copyright 2025 LMMs-Lab. Licensed under Apache-2.0 (see the repository LICENSE).
Use the pinned mcq_extract.py on PYTHONPATH. Neither task uses a remote judge.
"""

import ast
import math
import random
import re
from collections import defaultdict

from PIL import Image

_LETTER = "Answer with the option's letter from the given choices directly."
_SHORT = "Answer the question using a single word or phrase."
_ROTATION = 1_000_000


def _missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def _rgb(image):
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        layer = image.convert("RGBA")
        white = Image.new("RGBA", layer.size, "white")
        return Image.alpha_composite(white, layer).convert("RGB")
    return image.convert("RGB")


def _options(doc):
    values = ast.literal_eval(doc["options"])
    return {chr(65 + i): value for i, value in enumerate(values)}


def prepare(task, doc):
    """Keep the original PIL mode for MMMU until its alpha channel is composited here."""
    question = doc["question"]
    if task == "mmbench":
        hint = doc["hint"]
        if not _missing(hint) and hint != "nan":
            question = f"{hint} {question}"
        lines = [f"{question} There are several options:"]
        for letter in "ABCDE":
            value = doc.get(letter)
            if value and not _missing(value) and value != "nan":
                lines.append(f"{letter}. {value}")
        prompt = "\n".join(lines).rstrip("\n") + "\n\n" + _LETTER
        return prompt, [doc["image"].convert("RGB")], 1024, doc["answer"], doc["category"]
    if task != "mmmu":
        raise ValueError(task)

    if doc["question_type"] == "multiple-choice":
        choices = "\n".join(f"{letter}. {text}" for letter, text in _options(doc).items())
        prompt = f"{question}\n{choices}\n\n{_LETTER}"
    else:
        prompt = f"{question}\n\n{_SHORT}"
    # LMMS selects distinct image columns in lexical order, even on repeated references.
    keys = sorted(set(re.findall(r"<image (\d+)>", prompt)))
    images = [_rgb(doc[f"image_{key}"]) for key in keys]
    prompt = re.sub(r"<image [1-7]>", "<image>", prompt)
    category = doc["id"].split("_", 1)[1].rsplit("_", 1)[0]
    return prompt, images, 128, doc["answer"], category


def content(prompt, images):
    """Build MMMU's interleaved user turn as in mmmu_doc_to_messages."""
    pieces = prompt.split("<image>")
    parts = []
    for i, image in enumerate(images):
        if i < len(pieces) - 1 and pieces[i].strip():
            parts.append({"type": "text", "text": pieces[i].strip()})
        parts.append({"type": "image", "image": image})
    parts.append({"type": "text", "text": pieces[-1].strip()})
    return parts


def _bench_prediction(text, doc):
    # The static evaluator tries the original MMBench letter and text heuristics first.
    tokens = set(text.split())
    if "Failed to obtain answer via API" not in text:
        bare = tokens.intersection("ABCDE")
        if len(bare) == 1 and not ("A" in bare and len(text.split()) > 3):
            return next(iter(bare))
        for form in ("{}.", "{},", "{}:", "{})", "{}).", "({})", "({}).", ":{}", ":{},", ":{}.", ":{})", ":{})."):
            matches = [letter for letter in "ABCDE" if form.format(letter) in tokens]
            if len(matches) == 1:
                return matches[0]
    choices = {key: doc[key] for key in "ABCD" if not _missing(doc.get(key))}
    matches = [key for key, value in choices.items() if str(value).lower() in text.lower()]
    if len(matches) == 1:
        return matches[0]

    from mcq_extract import extract_mcq_answer

    return extract_mcq_answer(text, choices=list(choices))


def _mmmu_letter(text, options):
    for punctuation in ",.!?;:'":
        text = text.strip(punctuation)
    text = f" {text} "
    # In the pinned parser, even period-separated candidates use the space-delimited tie break.
    for pattern, tie in (("({})", "({})"), ("{} ", " {} "), ("{}.", " {} ")):
        choices = [letter for letter in options if pattern.format(letter) in text]
        if choices:
            return max(choices, key=lambda letter: text.rfind(tie.format(letter)))
    if len(text.split()) > 5:
        lower = text.lower()
        matches = [key for key, value in options.items() if value.lower() in lower]
        if matches:
            return max(matches, key=lambda key: lower.rfind(options[key].lower()))
    return ""


def _normalize(text):
    text = text.strip().lower()
    try:
        return [round(float(text.replace(",", "")), 2)]
    except ValueError:
        return [" " + text, text + " "] if len(text) == 1 else [text]


def _open_candidates(text):
    text = text.strip().strip(".").lower()
    lines = re.split(r"\.\s(?=[A-Z])|\n", text)
    markers = ["could be ", "so ", "is ", "thus ", "therefore ", "final ", "answer ", "result "]
    selected = []
    for i, line in enumerate(lines):
        if i == len(lines) - 1:
            markers.append("=")
        tail = ""
        for marker in markers:
            if marker in line:
                part = line.rsplit(marker, 1)[-1].strip()
                if not tail or len(part) < len(tail):
                    tail = part
        if tail and tail not in (":", ",", ".", "!", "?", ";", "'"):
            selected.append(tail)

    selected = selected or [text]
    candidates = list(selected)
    for part in selected:
        candidates.extend(re.findall(r"-?\b\d{1,3}(?:,\d{3})+\b", part))
        candidates.extend(re.findall(r"-?\d+(?:\.\d+)?[eE][+-]?\d+", part))
        candidates.extend(re.findall(r"-?(?:\d+\.\d+|\.\d+|\d+\b)(?![eE][+-]?\d+)(?![,\d])", part))
    return list(dict.fromkeys(value for candidate in candidates for value in _normalize(candidate)))


def _matches(letter, gold):
    return letter in gold if isinstance(gold, list) else letter == gold


def score(task, doc, output):
    gold = doc["answer"]
    if task == "mmbench":
        prediction = _bench_prediction(output.strip(), doc)
        return {
            "prediction": prediction,
            "correct": prediction == gold,
            "mmbench_index": int(doc["index"]),
            "l2_category": doc["L2-category"],
        }
    if task != "mmmu":
        raise ValueError(task)

    meta = {"mmmu_id": doc["id"], "question_type": doc["question_type"]}
    if doc["question_type"] == "multiple-choice":
        options = _options(doc)
        prediction = _mmmu_letter(output, options)
        if not prediction:
            # Keep unusable outputs visible. Replay the reference guess after merging shards.
            meta["random_fallback"] = "".join(options)
        return {**meta, "prediction": prediction, "correct": _matches(prediction, gold)}

    answers = gold if isinstance(gold, list) else [gold]
    normalized = [value for answer in answers for value in _normalize(answer)]
    predictions = _open_candidates(output)
    correct = any(
        any(isinstance(answer, str) and answer in pred for answer in normalized)
        if isinstance(pred, str)
        else pred in normalized
        for pred in predictions
    )
    # Avoid non-finite JSON numbers even if an open answer is literally "NaN" or "inf".
    logged = [str(p) if isinstance(p, float) and not math.isfinite(p) else p for p in predictions]
    return {**meta, "prediction": logged, "correct": correct}


def _by_key(rows, key):
    groups = defaultdict(list)
    for row, hit in rows:
        label = row[key]
        if not _missing(label):
            groups[label].append(hit)
    return {label: sum(hits) / len(hits) for label, hits in groups.items()}


def aggregate(task, records):
    """Pass all shards in dataset order. Scores are fractions, including MMBench."""
    if task == "mmbench":
        # Score a base item only when every rotation of its choices is correct.
        by_index = {row["mmbench_index"]: row for row in records}
        if len(by_index) != len(records):
            raise ValueError("Duplicate MMBench index")
        groups = defaultdict(list)
        for idx, row in by_index.items():
            groups[idx % _ROTATION].append(row["correct"])
        rows = [(by_index[idx], all(hits)) for idx, hits in groups.items() if idx in by_index]
        hits = sum(hit for _, hit in rows)
        return {
            "score": hits / len(rows) if rows else 0.0,
            "groups": len(rows),
            "groups_correct": hits,
            "groups_without_base": len(groups) - len(rows),
            "category_acc": _by_key(rows, "category"),
            "l2_category_acc": _by_key(rows, "l2_category"),
        }
    if task != "mmmu":
        raise ValueError(task)

    rng = random.Random(42)
    guesses = {}
    rows = []
    for row in records:
        hit = row["correct"]
        if row.get("random_fallback"):
            letter = rng.choice(row["random_fallback"])
            guesses[row["mmmu_id"]] = letter
            hit = _matches(letter, row["gold"])
        rows.append((row, hit))
    n = len(rows)
    return {
        "score": round(sum(hit for _, hit in rows) / n, 5) if n else 0.0,
        "without_guessing": sum(row["correct"] for row in records) / n if n else 0.0,
        "fallback_count": len(guesses),
        "fallback_guesses": guesses,
        "category_acc": _by_key(rows, "category"),
        "type_acc": _by_key(rows, "question_type"),
    }
