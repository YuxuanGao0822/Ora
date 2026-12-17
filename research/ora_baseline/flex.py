"""Use Ora's checked-out task definitions directly, without the LMMS runtime."""
import importlib
import re
from pathlib import Path
from statistics import mean

import yaml

TASKS = {"emb": "embspatial", "blink": "blink", "real": "realworldqa", "cv": "cv_bench"}
modules = {t: importlib.import_module(f"{name}_flex_utils") for t, name in TASKS.items()}


def settings(task):
    m = modules[task]
    name = "_blink_flex_template" if task == "blink" else TASKS[task] + "_flex"
    text = Path(m.__file__).with_name(name + ".yaml").read_text()
    config = yaml.safe_load(text.replace("!function ", ""))
    return config["lmms_eval_specific_kwargs"]["default"], config["generation_kwargs"]["max_new_tokens"]


options = {key: settings(key) for key in TASKS}


def prepare(task, doc):
    m = modules[task]
    args, budget = options[task]
    prompt = getattr(m, TASKS[task] + "_doc_to_text")(doc, args)
    images = getattr(m, TASKS[task] + "_doc_to_visual")(doc)
    if task == "real":
        category = "choice" if re.fullmatch(r"[A-D]", doc["answer"].strip()) else "other"
        gold = doc["answer"]
    elif task == "emb":
        category = doc["relation"]
        gold = "ABCD"[doc["answer"]]
    else:
        category = doc["task"] if task == "cv" else doc["sub_task"]
        gold = doc["answer"].strip("()")
    return prompt, images, budget, gold, category


def score(task, doc, output):
    m = modules[task]
    raw = m.process_results(doc, [output])
    if task == "real":
        return dict(prediction=m._extract_letter(output.strip()) or output.strip(),
                    correct=bool(raw["flex_match"]))
    entry = next(iter(raw.values()))
    return dict(prediction=m._extract_answer_letter(output), correct=entry["is_correct"],
                source=entry.get("source", entry.get("data_source")), original=entry)


def aggregate(task, records):
    if task == "real":
        return {"score": mean(r["correct"] for r in records)}
    m = modules[task]
    entries = [r["original"] for r in records]
    if task == "cv":
        assert {x["source"] for x in entries} == {"ADE20K", "COCO", "Omni3D"}
    result = {"score": getattr(m, TASKS[task] + "_aggregate_results")(entries)}
    if task == "emb":
        for src in m.DATA_SOURCES:
            result[src] = getattr(m, "embspatial_aggregate_" + src + "_accuracy")(entries)
    if task == "blink":
        groups = sorted({x["sub_task"] for x in entries})
        assert len(groups) == 14
        result["splits"] = {g: m.blink_aggregate_results([x for x in entries if x["sub_task"] == g]) for g in groups}
    return result
