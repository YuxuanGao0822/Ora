"""ERQA test split with the pinned lmms-eval multiple-choice extraction."""
from statistics import mean

from mcq_extract import extract_mcq_answer


def prepare(task, doc):
    return doc["question"], doc["images"], 1024, doc["answer"], doc["question_type"]


def score(task, doc, output):
    prediction = extract_mcq_answer(output, choices=list("ABCD"))
    return dict(prediction=prediction, correct=prediction == doc["answer"])


def aggregate(task, records):
    return {"score": mean(r["correct"] for r in records)}
