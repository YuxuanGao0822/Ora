"""Replay the locked inputs and score saved answers, keeping the original runs intact."""
import argparse
import collections
import json
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import run
import report


def measure_rotations(groups):
    # Compare selected option *contents*, not the letters. Exclude ambiguous mappings.
    totals = collections.Counter()
    cases = collections.defaultdict(list)
    for gid, variants in groups.items():
        options = [choices for choices, row in variants]
        canonical = sorted(options[0].values())
        gold = [opt.get(r["gold"]) for opt, r in variants]
        if (len(set(canonical)) != len(canonical) or len(set(gold)) != 1 or None in gold
                or any(sorted(opt.values()) != canonical for opt in options)):
            totals["ambiguous"] += 1
            continue
        values = [opt.get(r["prediction"]) for opt, r in variants]
        if None in values:
            totals["unparsed"] += 1
            continue
        totals["comparable_groups"] += 1
        labels = {row["prediction"] for _, row in variants}
        if len(set(values)) == 1:
            key = "same_correct" if values[0] == gold[0] else "same_incorrect"
        else:
            key = "changed_selection"
            totals["same_letter_different_choices"] += int(len(labels) == 1)
        totals[key] += 1
        if len(cases[key]) < 5:
            cases[key].append(gid)
    return {"counts": dict(totals), "example_base_indices": dict(cases)}


def replay(task, item, out):
    source = Path(item["result_dir"])
    original = source / "predictions.jsonl"
    assert item["status"] == "verified" and run.sha(original) == item["prediction_sha256"]
    adapter = run.adapter(task)
    changed, parsed, rotated, updated = [], [], collections.defaultdict(list), []
    prompt_checks = 0
    target = out / task
    target.mkdir()
    predictions = target / "predictions.jsonl"
    with original.open() as old, predictions.open("x") as stream:
        for (i, doc, shard), line in zip(run.docs(task), old, strict=True):
            rec = json.loads(line)
            prompt, images, budget, gold, category = adapter.prepare(task, doc)
            assert i == rec["i"] and gold == rec["gold"] and len(images) == rec["n_images"]
            assert category == rec["category"]
            if "prompt" in rec:
                assert rec["prompt"] == prompt and rec["max_new_tokens"] == budget and rec["shard"] == shard
                prompt_checks += 1
            assert rec["n_out"] <= budget
            scored = adapter.score(task, doc, rec["output"].strip())
            if rec["correct"] != scored["correct"]:
                changed.append(i)
            if rec.get("prediction") != scored["prediction"]:
                parsed.append(i)
            rec.pop("random_fallback", None)
            rec.update(scored)
            rec.update(task=task, prompt=prompt, shard=shard, max_new_tokens=budget)
            if task == "mmbench":
                choices = {k: doc[k] for k in "ABCD" if doc.get(k) and doc[k] != "nan"}
                rotated[int(doc["index"]) % 1_000_000].append((choices, rec))
            updated.append(rec)
            stream.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
    assert len(updated) == item["expected"]
    metrics = adapter.aggregate(task, updated)
    stats, _ = report.read(source / "result.json")
    protocol = source / "protocol.json"
    if protocol.exists():
        metadata, _ = report.read(protocol)
    else:
        assert task == "erqa" and stats["revision"] == report.PROTOCOL["model_revision"]
        assert stats["data_revision"] == run.fetch.sources[task]["revision"]
        metadata = dict(report.PROTOCOL, task=task, revision=stats["code"], dataset=run.fetch.sources[task],
                        code_sha256={"mcq_extract.py": run.sha("bin/mcq_extract.py")})
        metadata["legacy_input"] = "Reconstructed ERQA prompts. Original per-row logs omit prompt text."
    audit = dict(input_sha256=item["prediction_sha256"], original_score=item["score"],
                 score=metrics["score"], prompt_checks=prompt_checks, changed_ids=changed,
                 changed_parsed_ids=parsed, grader_sha256=run.sha(adapter.__file__),
                 rescore_sha256=run.sha(__file__))
    if task == "mmbench":
        audit["rotations"] = measure_rotations(rotated)
    metadata["rescore"] = audit
    stats.update(task=task, metrics=metrics, prediction_sha256=run.sha(predictions))
    run.write_new(target / "protocol.json", metadata)
    run.write_new(target / "result.json", stats)
    print(task, "rows", len(updated), "prior", item["score"], "new", metrics["score"],
          "changed", len(changed), "parsed", len(parsed), flush=True)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New results root")
    parser.add_argument("tasks", nargs="*", help="Default to all nine datasets")
    args = parser.parse_args()
    os.umask(0o077)
    assert __debug__ and sys.platform == "linux" and os.geteuid() != 0
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    current = report.collect()["tasks"]
    tasks = args.tasks or list(current)
    for name in tasks:
        if current[name]["status"] != "verified":
            raise SystemExit(f"Not ready for replay: {name}")
    args.out.mkdir(parents=True, exist_ok=False)
    results = {name: replay(name, current[name], args.out) for name in tasks}
    run.write_new(args.out / "audit.json", results)
