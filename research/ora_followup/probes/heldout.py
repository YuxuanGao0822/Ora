"""Single-pass paired check, no updates, run via run_card.py 6 after review-full."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

root = Path.cwd()
base = root / "followup-01/spatial-sft"
out = root / "followup-02-probes/heldout"
assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "6"
assert (base.parent / "review-full/diagnosis.json").is_file()
assert Path(sys.prefix).resolve() == (root / "envs/ora-bf16").resolve()
sys.path.insert(0, str(base))
data = base / "data1"
adapter = base / "pilot/adapter.safetensors"
cfg = json.loads((base / "pilot/config.json").read_bytes())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert sha(adapter) == "5b4a455e6970354a55110e6b7d6d8a6385ce28977a8d2584cefc9a6407a51014"
assert sha(data / "train.jsonl") == cfg["manifest_sha"]
assert sha(data / "valid.jsonl") == "7b62cc6eedb5de24a8d35c3cc398092aeeeb8d479870d2d775b42c2ceeb02fa2"
def read(name):
    with (data / f"{name}.jsonl").open() as f:
        return [json.loads(line) for line in f]

train, valid = read("train"), read("valid")
assert len(train) == 384 and len(valid) == 120
for field in ("seed", "sha"):
    assert len({r[field] for r in train + valid}) == 504
for r in valid:
    assert r["split"] == "valid" and r["label"] in ("A","B")
    assert r["answer"] == r["options"]["AB".index(r["label"])]
    assert sha(data / r["image"]) == r["sha"]
out.mkdir(exist_ok=False)
start = time.monotonic()
from ora_visual import e, t, model, attach, encode, save, identity, peak
from PIL import Image
from safetensors.torch import load_file

assert identity["model_revision"] == cfg["model_revision"] == "88b958391af7f29bcbbd166727d104d45391b713"
save(out / "protocol.json", dict(revision=identity, commit=os.environ["PROBE_SHA"],
    training=cfg["manifest_sha"], validation=sha(data/"valid.jsonl"), adapter=sha(adapter),
    prompt=cfg["prompt_format"], decoding="greedy 12 tokens, exact stripped A/B. Other counts as wrong."))
rows = [dict(seed=r["seed"], task=r["task"], label=r["label"], image_sha=r["sha"]) for r in valid]
with t.no_grad(), (out / "predictions.jsonl").open("x", buffering=1) as f:
    for arm in ("base", "lora"):
        if arm == "lora":
            state = load_file(str(adapter))
            params = attach()
            assert state.keys() == params.keys() and len(params) == 32
            for k, p in params.items():
                assert p.shape == state[k].shape and p.dtype == state[k].dtype
                p.copy_(state[k])
            model.requires_grad_(False)
            assert not model.training
        for i, (r, row) in enumerate(zip(valid, rows, strict=True)):
            prompt = cfg["prompt_format"].format(question=r["question"], a=r["options"][0], b=r["options"][1])
            with Image.open(data / r["image"]) as image:
                result = e.run(encode(prompt, [image.convert("RGB")]), 12)
            row[arm] = result["output"].strip()
            print(json.dumps(dict(row, arm=arm, result=result)), file=f)
            if (i+1) % 20 == 0:
                print(arm, i+1, time.monotonic()-start)

def scores(items):
    pairs = [(x["base"] == x["label"], x["lora"] == x["label"]) for x in items]
    return dict(n=len(items), base=sum(b for b,l in pairs), lora=sum(l for b,l in pairs),
        gains=pairs.count((False, True)), losses=pairs.count((True, False)),
        invalid={a:sum(x[a] not in ("A", "B") for x in items) for a in ("base","lora")})

totals = {k:scores([x for x in rows if x["task"] == k]) for k in sorted({x["task"] for x in rows})}
totals["all"] = scores(rows)
save(out / "summary.json", dict(scores=totals, rows=rows, peak=peak(), elapsed=time.monotonic()-start))
print("HELDOUT_COMPLETE", totals)
