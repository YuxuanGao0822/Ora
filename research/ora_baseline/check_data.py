"""Validate all input shards and task functions on the server without using a GPU."""
import json
import os
from collections import Counter
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run

assert __debug__ and sys.platform == "linux" and os.geteuid() != 0
assert not os.environ["CUDA_VISIBLE_DEVICES"]
print("endpoint", run.fetch.endpoint)
for task in ("erqa", "mmbench", "mmmu", "robo", "ocr", "blink", "cv", "emb", "real"):
    m = run.adapter(task)
    stats = Counter()
    rows = []
    begin = time.time()
    for i, doc, shard in run.docs(task):
        prompt, imgs, budget, gold, cat = m.prepare(task, doc)
        parts = run.parts_for(task, m, prompt, imgs)
        assert len(imgs) == sum(c["type"] == "image" for c in parts) and 0 < len(imgs) <= 16
        assert prompt and 0 < budget <= 4096
        assert all(img.mode == "RGB" for img in imgs)
        stats[len(imgs)] += 1
        row = dict(i=i, category=cat, gold=gold, output="", **m.score(task, doc, ""))
        json.dumps(row, allow_nan=False)
        rows.append(row)
    result = m.aggregate(task, rows)
    assert len(rows) == run.fetch.sources[task]["rows"]
    if task == "mmbench":
        assert not result["groups_without_base"]
    json.dumps(result, allow_nan=False)
    print("validated", task, len(rows), dict(stats), "seconds", round(time.time()-begin, 1))
print("done")
