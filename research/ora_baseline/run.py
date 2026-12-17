"""Single-GPU Ora BF16 evaluation. Run in a dedicated runtime with launch.py."""
import collections
import fcntl
import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

import pyarrow.parquet as pq
from PIL import Image, ImageOps

here = Path(__file__).resolve().parent
repo = Path(os.environ.get("ORA_REPO") or here.parents[1]).resolve(strict=True)
os.environ["ORA_REPO"] = str(repo)
output = Path(os.environ.get("ORA_RESULTS", "results/lmms-v1"))
sys.path[:0] = [str(here), str(repo), str(repo / "scripts/eval/lmms-tasks")]
import fetch

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def adapter(task):
    if task in {"erqa", "mmbench"}:
        assert sha("bin/mcq_extract.py") == "c38447cf7927bc9e9498692a544d98bf50a3cdd4c7d09adca5793eb748a9739d"
        if "mcq_extract" not in sys.modules:
            spec = importlib.util.spec_from_file_location("mcq_extract", "bin/mcq_extract.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules["mcq_extract"] = module
    if task == "erqa":
        return importlib.import_module("erqa")
    name = "mm" if task in {"mmmu", "mmbench"} else "robo_ocr" if task in {"robo", "ocr"} else "flex"
    return importlib.import_module(name)


def docs(task):
    ds = fetch.sources[task]
    paths = [fetch.path(task, i) for i in range(len(ds["files"]))]
    n = sum(fetch.verify(f, shard) for f, shard in zip(paths, ds["files"], strict=True))
    assert n == ds["rows"]
    idx = 0
    for path, shard in zip(paths, ds["files"], strict=True):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, use_threads=False):
            for doc in batch.to_pylist():
                if task == "erqa":
                    doc["images"] = [ImageOps.exif_transpose(Image.open(io.BytesIO(img["bytes"]))).convert("RGB")
                                     for img in doc["images"] if img is not None]
                for key, img in list(doc.items()):
                    if (key in ("image", "img") or key.startswith("image_")) and isinstance(img, dict) and img.get("bytes"):
                        with Image.open(io.BytesIO(img["bytes"])) as image:
                            pil = ImageOps.exif_transpose(image)
                            doc[key] = pil.copy() if task == "mmmu" else pil.convert("RGB")
                yield idx, doc, shard["file"]
                idx += 1
    assert idx == n


def encode(parts, budget):
    obs = e.BaseObservation(kind="vlm", messages=[dict(role="user", content=parts)],
                            metadata={"enable_thinking": True})
    p = e.build_text_prefix(obs, processor=e.proc, spatial_merge_size=e.ip.merge_size,
        image_token_id=e.config["image_token_id"], video_token_id=e.config["video_token_id"],
        max_token_len=16384, max_position_embeddings=e.config["text_config"]["max_position_embeddings"],
        special_token_ids=e.special, vision_boundary_token_ids=e.boundary, chat_template=e.template,
        eviction=e.cfg["eviction"], generation_enable_thinking=False)
    x = {k: p[k].reshape(1, -1) for k in ("input_ids", "attention_mask", "mm_token_type_ids")}
    if p.get("pixel_values") is not None:
        x["image_grid_thw"] = p["image_grid_thw"]
        x["pixel_values"] = p["pixel_values"]
        assert x["pixel_values"].dtype == e.torch.uint8
        assert len(x["image_grid_thw"]) == sum(c["type"] == "image" for c in parts)
        assert int((x["mm_token_type_ids"] == 1).sum()) == int(x["image_grid_thw"].prod(dim=1).sum()) // e.ip.merge_size**2
    assert x["input_ids"].numel() + budget <= 16384 and budget <= 4096
    e.checkrope(x, p["position_ids"].reshape(3, 1, -1))
    return x


def parts_for(task, m, prompt, imgs):
    if task == "mmmu":
        return m.content(prompt, imgs)
    return [dict(type="image", image=im) for im in imgs] + [dict(type="text", text=prompt)]


def regression():
    expected = {0: (178, "D"), 167: (10132, "B")}
    if e.cap < 22:
        del expected[167]  # 16-image prefill alone exceeds the small-device budget.
    for i, row, _ in docs("erqa"):
        if i not in expected:
            continue
        x = encode(parts_for("erqa", None, row["question"], row["images"]), 1024)
        r = e.run(x, 1024)
        assert (x["input_ids"].numel(), r["output"]) == expected[i]
        print("ERQA regression OK", i, len(row["images"]), "images", "cap GiB", e.cap, flush=True)
        if i == max(expected):
            break


def write_new(file, item):
    encoded = json.dumps(item, ensure_ascii=False, allow_nan=False, indent=2)
    with file.open("x") as stream:
        stream.write(encoded + "\n")


def evaluate(task):
    m = adapter(task)
    dest = output / task
    dest.mkdir(exist_ok=True)
    lock = (dest / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Already in progress", task, flush=True)
        return
    result = dest / "result.json"
    if result.exists():
        print("Already complete", task)
        return
    ds = fetch.sources[task]
    identity = dict(task=task, dataset=ds, revision=commit, model="Amazon-FAR/Ora-BF16",
        model_revision="88b958391af7f29bcbbd166727d104d45391b713", backend="Transformers BF16 SDPA",
        torch=str(e.torch.__version__), transformers=importlib.import_module("transformers").__version__,
        lmms_reference="a6f96fe9069e1054e27ebfc2863d6589987220a6", thinking=False, seed=42,
        batch_size=1, sampling=False, code_sha256={p.name: sha(p) for p in map(Path, (
            __file__, m.__file__, e.__file__, fetch.__file__, "bin/mcq_extract.py"))})
    meta = dest / "protocol.json"
    if meta.exists():
        assert json.loads(meta.read_text()) == identity
    else:
        write_new(meta, identity)
    file = dest / "predictions.jsonl"
    records = [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []
    assert all(v["i"] == i and v["task"] == task for i, v in enumerate(records))
    start = time.time()
    first = len(records)
    print("begin", time.strftime("%F %T"), task, first, ds["rows"], flush=True)
    e.torch.cuda.reset_peak_memory_stats()
    with file.open("a" if file.exists() else "x", buffering=1) as out:
        for i, doc, shard in docs(task):
            if i < first:
                continue
            if e.free() < e.reserve:
                raise SystemExit("Low GPU headroom. Resume later.")
            tick = time.perf_counter()
            prompt, images, budget, gold, category = m.prepare(task, doc)
            x = encode(parts_for(task, m, prompt, images), budget)
            res = e.run(x, budget)
            # ConfigurableTask.process_results strips responses before invoking a task.
            res.update(m.score(task, doc, res["output"].strip()))
            res.update(i=i, task=task, shard=shard, qid=next((doc[k] for k in ("question_id", "idx", "index", "id") if k in doc), i),
                prompt=prompt, gold=gold, category=category, max_new_tokens=budget, n_images=len(images),
                n_in=x["input_ids"].numel(), vision_tokens=int((x["mm_token_type_ids"] == 1).sum()),
                elapsed_s=round(time.perf_counter() - tick, 6), gpu=e.GPU, cap_gib=e.cap,
                time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), free_gib=round(e.free(), 3),
                peak_allocated=round(e.torch.cuda.max_memory_allocated()/e.GB, 4),
                peak_reserved=round(e.torch.cuda.max_memory_reserved()/e.GB, 4))
            assert len(records) == i
            out.write(json.dumps(res, ensure_ascii=False, allow_nan=False) + "\n")
            records.append(res)
            del x, images
            if i == first or i % 50 == 49:
                os.fsync(out.fileno())
                print(time.strftime("%T"), task, i+1, "hits", sum(r["correct"] for r in records),
                      "seconds", round(time.time()-start, 1), "free", res["free_gib"], flush=True)
    assert len(records) == ds["rows"]
    metrics = m.aggregate(task, records)
    stats = dict(task=task, count=len(records), metrics=metrics, prediction_sha256=sha(file),
        first_timestamp=records[0]["time"], last_timestamp=records[-1]["time"],
        gpus=sorted(set(r["gpu"] for r in records)), stops=dict(collections.Counter(r["finish"] for r in records)),
        max_alloc_gib=max(r["peak_allocated"] for r in records),
        max_reserved_gib=max(r["peak_reserved"] for r in records),
        min_free_gib=min(r["free_gib"] for r in records), model_load_s=e.load_s,
        median_s=statistics.median(r["elapsed_s"] for r in records),
        sample_total_s=sum(r["elapsed_s"] for r in records),
        wall_s=time.time()-start if not first else None)
    write_new(result, stats)
    print("complete", task, stats, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    assert __debug__ and sys.platform == "linux" and os.geteuid() != 0 and len(sys.argv) > 1
    assert Path(sys.prefix).resolve() == Path("envs/ora-bf16").resolve()
    output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "-C", repo, "diff", "--quiet", "a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da",
                    "--", "ora", "scripts/eval", "envs/lmms-eval"], check=True)
    import engine as e
    regression()
    failed = []
    for key in sys.argv[1:]:
        if key not in fetch.sources:
            raise ValueError(key)
        try:
            evaluate(key)
        except e.torch.cuda.OutOfMemoryError:
            raise
        except Exception:
            traceback.print_exc()
            failed.append(key)
    if failed:
        raise SystemExit(f"Failed tasks {failed}")
