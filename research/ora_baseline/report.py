"""Read-only snapshot of Ora's nine BF16 image evaluations, from the runtime root.

Run with Python 3.12. With --out NEW_DIR write report.md and metrics.json.
Only completed, verified tasks enter the analysis. All scores except *_pct and
*_pp are fractions. No model imports, network requests or dataset reads.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REFERENCE = "https://ora-omni.github.io/#evaluation"
GUIDE = "https://github.com/amazon-far/Ora/blob/main/docs/workflows/evaluations.md#lmms-image-benchmarks"
TASKS = {
    "erqa": ("ERQA", 400, 43.8),
    "robo": ("RoboSpatial", 350, 41.7),
    "emb": ("EmbSpatial-Bench", 3640, 74.1),
    "blink": ("BLINK", 1901, 62.0),
    "cv": ("CV-Bench", 2638, 85.9),
    "real": ("RealWorldQA", 765, 69.7),
    "mmmu": ("MMMU val", 900, 51.9),
    "mmbench": ("MMBench EN dev static", 4329, 81.5),
    "ocr": ("OCRBench", 1000, 79.0),
}
ERQA_SHA = "5923760e37a056ebfde7ac74f91ce9c0d77926cd929b9e051ca8cad337b84fc1"
ORA_REFERENCE = "a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da"
PROTOCOL = {
    "model": "Amazon-FAR/Ora-BF16",
    "model_revision": "88b958391af7f29bcbbd166727d104d45391b713",
    "backend": "Transformers BF16 SDPA",
    "lmms_reference": "a6f96fe9069e1054e27ebfc2863d6589987220a6",
    "thinking": False, "sampling": False, "batch_size": 1, "seed": 42,
}
LABELS = {"waiting": "待运行", "partial": "未完成", "verified": "已核验", "invalid": "核验失败"}


def require(condition, why):
    if not condition:
        raise ValueError(why)


def read(path):
    require(not path.is_symlink(), "结果文件为符号链接")
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def snapshot(file, task, finished):
    """Read at most the bytes present at open. An unfinished last line is never a prediction."""
    rows = []
    digest = hashlib.sha256()
    require(not file.is_symlink(), "预测文件为符号链接")
    with file.open("rb") as stream:
        budget = file.stat().st_size
        while budget:
            line = stream.readline(budget)
            if not line or not line.endswith(b"\n"):
                require(not finished, "末行缺失或未写完")
                break
            budget -= len(line)
            digest.update(line)
            row = json.loads(line)
            i = len(rows)
            require(type(row["i"]) is int and row["i"] == i, f"行号重复或乱序，预期 i={i}")
            require(task == "erqa" or row["task"] == task, f"任务不符，i={i}")
            rows.append(row)
    return rows, digest.hexdigest()


def summary(rows):
    misses = [r for r in rows if not r["hit"]]
    ids = [{"i": r["i"], "qid": r["qid"]} for r in misses[:3]]
    size = len(rows)
    return {"count": size, "errors": len(misses), "accuracy": (size - len(misses)) / size, "examples": ids}


def groups(rows, key):
    bins = defaultdict(list)
    for row in rows:
        bins[str(row.get(key) or "未标注")].append(row)
    return {name: summary(items) for name, items in sorted(bins.items())}


def error_kind(task, row):
    if not row["output"].strip():
        return "空输出"
    if row["finish"] in {"length", "max_tokens", "token_limit", "max_new_tokens"}:
        return "达到生成长度上限"
    if row.get("random_fallback"):
        return "选项未解析且回退未命中"
    if "first_point_correct" in row:
        return "坐标未命中掩码" if row["prediction"] else "未解析出坐标"
    if not row["prediction"]:
        return "未解析出答案"
    if task == "ocr":
        return "未匹配参考文本"
    if task == "robo":
        return "是非判断不符"
    if ((task == "mmmu" and row["question_type"] != "multiple-choice")
            or (task == "real" and row["category"] != "choice")):
        return "开放答案未匹配"
    return "选项与标注不符"


def rotations(rows, metrics):
    """Group MMBench permutations. Keep the first failing row as the example for a failed group."""
    index = {r["mmbench_index"]: r for r in rows}
    require(len(index) == len(rows), "MMBench 索引重复")
    by_base = defaultdict(list)
    for idx in sorted(index):
        by_base[idx % 1_000_000].append(index[idx])
    units = []
    mixed = base_only = 0
    for key, variants in by_base.items():
        require(key in index, "MMBench 缺少原始选项顺序")
        first = index[key]
        missed = next((r for r in variants if not r["hit"]), None)
        mixed += int(missed is not None and any(r["hit"] for r in variants))
        base_only += int(missed is not None and first["hit"])
        units.append({**(missed or first), "category": first["category"], "l2_category": first["l2_category"]})
    require(metrics["groups"] == len(units) and not metrics["groups_without_base"], "MMBench 组数不符")
    require(metrics["groups_correct"] == sum(r["hit"] for r in units), "MMBench 整组命中数不符")
    units.sort(key=lambda row: row["i"])
    return units, {"mixed_groups": mixed, "base_right_group_wrong": base_only}


def diagnose(task, rows, metrics):
    """Recompute task reductions from the recorded row judgements, preserving official weights."""
    extra = {}
    strict = sum(r["correct"] for r in rows) / len(rows)
    for r in rows:
        require(r["correct"] in (True, False) and isinstance(r["output"], str), "判定字段异常")
        r["hit"] = bool(r["correct"])
        r["image_bin"] = "1" if r["n_images"] == 1 else "2–4" if r["n_images"] <= 4 else "5+"
    units = rows
    if task == "mmmu":
        rng = random.Random(42)
        guesses = {}
        for r in rows:
            if r.get("random_fallback"):
                letter = rng.choice(r["random_fallback"])
                guesses[r["mmmu_id"]] = letter
                r["hit"] = letter in r["gold"] if isinstance(r["gold"], list) else letter == r["gold"]
        require(guesses == metrics["fallback_guesses"] and len(guesses) == metrics["fallback_count"],
                "回退结果不符")
        require(math.isclose(strict, metrics["without_guessing"]), "不猜测得分不符")
        extra.update(fallback_count=len(guesses), fallback_hits=sum(r["hit"] for r in rows if r.get("random_fallback")))
    if task == "mmbench":
        units, extra = rotations(rows, metrics)
    by_category = groups(units, "category")
    overall = summary(units)
    score = overall["accuracy"]
    detail = {"category": by_category}
    if task in {"emb", "cv"}:
        detail["source"] = groups(rows, "source")
    if task == "cv":
        source = detail["source"]
        require(set(source) == {"ADE20K", "COCO", "Omni3D"}, "CV-Bench 来源不完整")
        score = sum(source[k]["accuracy"] * w for k, w in (("ADE20K", .25), ("COCO", .25), ("Omni3D", .5)))
    if task == "blink":
        require(len(by_category) == 14 and set(metrics["splits"]) == set(by_category), "BLINK 分项不完整")
        for name, value in metrics["splits"].items():
            require(math.isclose(value, by_category[name]["accuracy"]), "BLINK 分项分数不符")
    if task == "mmmu":
        score = round(score, 5)
        detail["type"] = groups(rows, "question_type")
    if task == "mmbench":
        detail["l2_category"] = groups(units, "l2_category")
    if task == "robo":
        point = [r for r in rows if "first_point_correct" in r]
        extra.update(point_questions=len(point), first_point_hits=sum(r["first_point_correct"] for r in point),
                     any_point_hits=sum(r["hit"] for r in point))
    if task == "ocr":
        detail["dataset"] = groups(rows, "dataset")
        extra.update(exact_hits=sum(r["exact_match"] for r in rows))
    if len({r["image_bin"] for r in units}) > 1:
        detail["images"] = groups(units, "image_bin")
    misses = [r for r in units if not r["hit"]]
    for r in misses:
        r["error_kind"] = error_kind(task, r)
    return {
        "score": score, "raw_row_accuracy": strict, "unit": "组" if task == "mmbench" else "题",
        "overall": overall, "details": detail, "errors": groups(misses, "error_kind"), "checks": extra,
    }


def inspect(task, ds, item):
    original = Path("results/erqa400-bf16-v1")
    legacy = task == "erqa" and original.exists() and "ORA_RESULTS" not in os.environ
    root = original if legacy else Path(os.environ.get("ORA_RESULTS", "results/lmms-v1")) / task
    item["result_dir"] = root.as_posix()
    predictions = root / "predictions.jsonl"
    result = root / "result.json"
    ready = result.is_file()
    if not predictions.exists() and not ready:
        return
    item["status"] = "partial"
    rows, sha = snapshot(predictions, task, ready)
    item["rows"] = n = len(rows)
    require(n <= item["expected"], "记录超过预期")
    if not ready:
        return
    stats, result_sha = read(result)
    require(n == item["expected"] == stats["count"], "结果计数不符")
    if legacy:
        validated, meta_sha = read(root / "validated.json")
        require(sha == validated["sha256"] == ERQA_SHA, "ERQA 预测 SHA-256 不符")
        metrics = {"score": stats["accuracy"]}
    else:
        protocol, meta_sha = read(root / "protocol.json")
        require(stats["task"] == task and sha == stats["prediction_sha256"], "任务名或预测 SHA-256 不符")
        require(protocol["task"] == task and protocol["dataset"] == ds, "数据清单不符")
        # The portable runner verifies core files against ORA_REFERENCE before launch.
        # A fork can add research scripts, so preserve its actual commit independently.
        require(re.fullmatch("[a-f0-9]{40}", protocol["revision"]), "代码提交号格式异常")
        item["revision"] = protocol["revision"]
        for key, expected in PROTOCOL.items():
            require(protocol[key] == expected, f"协议字段不符 {key}")
        hashes = protocol["code_sha256"]
        require(hashes and all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes.values()), "代码哈希格式异常")
        files = [f["file"] for f in ds["files"]]
        indices = [files.index(r["shard"]) for r in rows]
        require(indices == sorted(indices) and set(indices) == set(range(len(files))), "分片缺失或乱序")
        require(Counter(r["finish"] for r in rows) == stats["stops"], "停止原因计数不符")
        metrics = stats["metrics"]
    analysis = diagnose(task, rows, metrics)
    require(math.isclose(metrics["score"], analysis["score"], abs_tol=1e-8), "行级重算与记录分数不符")
    elapsed = sorted(r["elapsed_s"] for r in rows)
    require(all(math.isfinite(t) and t >= 0 for t in elapsed), "逐题计时异常")
    peak = stats["max_alloc_gib"]
    if not legacy:
        require(math.isclose(max(r["peak_allocated"] for r in rows), peak), "显存峰值不符")
    item.update(
        status="verified", prediction_sha256=sha, result_sha256=result_sha,
        **({"validated_sha256": meta_sha} if legacy else {"protocol_sha256": meta_sha, "code_sha256": hashes}),
        delta_pp=round(100 * analysis["score"] - item["reference_pct"], 5),
        max_alloc_gib=peak, wall_s=stats.get("wall_s"), sample_total_s=round(sum(elapsed), 4),
        median_s=statistics.median(elapsed), p95_s=elapsed[math.ceil(n * .95) - 1],
        stops=dict(Counter(r["finish"] for r in rows)), **analysis,
    )


def collect():
    sources, source_sha = read(Path(__file__).with_name("sources.json"))
    items = {}
    for task, (label, expected, ref) in TASKS.items():
        item = dict(label=label, expected=expected, reference_pct=ref, rows=0, status="waiting")
        items[task] = item
        try:
            require(sources[task]["rows"] == expected, "清单行数不符")
            inspect(task, sources[task], item)
        except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
            item["status"] = "invalid"
            item["error"] = str(exc) if type(exc) is ValueError and "/" not in str(exc) else type(exc).__name__
    done = [item for item in items.values() if item["status"] == "verified"]
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference": REFERENCE, "guide": GUIDE, "reference_macro_pct": 65.5,
        "protocol_lmms_v1": PROTOCOL, "ora_reference_revision": ORA_REFERENCE, "sources_sha256": source_sha,
        "verified_tasks": len(done), "verified_rows": sum(r["rows"] for r in done),
        "expected_rows": sum(r["expected"] for r in items.values()),
        "macro": statistics.mean(r["score"] for r in done) if len(done) == len(items) else None,
        "tasks": items,
    }


def examples(row):
    return "、".join(f"{v['i']} ({v['qid']})" for v in row["examples"]) or "—"


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", r"\|").replace("\n", " ") for c in cells) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(r) for r in rows), ""]


def notes(task, r):
    c = r["checks"]
    if task == "mmbench":
        return (f"单行命中率 {r['raw_row_accuracy']:.2%}。选项轮换后有 {c['mixed_groups']} 组部分答对，"
                f"其中 {c['base_right_group_wrong']} 组原顺序答对。以整组全对计分，错例列出组内第一条失败记录。")
    if task == "mmmu":
        return (f"解析未命中时按行序用种子 42 回退 {c['fallback_count']} 次，其中猜中 {c['fallback_hits']} 次。"
                f"不猜测时准确率为 {r['raw_row_accuracy']:.2%}。")
    if task == "cv":
        return f"按 ADE20K、COCO、Omni3D 各 25%、25%、50% 加权，逐题命中率为 {r['raw_row_accuracy']:.2%}。"
    if task == "robo":
        return (f"{c['point_questions']} 道定位题中，首点命中 {c['first_point_hits']} 题，"
                f"任一点命中 {c['any_point_hits']} 题，主分按后者计算。")
    if task == "ocr":
        return f"主分按包含参考文本计分。归一化后完全匹配 {c['exact_hits']}/{r['rows']}。"
    return ""


def markdown(data):
    tasks = data["tasks"]
    lines = [
        "# Ora BF16 图像评测", "", f"快照时间 {data['generated_utc']}。"
        f"已核验 {data['verified_tasks']}/9 项，共 {data['verified_rows']:,}/{data['expected_rows']:,} 条记录。", "",
        f"[官方结果]({REFERENCE})采用 BF16 并关闭思考。[九项评测协议]({GUIDE})使用 SGLang 或 TensorRT-LLM。"
        "本次采用 Transformers BF16 SDPA。官方仅列一位小数，分差用于复核，无法据此区分后端、数据和解码的影响。", "",
    ]
    if data["macro"] is not None:
        lines.extend([f"九项等权宏平均 **{data['macro']:.2%}**，官方 65.5%，相差 "
                      f"{100 * data['macro'] - 65.5:+.2f} 个百分点。", ""])
    else:
        lines.extend(["九项全部核验后再计算宏平均。尚未完成的任务仅显示已写入的完整记录数。", ""])
    totals = []
    for r in tasks.values():
        row = [r["label"], LABELS[r["status"]], f"{r['rows']}/{r['expected']}", f"{r['reference_pct']:.1f}%"]
        if r["status"] == "verified":
            wall = "—" if r["wall_s"] is None else f"{r['wall_s']:.1f}"
            row.extend([f"{r['score']:.2%}", f"{r['delta_pp']:+.2f}", f"{r['max_alloc_gib']:.2f}",
                        f"{r['median_s']:.2f}", f"{r['p95_s']:.2f}", f"{r['sample_total_s']:.1f}", wall])
        else:
            row.extend(["—"] * 7)
        totals.append(row)
    lines += table(["任务", "状态", "记录", "官方", "实测", "差值 pp", "峰值 GiB", "中位秒", "P95 秒",
                    "逐题累计秒", "评测墙钟秒"], totals)
    lines += [
        "峰值为 PyTorch 已分配显存。逐题累计包含重复选项版本。共享 GPU 时耗时会受并发影响。"
        "断点续跑缺少全程墙钟记录时留空。", "", "## 错例复核", "",
        "各项先列样本数至少 20 的类别中命中率最低的一类，供抽查。不同题型、图像数量和难度可能同时变化，"
        "这些分组不能证明错误原因。每类最多列三条按原始顺序出现的错例，格式为从零开始的行号 i（qid）。", "",
    ]
    headings = {"category": "类别", "images": "图片数", "source": "来源", "dataset": "数据集",
                "type": "题型", "l2_category": "二级类别"}
    for key, r in tasks.items():
        if r["status"] == "invalid":
            lines.extend([f"**{r['label']} 核验失败**　{r['error']}", ""])
        if r["status"] != "verified":
            continue
        o = r["overall"]
        lines.extend([f"### {r['label']}　{o['errors']}/{o['count']} {r['unit']}未命中", ""])
        focus = [(s["accuracy"], k, s) for k, s in r["details"]["category"].items() if s["count"] >= 20 and s["errors"]]
        if focus:
            acc, label, sample = min(focus)
            lines += [f"优先抽查 **{label}**。共 {sample['count']} {r['unit']}，命中率 {acc:.1%}。", ""]
        note = notes(key, r)
        if note:
            lines += [note, ""]
        if r["errors"]:
            lines += table(["失败记录特征", "数量", "错例"], [
                (k, s["count"], examples(s)) for k, s in sorted(r["errors"].items(), key=lambda p: -p[1]["count"])
            ])
        lines += table(["分组", "取值", r["unit"] + "数", "未命中", "命中率", "错例"], [
            (headings[k], label, s["count"], s["errors"], f"{s['accuracy']:.2%}", examples(s))
            for k, bins in r["details"].items() for label, s in sorted(bins.items(), key=lambda p: p[1]["accuracy"])
        ])
    lines += [
        "## 复核方法", "",
        "逐项对照预测 SHA-256、总行数和连续行号，并从已记录的逐题判定重算汇总。"
        "对于 lmms-v1 结果，另对照数据清单、分片顺序及推理设置。本报告未重新解码图像或重新判卷。", "",
        "建议先核对格式未解析、长度上限和分组计分的错例，再在保留题上固定问题和解码设置，"
        "逐次只改变一个条件，记录由错转对和由对转错的题数。用于调整方法的样例需与最终验证样例分开。", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Create this new report directory without overwriting any file")
    args = parser.parse_args()
    data = collect()
    for r in data["tasks"].values():
        suffix = f"{r['score']:.2%}" if r["status"] == "verified" else r.get("error", "")
        print(f"{r['label']} {r['rows']}/{r['expected']} {LABELS[r['status']]} {suffix}".rstrip())
    if data["macro"] is not None:
        print(f"九项宏平均 {data['macro']:.2%}")
    if args.out:
        metrics = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        report = markdown(data)
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, content in (("metrics.json", metrics), ("report.md", report)):
            with (args.out / name).open("x", encoding="utf-8") as out:
                out.write(content)
    if any(r["status"] == "invalid" for r in data["tasks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
