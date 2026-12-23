"""Aggregate completed lockstep episodes and export replayable cognitive dialogues."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import date
from html import escape
from operator import itemgetter
from pathlib import Path
from statistics import fmean


def harvest(root: Path, rows: list[dict]) -> list[dict]:
    """Export intact trajectories. Never manufacture a decision at the chunk limit."""
    kept = [r for r in rows if r["suite"] == "v1" and r["arm"] == "Unified"
            and 0 <= r["seed"] < 10 and r["success"] and r["clean"] and r["done_anchor"]]
    kept.sort(key=itemgetter("task", "seed", "sample"))
    path = root / "sft_trajectories.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in kept:
            print(json.dumps(r, ensure_ascii=False), file=f)
    tmp.replace(path)
    return kept


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def rate(k, n):
    return f"{k}/{n} ({k / n:.1%})" if n else "—"


def false_stop(r):
    return r["reason"] == "done" and not r["success"]


def metrics(task, arm, rows):
    """Costs and stop errors are per rollout, including all eight in a bundle."""
    m = dict(task=task, arm=arm, episodes=len(rows), seeds=len({r["seed"] for r in rows}),
             solved=len({r["seed"] for r in rows if r["success"]}),
             stops=sum(r["reason"] == "done" for r in rows), false_stops=sum(map(false_stop, rows)))
    m["success_rate"] = m["solved"] / m["seeds"]
    m["false_stop_rate"] = m["false_stops"] / len(rows)
    m["false_given_stop"] = m["false_stops"] / m["stops"] if m["stops"] else None
    m["failed_before_budget"] = sum(not r["success"] and r["chunks"] < r["budget"] for r in rows)
    for key in ("elapsed_s", "reset_s", "cognitive_s", "fold_s", "tool_s", "chunks", "zoom", "python", "folds",
                "tokens_in", "tokens_out", "chat_in", "chat_out"):
        m["mean_" + key] = fmean(r[key] for r in rows)
    m["seconds_per_seed"] = sum(r["elapsed_s"] for r in rows) / m["seeds"]
    return m


def contrast(task, arm, reference, pairs):
    def delta(fn):
        return fmean(fn(a) - fn(b) for a, b in pairs)

    return dict(task=task, arm=arm, reference=reference, n=len(pairs),
                gained=sum(a["success"] and not b["success"] for a, b in pairs),
                lost=sum(b["success"] and not a["success"] for a, b in pairs),
                success_pp=100 * delta(itemgetter("success")), false_stop_pp=100 * delta(false_stop),
                elapsed_delta_s=delta(itemgetter("elapsed_s")), cognitive_delta_s=delta(itemgetter("cognitive_s")))


def turns(r):
    for dialog in r["rounds"]:
        for turn in dialog["turns"]:
            yield dialog["chunk"], turn


def diagnostics(arm, group):
    kinds = ("fold",) if arm == "FoldOnly" else ("python", "zoom", "fold")
    for kind in kinds:
        requests = [(r["id"], t) for r in group for _, t in turns(r) if t["kind"] == kind]
        valid = sum(t["valid"] for _, t in requests)
        executed = sum(r["folds" if kind == "fold" else kind] for r in group)
        errors = sum(t["error"] for _, t in requests if t.get("executed"))
        yield dict(arm=arm, primitive=kind, episodes=len(group), requesting=len({i for i, _ in requests}),
                   requests=len(requests), parsed=valid, executed=executed, errors=errors)


def examples(rows):
    """Select observed tool uses and failures from development seeds only."""
    selected = {}
    events = [(r, c, t) for r in rows if r["suite"] == "v1" and r["seed"] < 10
              for c, t in turns(r)]
    for kind, success in (("python", True), ("zoom", True), ("fold", True), ("invalid", False),
                          ("done", False), ("python", False), ("zoom", False), ("fold", False),
                          (None, True), (None, False)):
        for r, chunk, t in events:
            if r["id"] in selected or r["success"] != success:
                continue
            if kind is not None and t["kind"] != kind:
                continue
            selected[r["id"]] = (r, chunk, t)
            if kind or len(selected) == 5:
                break
        if len(selected) == 5:
            break
    for r, chunk, t in selected.values():
        outcome = "成功" if r["success"] else "失败"
        yield f'\n`{r["id"]}` · 第 {chunk} 块 · {outcome} · `{r["reason"]}`'
        excerpt = t["response"]
        if len(excerpt) > 450:
            excerpt = "…" + excerpt[-450:]
        if t["result"]:
            excerpt += "\n→ " + t["result"][:240]
        yield f"<pre>{escape(excerpt)}</pre>"


def tables(tasks, rows, kept):
    summary, contrasts, buckets, samples = [], [], [], []
    for suite, task in tasks:
        group = [r for r in rows if r["task"] == task]
        arms = defaultdict(dict)
        bundles = defaultdict(dict)
        for r in group:
            if r["sample"] == 0:
                arms[r["arm"]][r["seed"]] = r
            if suite == "v1" and r["arm"] == "Unified" and r["seed"] < 10:
                bundles[r["seed"]][r["sample"]] = r
        full = [[b[i] for i in range(8)] for b in bundles.values() if b.keys() == set(range(8))]
        for b in full:
            samples.append(dict(task=task, seed=b[0]["seed"], pass1=b[0]["success"],
                                pass8=any(r["success"] for r in b), successes=sum(r["success"] for r in b),
                                elapsed_s=sum(r["elapsed_s"] for r in b)))
        for arm in ("Base", "FoldOnly", "Unified", "Unified@8"):
            batch = [r for b in full for r in b] if arm == "Unified@8" else list(arms[arm].values())
            if batch:
                summary.append(metrics(task, arm, batch))
        for arm, ref in (("FoldOnly", "Base"), ("Unified", "Base"), ("Unified", "FoldOnly")):
            pairs = [(arms[arm][s], arms[ref][s]) for s in arms[arm].keys() & arms[ref].keys()]
            if pairs:
                contrasts.append(contrast(task, arm, ref, pairs))
        if suite == "v1":
            hits = [r for r in kept if r["task"] == task]
            buckets.append(dict(task=task, bundles=len(full), greedy=sum(b[0]["success"] for b in full),
                                pass8=sum(any(r["success"] for r in b) for b in full),
                                trajectories=len(hits), seeds=len({r["seed"] for r in hits})))
    return summary, contrasts, buckets, samples


def summarize(root: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from runner import matrix

    out = root / "deliver"
    evidence = out / "evidence/cognitive-control-step1"
    evidence.mkdir(parents=True, exist_ok=True)
    jobs = list(matrix())
    tasks = dict.fromkeys((j["suite"], j["task"]) for j in jobs)
    rows = []
    for j in jobs:
        path = root / "episodes" / j["id"] / "result.json"
        if path.exists():
            rows.append(json.loads(path.read_bytes()))
    rows.sort(key=itemgetter("task", "seed", "arm", "sample"))
    kept = harvest(root, rows)
    exported = {r["id"] for r in kept}
    fields = ("id suite task arm seed sample policy_seed text_T top_k budget sha slot success reason chunks "
              "elapsed_s reset_s cognitive_s tool_s fold_s zoom python folds tokens_in tokens_out chat_in chat_out clean").split()
    save(evidence / "episodes.csv", [
        dict({k: r[k] for k in fields}, false_stop=false_stop(r), anchor=bool(r["done_anchor"]),
             exported=r["id"] in exported) for r in rows])
    summary, contrasts, buckets, samples = tables(tasks, rows, kept)
    save(evidence / "summary.csv", summary)
    save(evidence / "paired.csv", contrasts)
    save(evidence / "pass8.csv", samples)
    save(evidence / "harvest.csv", buckets)

    n_a = sum(r["sample"] == 0 for r in rows)
    status = "全部完成" if len(rows) == len(jobs) else "部分完成，结果仅描述已落盘的局"
    shas = ", ".join(sorted({r["sha"] for r in rows})) or "—"
    lines = [
        "# Unified Cognitive Control over Streaming Motor Primitives · Step 1",
        f"\n**{status}**。Part A 已完成 {n_a}/540，Part B 已完成 {len(rows) - n_a}/490。"
        f"导出 **{len(kept)}** 条含有效结束锚点的闭环轨迹。",
    ]
    for arm in ("FoldOnly", "Unified"):
        paired = [c for c in contrasts if ("v1", c["task"]) in tasks and c["arm"] == arm and c["reference"] == "Base"]
        if paired:
            n, won, lost = (sum(c[k] for c in paired) for k in ("n", "gained", "lost"))
            lines.append(f"\n{arm} 在 v1 的 {n} 对同种子对照中，相比 Base 挽回 {won} 局、丢失 {lost} 局，"
                         f"成功率变化 **{100 * (won - lost) / n:+.1f} 个百分点**。")
    lines += [
        "\n## 同种子闭环结果",
        "\n冻结 Ora-BF16。v1 使用 1,152 块、策略种子 10000 + seed，abc_crank 使用 768 块、策略种子 0。"
        "前三组使用种子 0–19，Unified 表示 pass@1。@8 只统计 v1 种子 0–9 中完整的八次尝试，成功指至少一次终局成功。"
        "其余列均按单局平均，误停指发出最终结束信号且终局失败的局占全部局的比例。"
        "预算耗尽、折叠达上限和核查无效分别记账。耗时从初始观测返回到终局评分，重置另计。"
        "认知时间包含工具、认知对话及切换会话，折叠后的首个运动推理计入总耗时。30 Hz 是仿真动作频率。",
        "\n运动流始终用原生采样。除 Base 外，运动流报告结束或双臂末端连续 120 块均未偏离参考位置 1 cm 时核查。"
        "最多执行三次折叠。全程只用相机、本体状态和任务文本决策，最后排空在途动作并读取评分。"
        "仿真沿用历史 ABC 版本 `254140d8`。认知对话采用 infer_chat 直接回复模式，模型发出闭合标签即结束该轮。"
        "没有补写标签或强制选择工具。语法遵循率按此停止规则计算。",
        "\n|任务|组别|成功种子|秒/局|认知秒/局|zoom|python|fold|误停率|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in summary:
        short = m["task"].removeprefix("reasoning_pnp_")
        lines.append(f'|{short}|{m["arm"]}|{rate(m["solved"], m["seeds"])}|{m["mean_elapsed_s"]:.1f}|'
                     f'{m["mean_cognitive_s"]:.1f}|{m["mean_zoom"]:.2f}|{m["mean_python"]:.2f}|'
                     f'{m["mean_folds"]:.2f}|{m["false_stop_rate"]:.1%}|')
    lines += ["\n## 正向护栏与配对差值", "\n仅比较同任务同种子的已完成对。胜与负分别表示挽回和丢失的成功局。"
              "总时间差还受动作块数变化影响。FoldOnly 同时引入核查和重启，Unified 还改变开局计划，无法由三组对照单独归因给某个工具。",
              "\n|护栏任务|相对 Base|配对数|胜 / 负|成功率差 pp|误停率差 pp|耗时差 s|认知开销 s|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in contrasts:
        if ("abc_crank", c["task"]) in tasks and c["reference"] == "Base":
            lines.append(f'|{c["task"]}|{c["arm"]}|{c["n"]}|{c["gained"]} / {c["lost"]}|'
                         f'{c["success_pp"]:+.1f}|{c["false_stop_pp"]:+.1f}|{c["elapsed_delta_s"]:+.1f}|'
                         f'{c["cognitive_delta_s"]:.1f}|')

    lines += ["\n## 八路覆盖与 Cognitive SFT", "\n@1 与 @8 在相同完整种子组上比较。@8 由一次贪心和七次 T=0.6、top-k=20 的认知采样组成，"
              "是事后可达率，部署时无法据此挑选。轨迹导出独立按局筛选，只收 v1 Unified 种子 0–9 中终局成功、"
              "标签干净且有真实结束锚点的记录。种子 10–19 全部留出。",
              "\n|任务|配对 @1|@8|SFT 条数|覆盖种子数|", "|---|---:|---:|---:|---:|"]
    for b in buckets:
        lines.append(f'|{b["task"].removeprefix("reasoning_pnp_")}|{rate(b["greedy"], b["bundles"])}|'
                     f'{rate(b["pass8"], b["bundles"])}|{b["trajectories"]}|{b["seeds"]}|')
    lines += ["\n## 语法与执行", "\n核查无效或达到折叠上限也可能提前结束失败局。结合全部提前失败解读误停率，避免把无效回答当作成功纠错。",
              "\n|组别|开局合规|核查合规|核查无效终止|达折叠上限终止|预算前失败 / 总局数|",
              "|---|---:|---:|---:|---:|---:|"]
    tools = []
    for arm in ("Base", "FoldOnly", "Unified", "Unified-B"):
        subset = [r for r in rows if ("Unified-B" if r["sample"] else r["arm"]) == arm]
        if arm != "Base":
            tools.extend(diagnostics(arm, subset))
        stages = [[d for r in subset for d in r["rounds"] if d["stage"] == stage] for stage in ("opening", "check")]
        opening, check = (rate(sum(d["clean"] for d in ds), len(ds)) for ds in stages)
        invalid, cap = (sum(r["reason"] == why for r in subset) for why in ("invalid_check", "fold_limit"))
        early = sum(not r["success"] and r["chunks"] < r["budget"] for r in subset)
        lines.append(f"|{arm}|{opening}|{check}|{invalid}|{cap}|{rate(early, len(subset))}|")
    lines += ["\n调用率按至少请求一次的局计算。解析率分母为请求数，执行报错率分母为实际执行数。"
              "折叠到达上限后未执行的请求不计作执行错误。空分母用横线表示。",
              "\n|组别|原语|调用率|解析率|执行次数|执行报错率|", "|---|---|---:|---:|---:|---:|"]
    for d in tools:
        lines.append(f'|{d["arm"]}|{d["primitive"]}|{rate(d["requesting"], d["episodes"])}|'
                     f'{rate(d["parsed"], d["requests"])}|{d["executed"]}|{rate(d["errors"], d["executed"])}|')
    save(evidence / "diagnostics.csv", tools)
    lines += ["\n## 认知轨迹摘录", *examples(rows),
              "\n## Material Passport", f"\nARS experiment-agent · run · {date.today()} · exp_result_v1 · UNVERIFIED（未独立复跑）",
              f"\nAmax · 代码提交 `{shas}`。从 `{root.parent}` 使用 venv-native 执行 `runner.py run <SHA>`，"
              f"由 `followup-01/run_card.py` 分配 1、3、4、5、6 号卡，每卡三个进程。汇总命令为 `summarize.py {root}`。"
              f"训练文件为 `{root}/sft_trajectories.jsonl`。"
              "[逐局记录](evidence/cognitive-control-step1/episodes.csv)、"
              "[耗时与 token](evidence/cognitive-control-step1/summary.csv)、"
              "[配对差值](evidence/cognitive-control-step1/paired.csv)、"
              "[八路覆盖](evidence/cognitive-control-step1/pass8.csv)、"
              "[工具诊断](evidence/cognitive-control-step1/diagnostics.csv)、"
              "[轨迹统计](evidence/cognitive-control-step1/harvest.csv)。"]
    (out / "cognitive-control-step1-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)}/{len(jobs)} episodes, {len(samples)}/70 bundles, {len(kept)} SFT trajectories")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
