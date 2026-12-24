"""Frozen support/query pairs and separate empty-start online trajectories."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np


ARMS = ("B0", "B1", "B2", "B3")
CONTRASTS = (("B3", "B0"), ("B3", "B1"), ("B3", "B2"), ("B1", "B0"), ("B2", "B0"))
TIMES = ("first_success_chunk", "sustained_success_chunk", "physical_first_s", "time_to_first_success_s",
         "regrasp_count", "reasoning_turns", "reasoning_tokens", "total_chunks", "wall_s")
MEASURES = ("final_success", "ever_success", *TIMES, "retrieval_ms", "prefill_ms", "prefix_tokens")
COLUMNS = ("split", "tier", "task_id", "arm", "seed", "policy_seed", "abc", "budget", *MEASURES, "done", "termination",
           "motion", "progress", "reset", "injection", "hit_ids", "hit_scores", "hit_outcomes", "target_ids",
           "target_tokens", "bank_size", "writer_ok", "card_ms", "recorded_clean", "opening_clean",
           "immediate_close", "before_close_chars", "continued_ids", "first_action", "prompt_updates",
           "kv_layers", "gdn_layers", "peak_gib", "sha", "raw", "rewrite_raw", "rewrite_sha")
CARD = ("experience_id", "task_id", "source_episode", "outcome_type", "stage", "situation", "attempted_action",
        "observed_outcome", "lesson", "applicability")
MARGIN = -.05


def read(root, split):
    rows = []
    for path in sorted((root / split).glob("*/*.json")):
        row = json.loads(path.read_text())
        # First sanity runs also counted text *after* the tag. Keep both definitions.
        before, tag, _ = row["opening_think"].partition("</think>")
        rows.append(dict(row, raw=str(path.relative_to(root)), recorded_clean=row["opening_clean"],
                         opening_clean=bool(row["opening_clean"] and tag and before.strip()),
                         immediate_close=bool(tag and not before.strip()), before_close_chars=len(before.strip())))
    return rows


def overlay_support(support, rewritten):
    """Retain exactly one physical outcome per seed. Only replace the writer's outputs."""
    versions = {(r["task_id"], r["seed"]): r for r in rewritten}
    active, superseded = [], []
    for row in support:
        update = versions.get((row["task_id"], row["seed"]))
        if update is None:
            active.append(row)
            continue
        superseded.append(row)
        fields = {k: update[k] for k in ("card", "writer", "writer_ok", "card_ms", "rewrite_sha")}
        active.append(dict(row, **fields, rewrite_raw=update["raw"]))
    return active, superseded


def export_card(row):
    card = row["card"]
    return dict(split=row["split"], raw=row.get("rewrite_raw", row["raw"]),
                sha=row.get("rewrite_sha", row["sha"]), **{k: card.get(k) for k in CARD})


def write(out, name, rows):
    def cell(x):
        return json.dumps(x, ensure_ascii=False) if isinstance(x, (dict, list)) else x

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: cell(v) for k, v in row.items()})


def avg(xs):
    values = [float(x) for x in xs if x is not None]
    return mean(values) if values else None


def groups(tasks):
    for tier in (1, 2, 3):
        part = [t for t in tasks if tasks[t] == tier]
        yield f"Tier {tier}", part
        for task in part:
            yield task, [task]
    yield "All", list(tasks)


@lru_cache
def resamples(n):
    return np.random.default_rng(20261224).multinomial(n, [1/n]*n, size=20000)


def interval(values):
    """Resample whole seed columns. Keep paired-success eligibility inside each draw."""
    x = np.asarray(values, dtype=float)
    draws = resamples(x.shape[1])
    counts = draws @ np.isfinite(x).sum(axis=0)
    if not counts.any():
        return None, None
    sums = draws @ np.nansum(x, axis=0)
    valid = counts > 0
    return tuple(np.quantile(sums[valid] / counts[valid], [.025, .975]))


@lru_cache
def cp_upper(k, n, tail):
    """Exact binomial upper confidence bound by inverting the lower-tail test."""
    if k == n:
        return 1.
    lo, hi = 0., 1.
    for _ in range(55):
        p = (lo + hi) / 2
        cdf = sum(comb(n, j) * p**j * (1-p)**(n-j) for j in range(k+1))
        if cdf > tail:
            lo = p
        else:
            hi = p
    return hi


def paired_bounds(deltas):
    """Simultaneous coverage of both discordance probabilities in each fixed task."""
    tail = .05 / (4 * len(deltas))
    n = deltas.shape[1]

    def bounds(row):
        w, l = int(sum(row > 0)), int(sum(row < 0))
        return (1 - cp_upper(n-w, n, tail) - cp_upper(l, n, tail),
                cp_upper(w, n, tail) - 1 + cp_upper(n-l, n, tail))

    return np.mean([bounds(row) for row in deltas], axis=0)


def repeated(a, b):
    """Same observed coarse movement signature, conditional on paired failure."""
    def signature(r):
        left, right = r["motion"]["arm_path_m"]
        side = "L" if left > 1.5*right else "R" if right > 1.5*left else "both"
        return side, tuple(r["motion"]["closes"])

    return not a["final_success"] and not b["final_success"] and signature(a) == signature(b)


def summarize(rows):
    return dict(n=len(rows), **{k: avg(r[k] for r in rows) for k in MEASURES},
                successes=sum(r["final_success"] for r in rows), ever=sum(r["ever_success"] for r in rows),
                lost=sum(r["ever_success"] and not r["final_success"] for r in rows),
                prefix_used=sum(bool(r["prefix_tokens"]) for r in rows),
                clean_openings=sum(r["opening_clean"] for r in rows),
                immediate_closes=sum(r["immediate_close"] for r in rows))


def comparison(pairs, width, tier):
    """Ordered by task then by seed within each task."""
    def success(r):
        return int(r["final_success"])

    def diff(k, both=False):
        return np.array([a[k] - b[k] if (not both or success(a)*success(b)) and None not in (a[k], b[k]) else np.nan
                         for a, b in pairs], float).reshape(-1, width)

    d = np.array([success(a) - success(b) for a, b in pairs]).reshape(-1, width)
    w, l = int((d > 0).sum()), int((d < 0).sum())
    both = sum(success(a) * success(b) for a, b in pairs)
    neither = len(pairs) - w - l - both
    lo, hi = interval(d)
    stats = dict(n=len(pairs), wins=w, losses=l, both=both, neither=neither,
                 recovery_rate=w/(w+neither) if w+neither else None,
                 delta_s=d.mean(), boot_lo=lo, boot_hi=hi,
                 delta_ever=avg(int(a["ever_success"])-int(b["ever_success"]) for a,b in pairs),
                 recovered_first=avg(a["first_success_chunk"] for a,b in pairs if success(a) > success(b)))
    if len(d) == 1:
        n = w + l
        stats["p_exact"] = min(1., 2 * sum(comb(n, j) for j in range(min(w, l)+1)) / 2**n)
    if tier == 1:
        repeat = sum(repeated(a, b) for a, b in pairs)
        stats.update(repeated=repeat, repeat_among_control_failures=repeat/(neither+w) if neither+w else None,
                     repeat_among_joint_failures=repeat/neither if neither else None)
    if tier == 3:
        lower, upper = paired_bounds(d)
        stats.update(cp_lo=lower, cp_hi=upper, ni_pass=lower >= MARGIN, bootstrap_ni=lo >= MARGIN)
    for k in TIMES:
        delta = diff(k, both=True)
        lower, upper = interval(delta)
        stats.update({k: avg(delta[np.isfinite(delta)]), k+"_lo": lower, k+"_hi": upper})
    return stats


def primary(query, tasks):
    lookup = {(r["task_id"], r["seed"], r["arm"]): r for r in query}
    means, comparisons = [], []
    for name, part in groups(tasks):
        panel = {arm: [lookup[t, s, arm] for t in part for s in range(2000, 2020)] for arm in ARMS}
        tier = tasks[part[0]] if name != "All" else None
        for arm, rows in panel.items():
            means.append(dict(group=name, tier=tier, arm=arm, **summarize(rows)))
        for arm, ref in CONTRASTS:
            stats = comparison(list(zip(panel[arm], panel[ref], strict=True)), 20, tier)
            comparisons.append(dict(group=name, tier=tier, arm=arm, ref=ref, **stats))
    tests = sorted((r for r in comparisons if "p_exact" in r), key=lambda r: r["p_exact"])
    last = 0.
    for i, r in enumerate(tests):
        last = min(1., max(last, (len(tests)-i)*r["p_exact"]))
        r["p_holm"] = last
    return means, comparisons


def diagnostics(query, tasks):
    rows, progress = [], []
    lookup = {(r["task_id"], r["seed"], r["arm"]): r for r in query}
    for task, tier in tasks.items():
        for s in range(2000, 2020):
            a, b, c, d = (lookup[task, s, arm] for arm in ARMS)
            rows.append(dict(task_id=task, tier=tier, seed=s,
                             **{r["arm"]: int(r["final_success"]) for r in (a,b,c,d)},
                             random_count_match=len(c["hit_ids"]) == len(d["hit_ids"]),
                             outcome_match=Counter(c["hit_outcomes"]) == Counter(d["hit_outcomes"]),
                             overlap=len(set(c["hit_ids"]) & set(d["hit_ids"])),
                             n_cards=len(d["hit_ids"]), same_order=c["hit_ids"] == d["hit_ids"],
                             same_prefix_B2_B3=c["prefix"] == d["prefix"],
                             generic_length_gap=abs(b["prefix_tokens"] - d["prefix_tokens"]),
                             random_length_gap=abs(c["prefix_tokens"] - d["prefix_tokens"]),
                             same_opening=a["opening_think"] == d["opening_think"],
                             repeated_B3_B0=repeated(d,a)))
        if tier == 1:
            subset = [r for r in query if r["task_id"] == task]
            for k in sorted({key for r in subset for key in r["progress"]}):
                scores = {arm: avg(r["progress"].get(k) for r in subset if r["arm"] == arm) for arm in ARMS}
                progress.append(dict(task_id=task, metric=k, **scores))
    return rows, progress


def online_series(rows, tasks):
    """Descriptive, one trajectory per task. Do not resample individual episodes."""
    lookup = {(r["task_id"], r["seed"], r["arm"]): r for r in rows}
    curves, growth = [], []
    for name, part in groups(tasks):
        scores = {}
        for i, seed in enumerate(range(3000, 3020), 1):
            batch = {a: [lookup[t, seed, a] for t in part] for a in ("B0", "B3")}
            y = {a: avg(r["final_success"] for r in group) for a, group in batch.items()}
            y["delta"] = y["B3"] - y["B0"]
            scores[i] = y
            curves.append(dict(group=name, episode=i, seed=seed, **y,
                               prefix_tokens=avg(r["prefix_tokens"] for r in batch["B3"]),
                               cards_read=avg(len(r["hit_ids"]) for r in batch["B3"])))
        stats = dict(group=name)
        for arm in ("B0", "B3", "delta"):
            y = [scores[i][arm] for i in range(1,21)]
            stats.update({arm+"_early": avg(y[:5]), arm+"_late": avg(y[-5:]), arm+"_mean": avg(y),
                          arm+"_growth": avg(y[-5:])-avg(y[:5])})
        growth.append(stats)
    return curves, growth


def table(head, body):
    lines = [head, ["---"]*len(head), *body]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def fmt(x, scale=1.):
    return "—" if x is None else f"{scale*x:.1f}"


def pct(x):
    return fmt(x, 100.)


def effect(r):
    return f"{100*r['delta_s']:+.1f} [{pct(r['boot_lo'])}, {pct(r['boot_hi'])}]"


def excerpt(text, length=460):
    text = text.strip()
    cut = text[:length] + ("…" if len(text) > length else "")
    return "\n".join("    " + line for line in cut.splitlines()) or "    —"


def opportunities(rows):
    return [r for r in rows if r["tier"] == 2 or r["final_success"] == (r["tier"] == 3)]


def audit(rows, tasks):
    for t, tier in tasks.items():
        part = [r for r in rows if r["task_id"] == t]
        eligible = opportunities(part)
        cards = Counter(r["card"]["outcome_type"] for r in eligible if r.get("card"))
        yield [tier, t, part[0]["budget"] if part else "—", sum(r["final_success"] for r in part), len(eligible),
               cards["success"], cards["failure"], fmt(avg(r["card_ms"] for r in eligible))]


def channel_audit(sanity, recheck):
    text = [
        "每层一项任务，使用最初五局支持数据，在 9000–9002 比较用户指令和助手思考前缀。"
        "初检中原日志的 opening_clean 只要求首轮有文字、文本正常结束、首动作含五个联合 token。"
        "若模型先输出 `</think>` 再写计划，旧定义也会通过。此处另要求首个结束标签之前有非空自主续写。"
        "直接闭合指去掉前导空白后以该标签开头。标签前字符数按去首尾空白后的文本计算，"
        "没有该标签时计全段。未注入卡片的样本不能验证经验通路。",
        "两轮使用相同九个场景，按轮分列。复查使用改写的支持卡与新版提示，"
        "不增加独立种子数，无法分离卡片与提示的贡献。两种通路的末句不同，比较涵盖末句和位置。"
        "检查结果不进入经验库和查询成绩。"]
    for label, rows in (("初检", sanity), ("复查", recheck)):
        if not rows:
            continue
        lookup = {(r["task_id"], r["seed"], r["arm"]): r["final_success"] for r in rows}
        discord = Counter(int(y) - int(lookup[t,s,"user"]) for (t,s,a),y in lookup.items()
                          if a == "think" and (t,s,"user") in lookup)
        text.append(f"**{label}**　{discord.total()} 对完整场景中，终局 think 独胜 {discord[1]}、"
                    f"user 独胜 {discord[-1]}、同分 {discord[0]}。")
        table_rows = []
        for task in ["合计", *sorted({r["task_id"] for r in rows})]:
            for arm in ("think", "user"):
                sub = [r for r in rows if r["arm"] == arm and (task == "合计" or task == r["task_id"])]
                count = lambda k: sum(bool(x[k]) for x in sub)
                table_rows.append([task, arm, len(sub), count("hit_ids"), count("recorded_clean"),
                                   count("immediate_close"), count("opening_clean"), count("final_success"),
                                   fmt(avg(x["before_close_chars"] for x in sub))])
        text.append(table(["任务", "通路", "局数", "有卡", "日志通过", "直接闭合", "复核通过", "终局成功",
                           "标签前字符均值"], table_rows))
        example = next((r for r in rows if r["arm"] == "think" and r["immediate_close"]), None)
        if example:
            text.extend([f"{label}中首个助手直接闭合样本，{example['task_id']}，种子 {example['seed']}。"
                         "以下为去掉注入内容后的真实开头。", excerpt(example["opening_think"], 240)])
    return text


def examples(support, query, sanity):
    # Pick the first live retrieved card and earliest matching seed, without looking at outcomes.
    cards = {r["card"]["experience_id"]: r["card"] for r in support if r.get("card")}
    matched = {(r["task_id"], r["seed"]): r for r in query if r["arm"] == "B0"}
    text = []
    for task in sorted({r["task_id"] for r in sanity}):
        sample = next((r for r in query if r["arm"] == "B3" and r["task_id"] == task and r["hit_ids"]), None)
        if not sample:
            text.append(f"{task} 没有可展示的检索样本。")
            continue
        base = matched[task, sample["seed"]]
        c = cards[sample["hit_ids"][0]]
        text.extend([f"### {task} · 种子 {sample['seed']}",
                     f"检索首卡 {c['experience_id']}，来自 {c['source_episode']}。",
                     excerpt("\n".join(f"{field} | {c.get(field, '—')}" for field in CARD[4:]), 1200),
                     "实际注入的紧凑文本", excerpt(sample["prefix"], 1500),
                     f"B0 原生开局，终局成功 {int(base['final_success'])}", excerpt(base["opening_think"]),
                     f"B3 注入 {sample['prefix_tokens']} tokens 后的自主续写，终局成功 {int(sample['final_success'])}",
                     excerpt(sample["opening_think"])])
    return text


def markdown(root, support, sanity, recheck, query, tasks, means, pairs, controls, progress):
    def contrast(name, ref="B0"):
        return next(r for r in pairs if r["group"] == name and r["arm"] == "B3" and r["ref"] == ref)

    def rate(name, arm):
        return next(r for r in means if r["group"] == name and r["arm"] == arm)

    names = [name for name, _ in groups(tasks)]
    overall, vs_generic, vs_random = (contrast("All", arm) for arm in ("B0", "B1", "B2"))
    t1, t2, t3 = (contrast(f"Tier {k}") for k in (1, 2, 3))
    b3 = [r for r in query if r["arm"] == "B3"]
    modes = "、".join(sorted({r["injection"] for r in b3 if r["prefix_tokens"]})) or "未发生注入"
    cards = [r["card"] for r in support if r.get("card")]
    guard = "达到" if t3["ni_pass"] else "未达到"
    retrieval = ("检索相对随机经验的逐项区间完全在零以上。" if vs_random["boot_lo"] > 0 else
                 "检索相对随机经验的逐项区间完全在零以下。" if vs_random["boot_hi"] < 0 else
                 "检索对随机经验的优势尚未确立。")
    out = ["# Tiered Experience-Augmented ICL · 冻结 Ora 与原生 ABC",
           "## 主要结果",
           f"冻结支持库后，九任务等权终局成功率为 B3 **{pct(rate('All','B3')['final_success'])}%**，"
           f"B0 **{pct(rate('All','B0')['final_success'])}%**。B3 相对 B0 的差为 **{effect(overall)} pp**，"
           f"相对通用建议 B1 为 {effect(vs_generic)} pp，相对同任务随机经验 B2 为 **{effect(vs_random)} pp**。"
           f"{retrieval}相对 B0 的差还包含注入文本和额外上下文的影响。",
           f"Tier 1 在 B0 失败的 {t1['wins']+t1['neither']} 局中恢复 {t1['wins']} 局，"
           f"同时丢掉 {t1['losses']} 个原有成功。Tier 2 成功率差为 {effect(t2)} pp。"
           f"Tier 3 成功率差的保守配对下界为 {pct(t3['cp_lo'])} pp，{guard}预设 −5 pp 非劣效标准。"
           f"该层两臂都成功的 {t3['both']} 对上，首次达成平均变化为 {fmt(t3['first_success_chunk'])} 块，"
           f"端到端变化为 {fmt(t3['time_to_first_success_s'])} 秒。",
           "## 一　冻结支持库与独立查询",
           "每个原生 abc_crank 任务用 1000–1019 的 20 局形成独立支持库。Tier 1 只收失败，"
           "Tier 2 收成功和失败，Tier 3 只收成功。冻结后各臂对 2000–2019 同种子实跑，"
           "共 180 局支持、720 局查询。支持和校验不参与查询成绩，查询不回写。神经网络与动作解码器全程冻结。",
           f"模型按指令嵌入和初帧三视角视觉池化嵌入的等权余弦取同任务前三张。"
           f"B0 无前缀，B1 用固定通用建议匹配长度，B2 按相同结果构成随机抽取并匹配长度，B3 按相似度取卡。"
           f"实际注入位置为 {modes}。每局只在开局检索一次，前缀上限为 260 个 token。"
           "思考前填保留助手推理轮次开放，由模型自行续写并完成该轮。各臂和各阶段均使用官方预算、物理参数和成功判据。",
           "### 终局成功率与对照",
           "成功率单位为 %，差值和逐项 95% 配对 bootstrap 区间单位为百分点。胜和负依次表示 B3 独有成功和 B0 独有成功。",
           table(["任务 / 层", *ARMS, "B3−B0", "胜/负", "B3−B1", "B3−B2"],
                 [[name, *(pct(rate(name,a)["final_success"]) for a in ARMS), effect(x),
                   f"{x['wins']}/{x['losses']}", effect(contrast(name,"B1")), effect(contrast(name,"B2"))]
                  for name in names for x in [contrast(name)]]),
           "### 曾达成与最终维持",
           "每格按 B0 / B3 排列。曾达成和终局丢失报告局数，后者指曾达成但终局失败。"
           "首次与首次耗时对曾达成局求均值，持续达成取最后一段连续成功的首块，对终局成功局求均值。"
           "两臂的条件均值可来自不同种子，配对效率另列。",
           table(["任务 / 层", "曾达成", "终局丢失", "首次块", "持续块", "物理秒", "端到端秒", "夹爪闭合", "思考轮"],
                 [[name, *(f"{fmt(a[k])} / {fmt(b[k])}" for k in
                           ("ever", "lost", *TIMES[:6]))] for name in names
                  for a,b in [(rate(name,"B0"), rate(name,"B3"))]]),
           "### 恢复、重复失败与原生进度",
           "重复失败采用可观测的粗略代理。两臂都失败，且左右夹爪闭合次数分别相同、主导臂相同。"
           "某臂位移路径长超过另一臂 1.5 倍时记为该臂主导，否则记为双臂。"
           "分母为 B0 失败局。这个统计无法定位失败原因，也不能判定实际抓持是否成功。",
           table(["任务 / 层", "B0 失败", "B3 恢复", "恢复 %", "共同失败", "重复代理", "重复 %"],
                 [[name, x["wins"]+x["neither"], x["wins"], pct(x["recovery_rate"]), x["neither"], x["repeated"],
                   pct(x["repeat_among_control_failures"])] for name in names for x in [contrast(name)] if x["tier"] == 1]),
           "原生评测器暴露的终局进度均值仅用于评测。不同任务的计数单位有别。" if progress else
           "没有取得可汇总的原生进度字段。",
           table(["任务", "字段", *ARMS], [[r["task_id"], r["metric"], *(fmt(r[a]) for a in ARMS)]
                                       for r in progress]) if progress else "",
           "### 共同成功上的配对效率",
           "Δ 取 B3 减 B0，只含同任务同种子都终局成功的局，负值表示更早或更少。"
           "单独列出 B3 恢复局的首次达成块均值。— 表示无对应样本。"
           "首次端到端秒包含检索和开局预填，物理秒来自仿真时钟，二者不可相加。"
           "共同成功受臂别影响，不能据此推出全部场景都更快。",
           table(["任务 / 层", "配对 n", "Δ首次块", "Δ持续块", "Δ物理秒", "Δ端到端秒", "Δ闭合", "Δ思考轮", "恢复局首次块"],
                 [[name, x["both"], *(fmt(x[k]) for k in TIMES[:6]), fmt(x["recovered_first"])]
                  for name in names for x in [contrast(name)]]),
           "### Tier 3 非劣效",
           "预设界值为 −5 pp。按同种子成败差的双侧 95% 保守区间下界 ≥ −5 pp 判定。"
           "逐任务对独赢和独输概率分别作 Clopper–Pearson 二项反演，Bonferroni 同时覆盖两项，"
           "以独赢下界减独输上界作为差值下界。层级对三项任务的六个概率同时覆盖，再等权平均。"
           "配对 bootstrap 作为敏感性分析。若所有对都同分，重采样区间会退化为零宽，"
           "此时 20 个种子不足以排除新场景中的退化。未通过非劣效也不能单独证明实际劣于基线。",
           table(["任务 / 层", "相对 B0", "Δ 及 bootstrap 95%", "保守 95% (pp)", "非劣效"],
                 [[x["group"], x["arm"], effect(x), f"[{pct(x['cp_lo'])}, {pct(x['cp_hi'])}]",
                   "通过" if x["ni_pass"] else "未通过"] for x in pairs if x["tier"] == 3 and x["ref"] == "B0"])]

    same = sum(r["same_order"] for r in controls)
    ok = sum(r["random_count_match"] and r["outcome_match"] for r in controls)
    writer_count = len(opportunities(support))
    out += ["## 二　机制和证据审查",
            f"共有 {writer_count} 个支持局符合本层入库规则，实际入库 {len(cards)} 张。"
            f"其中 {sum('rewrite_raw' in r for r in support)} 条支持记录从保存的画面、思考与动作摘要重新写卡，"
            "未重复执行物理交互。查询使用最终卡片，每局至多一张。观察结果由官方成败和首次达成块填写。"
            "冻结 Ora 在独立、关闭思考模式的对话中使用任务、三视角初帧、终局画面、真实思考摘录和可观测运动摘要。"
            "卡中的动作是意图与夹爪统计。场景描述和建议来自模型，建议的有效性未经这局独立验证。"
            "最终卡片的 stage 为候选检查阶段，未识别时回退到 verification。检索只转入结果、阶段、适用条件和待检查的问题。"
            "旧场景描述和动作意图留在原卡中。若无合格卡，前缀留空，该局照常计分。"
            "支持采样时发现搜索目标会变化。首次写卡时，多抽屉的 18 个失败局仅 4 张留存，"
            "均带有旧物品。正式查询前对搜索物品及抽屉位置做角色归一化，从原局观测重写。"
            "该任务的旧库保存在 banks/before-search-rewrite。在线使用相同的可变指令处理规则。",
            table(["层", "任务", "官方预算", "支持成功/20", "可写", "成功卡", "失败卡", "写卡 ms/次"],
                  audit(support,tasks)),
            "### 注入通路检查",
            *channel_audit(sanity, recheck),
            "### 检索对照与代价",
            f"B2 对 B3 的卡数和结果构成有 {ok}/{len(controls)} 对匹配。平均重合 "
            f"{avg(r['overlap'] for r in controls):.2f} 张，有 {same} 对的 ID 和顺序完全一致，"
            f"{sum(r['same_prefix_B2_B3'] for r in controls)} 对实际注入文本相同。"
            f"B1、B2 相对 B3 的平均绝对长度差为 {avg(r['generic_length_gap'] for r in controls):.1f}、"
            f"{avg(r['random_length_gap'] for r in controls):.1f} token。所有查询中前缀最长 "
            f"{max(r['prefix_tokens'] for r in query)} token。"
            f"B3 与 B0 的开局自主文本完全相同有 {sum(r['same_opening'] for r in controls)} 对。"
            "初始文本改变不能证明模型使用了正确经验。B2 共用 B3 的结果比例，比较主要检验在相同构成下的卡片选择价值。",
            table(["臂", "有前缀局", "直接闭合", "复核通过", "前缀 token", "检索 ms", "前填 ms", "思考 token", "总块", "每局秒"],
                  [[a, *(rate("All",a)[k] for k in ("prefix_used","immediate_closes","clean_openings")),
                    *(fmt(rate("All",a)[field]) for field in
                         ("prefix_tokens","retrieval_ms","prefill_ms","reasoning_tokens","total_chunks","wall_s"))]
                   for a in ARMS]),
            "表中前三项为各臂 180 局内计数，其余为单局均值。墙钟从首帧就绪计到执行结束，包含前填，不含场景重置和局后写卡。"
            "终局时间受官方预算、生成长度和同卡并发影响。"
            "原生早停很少时，即使大幅提前达成，仍可能继续执行并丢掉成功。"
            "夹爪闭合取可见开度越过 0.5 的开→闭次数，没有使用接触真值。",
            "### 可追溯样例",
            "固定选择三项通路检查任务中首个有命中的查询种子，展示首张命中卡和新生成文本的开头。"
            "两个开局均来自同场景独立运行，省略号表示节选。",
            *examples(support, query, sanity or recheck),
            "## 三　统计口径和限制",
            "主分析固定九项任务和本次支持库。每项任务有 20 对同种子观测。层和全体成功率对任务等权。"
            "按种子列联合重采样 20,000 次，保留跨任务同编号、同场景的臂间配对，"
            "NumPy 随机种子 20261224。区间取 2.5% 和 97.5% 分位。"
            "条件效率按共同成功对加权，重采样时跳过没有共同成功的抽样。"
            "各任务的五组差值另报双侧精确 McNemar 检验及跨 45 项的 Holm 校正。"
            "区间逐项报告，不校正多重比较。没有对支持库重新抽样，无法量化换库方差。",
            "三层同时改变任务类别和卡片筛选方式，不能仅凭层间差异归因于成功或失败经验。"
            "各臂来自同一冻结检查点，推理、注入和动作控制共享执行环境。"
            "检索与随机卡片过于相似时，对二者的区分能力有限。"
            "进度只用于离线报告，二元成功与首次达成时刻只在允许写卡的局结束后用于生成。",
            f"支持、两轮通路检查和查询共 {len(support)+len(sanity)+len(recheck)+len(query)} 次物理交互，复位通过 "
            f"{sum(r['reset'] for r in support+sanity+recheck+query)} 次。逐局记录包括提交号、任务、种子与 Amax 相对路径。"]
    return out


def online_text(rows, curves, growth, tasks):
    b3 = [r for r in rows if r["arm"] == "B3"]
    all_tasks = next(r for r in growth if r["group"] == "All")
    layer = {(r["group"],r["episode"]): r for r in curves}
    return [
        "## 四　独立在线流",
        "重新从空库开始。每项任务在 3000–3019 上执行 20 局，B3 只可访问本流先前已结束局，"
        "B0 永不读写。与冻结支持库的样本、成绩和时间分开。"
        f"在线 B3 共写入 {sum(bool(r.get('card')) for r in b3)} 张，"
        f"B3 与 B0 的平均成功率差为 {pct(all_tasks['delta_mean'])} pp，"
        f"从前五局到后五局的增长差为 {pct(all_tasks['delta_growth'])} pp。"
        "种子难度和经验积累共同随局序改变。每任务只有一条连续轨迹，"
        "前后段对比为描述性结果，无法估计重复流的波动，也不把 20 个局序当作独立复制。",
        table(["任务 / 层", "B0 前5 %", "B0 后5 %", "B3 前5 %", "B3 后5 %", "平均差 pp", "增长差 pp"],
              [[r["group"], *(pct(r[k]) for k in
                ("B0_early","B0_late","B3_early","B3_late","delta_mean","delta_growth"))] for r in growth]),
        "逐局曲线中各层和全体都按 B0 / B3 成功率（%）排列。层级单点来自三项任务，全体来自九项任务。",
        table(["局序", "种子", "Tier 1", "Tier 2", "Tier 3", "全体", "B3 平均卡数"],
              [[i, 2999+i, *(f"{pct(layer[t,i]['B0'])} / {pct(layer[t,i]['B3'])}"
                             for t in ("Tier 1","Tier 2","Tier 3","All")), fmt(layer["All",i]["cards_read"])]
               for i in range(1,21)]),
        f"在线局复位通过 {sum(r['reset'] for r in rows)}/{len(rows)}。"
        "在线分任务、分层逐局轨迹和窗口汇总分别见 online_curve.csv 与 online_growth.csv。"]


def report(root: Path, out: Path, online=False):
    from .experience_bank import TIERS

    out.mkdir(parents=True, exist_ok=True)
    support, superseded = overlay_support(read(root, "support"),
                                          read(root, "rewrite") + read(root, "rewrite-missing"))
    sanity, recheck, query = (read(root, s) for s in ("sanity", "recheck", "query"))
    means, pairs = primary(query, TIERS)
    controls, progress = diagnostics(query, TIERS)
    pages = markdown(root, support, sanity, recheck, query, TIERS, means, pairs, controls, progress)
    write(out, "means", means)
    write(out, "paired", pairs)
    write(out, "controls", controls)
    write(out, "progress", progress)
    # Opening-only diagnostics submit no control, hence have no success or efficiency score.
    columns = ("task_id", "seed", "sha", "raw", "reset", "first_action", "opening_think", "opening_clean")
    write(out, "opening", [{k: r[k] for k in columns} for r in read(root, "opening")])
    sources = dict(support=support, sanity=sanity, recheck=recheck, query=query)
    if online:
        rows = read(root, "online")
        curves, growth = online_series(rows, TIERS)
        pages += online_text(rows, curves, growth, TIERS)
        write(out, "online_curve", curves)
        write(out, "online_growth", growth)
        sources["online"] = rows
    for name, part in sources.items():
        fields = COLUMNS + (("opening_think", "prefix") if name in ("sanity", "recheck") else ())
        write(out, name, [{k:r.get(k) for k in fields} for r in part])
    write(out, "cards", [export_card(r) for part in sources.values() for r in part if r.get("card")])
    write(out, "cards_initial", [export_card(r) for r in superseded if r.get("card")])
    commits = sorted({r[k] for part in sources.values() for r in part for k in ("sha", "rewrite_sha") if r.get(k)})
    pages.extend(["## 证据索引",
                  "运行提交 " + "、".join(commits) + "。Amax 根目录 " + str(root) + "。"
                  "原始逐局 JSON 见各 CSV 的 raw 字段，任务库见 banks/support-v2 和 banks/online，初检库 banks/support 永久保留。"
                  "模型使用 models/bf16-88b95839，仿真使用 sim-v1/abc-rigor。",
                  "[CSV 明细](evidence/icl_v1/) 中，means 为原始均值，paired 为按臂配对的成功率差和共同成功对的效率差，"
                  "controls 为匹配与逐种子结果，progress 为原生进度，cards 为实际入库文本。"
                  "cards_initial 是重写前的历史版本，不能与最终卡相加。support 通过 raw 与 rewrite_raw 对照原局和改写记录。"
                  "opening 是相同九个场景的原生首轮诊断，未执行动作，不计入成绩。"
                  "sanity 和 recheck 分别记录两轮通路检查，保留原始开局文本、日志判定和复核判定。"
                  "CSV 中成功率及其差值以 1 为满分。"
                  "实现见 [调度和逐块记录](icl/lifelong_runner.py)、[经验库](icl/experience_bank.py)、"
                  "[写卡](icl/experience_writer.py)、[检索](icl/experience_retriever.py)、"
                  "[思考前填](icl/cot_injector.py) 和 [统计](icl/report.py)。"])
    (out / "ICL_V1_RESULTS.md").write_text("\n\n".join(filter(None, pages)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--online", action="store_true")
    report(**vars(parser.parse_args()))
