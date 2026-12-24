"""Phase 5 paired analyses. Read committed episode JSON and trainer summaries only."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from .protocol import LEARN, manifest, result_file


TRAIN = tuple(f"T{i}" for i in range(1, 7))
GUARD = ("G1", "G2")
HELD = ("U1", "U2", "U3", "U4")
ARMS = dict(A0="FreshOra", A1="FrozenExp", A2="OnlineRFT", A3="OursNoFail", A4="OursFull")
CHANNELS = ("think", "done", "action")
WINDOWS = ("ep1", "ep2_5", "ep6_10", "all", "growth", "slope")
FIELDS = """arm stage split task suite name seed policy_seed draw stream ep success done chunks budget
            wall_s model_ms model_after_open_ms model_after_open_chunks retrieval_ms prefix_tokens
            n_pos n_neg hits_pos hits_neg conflicts history_size hit_ids hit_scores token_limit prompt_updates
            reset kv_layers gdn_layers peak_gib sha abc checkpoint before after ordinal prototype raw""".split()


def load(root, arms):
    """Read the exact matched design without dropping missing seeds or imputing failures."""
    rows, fits = [], []
    for arm in arms:
        for key in manifest(arm):
            path = result_file(root, key)
            item = json.loads(path.read_text())
            if any(item[k] != v for k, v in key.items()):
                raise ValueError(f"Episode differs from paired manifest at {path}")
            item["raw"] = str(path.relative_to(root))
            rows.append({k: item.get(k) for k in FIELDS})
        if arm in LEARN:
            fits.extend(json.loads((root / arm / task / "train.json").read_text()) for task in TRAIN)
    return rows, fits


def write(out, filename, records):
    with (out / (filename + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in records for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def panel(rows):
    m = {(r["arm"], r["stage"], r["task"], r["seed"]): r for r in rows if r["split"] == "eval"}
    h = {(r["arm"], r["task"], r["stream"], r["ep"], r["seed"]): r for r in rows if r["split"] == "held"}
    return m, h


def paired(values, size=20, reps=20000):
    """Resample aligned seed columns or whole 10-episode streams within each fixed task."""
    x = np.asarray(values, dtype=float).reshape(-1, size)
    rng = np.random.default_rng(20261224)
    samples = np.mean([group[rng.integers(size, size=(reps, size))].mean(1) for group in x], axis=0)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    w, l = int(np.sum(x > 1e-10)), int(np.sum(x < -1e-10))
    p = min(1., sum(math.comb(w + l, i) for i in range(min(w, l) + 1)) * 2. / 2 ** (w + l))
    return dict(n=x.size, estimate=float(x.mean()), lo=float(lo), hi=float(hi),
                wins=w, ties=x.size-w-l, losses=l, sign_p=p)


def contrasts(arms):
    return [(a, "A0") for a in arms if a != "A0"] + [("A4", b) for b in arms if b not in ("A0", "A4")]


def final_eval(arm):
    return 1 if arm == "A0" else 6


def evaluate(m, arms):
    # FreshOra is evaluated once. Compare each stage against that same empirical vector.
    def scores(arm, stage, tasks):
        return np.array([[m[arm, stage, t, s]["success"] for s in range(2000, 2020)] for t in tasks], float)

    fresh = scores("A0", 1, TRAIN)
    matrix, metrics, pairs = [], {}, {}
    for a in arms:
        final = final_eval(a)
        r = np.stack([scores(a, k, TRAIN) for k in range(1, final + 1)])
        g = scores(a, final, GUARD)
        for k, tasks in enumerate(r, 1):
            row = dict(arm=a, stage=k, reuse_for="T1-T6" if a == "A0" else "",
                       **dict(zip(TRAIN, tasks.mean(1))))
            row["seen_avg"] = tasks[:k].mean() if a != "A0" else None
            row["all_avg"] = tasks.mean()
            row.update(dict(zip(GUARD, g.mean(1) if k == final else [None, None])))
            row["guard_avg"] = g.mean() if k == final else None
            matrix.append(row)
        metrics[a] = dict(zip(TRAIN, r[-1]))
        metrics[a].update(zip(GUARD, g))
        metrics[a].update(Avg=r[-1].mean(0), Guard=g.mean(0))
        if a == "A0":
            continue
        i = np.arange(5)
        metrics[a].update(
            FWT=(r[i, i+1] - fresh[i+1]).mean(0),
            BWT=(r[5, i] - r[i, i]).mean(0),
            Forgetting=np.mean([r[j + r[j:5, j].mean(1).argmax(), j] - r[5, j] for j in i], axis=0),
        )
    for a, b in contrasts(arms):
        for name, x in metrics[a].items():
            # For a fixed policy the change is zero by definition, not a repeated measurement.
            pairs[a, b, name] = paired(x - metrics[b].get(name, 0.))
    return matrix, metrics, pairs


def heldout(h, arms):
    scores, curves, pairs, stream_rows = {}, [], {}, []
    x = np.arange(1, 11) - 5.5
    for a in arms:
        y = np.array([h[a, t, i // 10 + 1, i % 10 + 1, 3000 + i]["success"]
                      for t in HELD for i in range(30)], float).reshape(4, 3, 10)
        for j, task in enumerate((*HELD, "U")):
            z = y[j] if j < 4 else y.reshape(12, 10)
            v = dict(ep1=z[:, 0], ep2_5=z[:, 1:5].mean(1), ep6_10=z[:, 5:].mean(1),
                     all=z.mean(1), growth=z[:, 5:].mean(1) - z[:, 0], slope=z @ x / (x @ x))
            scores[a, task] = v
            curves.append(dict(arm=a, task=task, n_streams=len(z), **{k: u.mean() for k, u in v.items()},
                               **{f"episode_{i+1}": val for i, val in enumerate(z.mean(0))}))
            if j < 4:
                for i in range(3):
                    stream_rows.append(dict(arm=a, task=task, stream=i+1, **{k: u[i] for k, u in v.items()}))
    for a, b in contrasts(arms):
        for task in (*HELD, "U"):
            for name in WINDOWS:
                delta = scores[a, task][name] - scores[b, task][name]
                # The same numeric seed sequence is reused across tasks. Check its influence.
                omit = [np.delete(delta.reshape(-1, 3), j, axis=1).mean() for j in range(3)]
                pairs[a, b, task, name] = dict(**paired(delta, 3), omit_min=min(omit), omit_max=max(omit))
    return curves, stream_rows, scores, pairs


def ratio(n, d):
    return n / d if d else None


def corr(x, y):
    return np.corrcoef(x, y)[0, 1] if np.std(x) and np.std(y) else None


def behavior(rows, arms):
    """Conflicts follow failure. Relate them to the next outcome only in serial held streams."""
    records = []
    for a in arms:
        src = [r for r in rows if r["arm"] == a]
        for split, stage in sorted({(r["split"], r["stage"]) for r in src}):
            batch = [r for r in src if r["split"] == split and r["stage"] == stage]
            for task in ["all"] + sorted({r["task"] for r in batch}):
                part = [r for r in batch if task == "all" or r["task"] == task]
                v1 = [r for r in part if r["suite"] == "v1"]
                bad = sum(r["done"] and not r["success"] for r in v1)
                success = [r["success"] for r in part]
                used = [r["prefix_tokens"] > 0 for r in part]

                def total(k):
                    return sum(r[k] for r in part)

                nxt = None
                if split == "held":
                    prev = {(r["task"], r["stream"], r["ep"]): r["conflicts"] for r in part}
                    later = [r for r in part if r["ep"] > 1]
                    nxt = corr([prev[r["task"], r["stream"], r["ep"]-1] for r in later],
                               [r["success"] for r in later])
                records.append(dict(
                    arm=a, split=split, stage=stage, task=task, n=len(part), successes=sum(success),
                    success_rate=np.mean(success), mean_chunks=np.mean([r["chunks"] for r in part]),
                    v1_n=len(v1), v1_premature=bad, v1_premature_rate=ratio(bad, len(v1)),
                    v1_false_among_done=ratio(bad, sum(r["done"] for r in v1)),
                    failed_no_done=sum(not r["success"] and not r["done"] for r in part),
                    token_limits=sum(bool(r["token_limit"]) for r in part),
                    wall_s=total("wall_s"), ms_per_chunk=ratio(total("model_ms"), total("chunks")),
                    post_open_ms=ratio(total("model_after_open_ms"), total("model_after_open_chunks")),
                    retrieval_ms=total("retrieval_ms") / len(part), hit_rate=np.mean(used),
                    prefix_tokens=total("prefix_tokens") / len(part),
                    hits_pos=total("hits_pos"), hits_neg=total("hits_neg"),
                    max_pos=max(r["n_pos"] for r in part), max_neg=max(r["n_neg"] for r in part),
                    conflicts=total("conflicts"), r_hit_success=corr(used, success),
                    r_prefix_success=corr([r["prefix_tokens"] for r in part], success),
                    r_prev_conflict_success=nxt))
    return records


def failure_pairs(m, h, arms):
    """Trace every discordant final evaluation or held-out outcome to both original records."""
    records = []
    for a, b in contrasts(arms):
        for panel_rows in (m, h):
            for (arm, *key), r in panel_rows.items():
                if arm != a or (panel_rows is m and r["stage"] != final_eval(a)):
                    continue
                if panel_rows is m:
                    key[0] = final_eval(b)
                other = panel_rows[(b, *key)]
                if other["success"] == r["success"]:
                    continue
                loss, win = (other, r) if r["success"] else (r, other)
                mode = ("token_limit" if loss["token_limit"] else "premature_done" if loss["done"]
                        else "budget_exhausted" if loss["chunks"] >= loss["budget"] else "other")
                records.append(dict(arm=a, control=b, task=r["task"], seed=r["seed"], split=r["split"],
                                    losing_arm=loss["arm"], mode=mode, loss=loss["raw"], win=win["raw"]))
    return records


def decide(arms, pairs, scores, held_pairs, fits, rows):
    """Apply the stage transition only to the completed core comparison."""
    core = {"A0", "A2", "A4"}
    p0 = pairs["A4", "A0", "Avg"]
    p2 = pairs["A4", "A2", "Avg"]
    guard = pairs["A4", "A0", "Guard"]
    train = [r for r in fits if r["arm"] in core]
    conditions = {
        "T1–T6 最终平均相对 A0 的配对区间下限大于零": p0["lo"] > 1e-10,
        "T1–T6 最终平均高于 A2": p2["estimate"] > 1e-10,
        "G1–G2 平均较 A0 退化不超过 5 pp": guard["estimate"] >= -0.05 - 1e-10,
        "A4 留出流平均斜率为正，后五局高于首局":
            scores["A4", "U"]["slope"].mean() > 1e-10 and scores["A4", "U"]["growth"].mean() > 1e-10,
        "A4 后五局水平及相对首局增长均超过 A0 和 A2":
            all(held_pairs["A4", b, "U", n]["estimate"] > 1e-10 for b in ("A0", "A2") for n in ("ep6_10", "growth")),
        "A2 与 A4 的 T1 每步动作 KL 均低于 0.08":
            all(r["action_kl_healthy"] for r in train if r["stage"] == 1),
        "各阶段都有更新，三通道平均 KL 有限且低于 ln 2":
            all(r["n_steps"] > 0 and all(x is not None and math.isfinite(x) and x < math.log(2)
                                        for x in (r["kl_"+c] for c in CHANNELS)) for r in train),
        "所有核心臂均通过逐局复位校验，前缀不超过 220 token":
            all(r["reset"] and r["prefix_tokens"] <= 220 for r in rows if r["arm"] in core),
    }
    return dict(advance=all(conditions.values()), reasons=[k for k, ok in conditions.items() if not ok],
                criteria={k: bool(v) for k, v in conditions.items()}, arms=arms,
                target_20pp=p0["estimate"] >= 0.20 - 1e-10)


def number(x, scale=1., places=1):
    return "—" if x is None else f"{x * scale:.{places}f}"


def pct(x):
    return number(x, 100)


def effect(stats):
    return f"{100 * stats['estimate']:+.1f} [{pct(stats['lo'])}, {pct(stats['hi'])}]"


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def loss_counts(failures):
    for split in ("eval", "held"):
        for arm in ("A4", "A2"):
            counts = Counter(r["mode"] for r in failures
                             if r["arm"] == "A4" and r["control"] == "A2"
                             and r["split"] == split and r["losing_arm"] == arm)
            yield [split, arm, sum(counts.values()), counts["premature_done"], counts["budget_exhausted"],
                   counts["token_limit"], counts["other"]]


def adjust_sign_tests(stats):
    """Holm correction across all exploratory paired sign tests in this report."""
    running = 0.
    for i, rec in enumerate(sorted(stats, key=lambda r: r["sign_p"])):
        running = min(1., max(running, rec["sign_p"] * (len(stats) - i)))
        rec["holm_p"] = running


def markdown(root, arms, rows, fits, matrix, metrics, pairs, scores, hp, diag, failures, decision):
    level = "Stage 2 五臂" if "A1" in arms else "Stage 1 三臂"
    desc = "、".join(f"{a} {ARMS[a]}" for a in arms)
    sources = sorted({r["sha"] for r in rows})
    tasks = {r["task"]: f"{r['suite']}/{r['name']}" for r in rows}
    counts = Counter((r["arm"], r["split"]) for r in rows)
    out = [f"# Fast–Slow Experiential Lifelong ROMA · {level}实测",
           "## 主要结论",
           f"A4 最终六任务平均成功率 **{pct(metrics['A4']['Avg'].mean())}%**。"
           f"相对 A0 为 **{effect(pairs['A4','A0','Avg'])} pp**，"
           f"相对 A2 为 **{effect(pairs['A4','A2','Avg'])} pp**。"
           f"预设的 +20 pp 目标{'达到' if decision['target_20pp'] else '未达到'}。"
           f"两项护栏平均相对 A0 为 {effect(pairs['A4','A0','Guard'])} pp。",
           f"A4 留出任务后五局减首局为 {effect(paired(scores['A4','U']['growth'], 3))} pp。"
           f"扣除 A2 同一批种子上的变化后为 **{effect(hp['A4','A2','U','growth'])} pp**，"
           f"扣除 A0 后为 **{effect(hp['A4','A0','U','growth'])} pp**。"
           "每条曲线都随种子难度变化，即使完全冻结的 A0 也可能有斜率。"]
    if "A1" in arms:
        out.append(f"A4 相对 A1 的留出增长差为 {effect(hp['A4','A1','U','growth'])} pp，"
                   f"相对 A3 为 {effect(hp['A4','A3','U','growth'])} pp。"
                   "A4 与 A3 同时改变了失败库、修订和对比损失，无法识别三者各自作用。")
    elif decision["advance"]:
        out.append("核心指标支持进入 A1 与 A3 消融。这个判断用于分配后续算力，不能替代独立复验。")
    else:
        out.append("**暂缓 Stage 2，先复核以下结果。**\n\n" +
                   "\n".join("- " + reason for reason in decision["reasons"]))

    out += ["## 1　未见种子的最终成功率",
            "评测臂包括 " + desc + "。每臂每任务 20 个种子，表中每项均为百分比，差值和 95% 配对区间均为百分点。"
            "Avg 只含 T1–T6，Guard 只含 G1–G2。冻结的 A0 只测一次，所有轮次和最终差值均复用这 160 局。",
            table(["任务", *arms, "A4 − A0", "A4 − A2"],
                  [[t, *(pct(metrics[a][t].mean()) for a in arms), effect(pairs["A4","A0",t]),
                    effect(pairs["A4","A2",t])] for t in (*TRAIN, "Avg", *GUARD, "Guard")]),
            "另列 12 项任务的等权均值。T 和 G 使用各臂最终评测，U 使用连续流。"
            "该混合均值只用于概览，不作为跨局学习证据。",
            table(["臂", "T (%)", "G (%)", "U (%)", "12 项等权 (%)"],
                  [[a, pct(t), pct(g), pct(u), pct((6*t+2*g+4*u)/12)] for a in arms
                   for t, g, u in [(metrics[a]["Avg"].mean(), metrics[a]["Guard"].mean(), scores[a,"U"]["all"].mean())]]),
            "## 2　顺序迁移与遗忘",
            table(["臂", "Avg (%)", "FWT (pp)", "BWT (pp)", "遗忘 (pp)"],
                  [[a, *(pct(metrics[a][k].mean()) if k in metrics[a] else "—"
                         for k in ("Avg", "FWT", "BWT", "Forgetting"))] for a in arms]),
            "记 R(k,j) 为完成 Tk 后在 Tj 上的成功率。FWT 对 j=2…6 平均 R(j−1,j) 与同任务 A0 固定分数的差。"
            "BWT 对 j=1…5 平均 R(6,j)−R(j,j)。遗忘用第 j 到第 5 轮的历史峰值减最终成绩，负值表示超过此前最好成绩。"
            "遗忘区间条件于观测峰值所在轮次。A0 没有训练轮次，配对变化量以固定零为参照。"
            "其余臂只在 T6 后测护栏，未测单元格用 — 标出。",
            table(["臂", "完成", *TRAIN, "已学均值", *GUARD],
                  [[r["arm"], "T1–T6 共用" if r["reuse_for"] else "T"+str(r["stage"]),
                    *(pct(r[t]) for t in (*TRAIN, "seen_avg", *GUARD))]
                   for r in matrix]),
            "## 3　留出任务冻结权重后的跨局曲线",
            "每任务 3 条连续流，每条 10 个不同种子。U 行汇总 12 条流。增长取后五局均值减首局，"
            "斜率取逐流十个二值分数对局序的最小二乘斜率并等权平均，单位为 pp/局。",
            table(["任务", "臂", "Ep 1 (%)", "Ep 2–5 (%)", "Ep 6–10 (%)", "全部 (%)", "增长 (pp)", "斜率"],
                  [[t, a, *(pct(scores[a,t][k].mean()) for k in WINDOWS)] for t in (*HELD, "U") for a in arms]),
            "### 留出任务配对差",
            table(["对照", "Ep 1", "Ep 2–5", "Ep 6–10", "增长差", "斜率差"],
                  [[f"A4 − {b}", *(effect(hp["A4",b,"U",k]) for k in ("ep1", "ep2_5", "ep6_10", "growth", "slope"))]
                   for b in arms if b != "A4"]),
            "同一编号的种子流在四个任务重复使用。轮流去掉其中一组种子流，A4 相对 A2 的增长差范围为 "
            f"{pct(hp['A4','A2','U','growth']['omit_min'])} 至 {pct(hp['A4','A2','U','growth']['omit_max'])} pp。"
            "首局只有 12 次观测，单条流的首局成败即可移动总体首局均值 8.3 pp。"]

    d = {(r["arm"], r["split"], r["stage"]): r for r in diag if r["task"] == "all"}
    compare = [d[a, "eval", final_eval(a)] for a in arms] + [d[a, "held", 6] for a in arms]
    out += ["## 4　行为与开销",
            "eval 取最终 T 与 G，held 取 U。v1 误停记为报告 done 但任务失败，分母分别为 v1 全局和发出 done 的局。"
            "模型耗时按总毫秒除以实际动作块计，包含规划和终止开销。开局后耗时仅计首次动作之后的动作块。检索按局计。",
            table(["臂", "集", "误停/全部", "误停/全部 %", "误停/done %", "模型 ms/块",
                   "开局后 ms/块", "检索 ms/局", "平均块数"],
                  [[r["arm"], r["split"], f"{r['v1_premature']}/{r['v1_n']}", pct(r["v1_premature_rate"]),
                    pct(r["v1_false_among_done"]), *(number(r[k]) for k in
                    ("ms_per_chunk", "post_open_ms", "retrieval_ms", "mean_chunks"))] for r in compare]),
            "误停标签同时包含判断错误和执行未达标。单次前填方案没有逐块候选重排，但 KV 长度、LoRA、"
            "动作块数、思考长度和同卡并发仍会影响观测延迟。",
            f"最终评测中 A4 相对 A0 的模型耗时差为 "
            f"{d['A4','eval',6]['ms_per_chunk'] - d['A0','eval',1]['ms_per_chunk']:+.1f} ms/块，"
            f"相对 A2 为 {d['A4','eval',6]['ms_per_chunk'] - d['A2','eval',6]['ms_per_chunk']:+.1f} ms/块。"
            f"评测与留出阶段共计 {sum(r['token_limits'] for r in diag if r['split'] != 'collect' and r['task'] == 'all')} "
            "局触发原生上下文上限，作为失败保留。",
            "### 经验与结果",
            table(["臂", "集", "非空前缀 %", "token/局", "正/负命中条数", "正/负原型最大值", "修订次数",
                   "命中与成功 r", "上局修订与本局成功 r"],
                  [[r["arm"], r["split"], pct(r["hit_rate"]), number(r["prefix_tokens"]),
                    f"{r['hits_pos']}/{r['hits_neg']}", f"{r['max_pos']}/{r['max_neg']}", r["conflicts"],
                    number(r["r_hit_success"], places=3), number(r["r_prev_conflict_success"], places=3)]
                   for r in compare]),
            "主评测固定经验库，留出流各自从同一臂的最终训练快照出发。冲突由失败触发，"
            "因此只在连续流中考察上局修订次数与下局成败的 Pearson 相关。常数列或无相邻观测记为 —。"
            "这些相关性受任务难度和轨迹选择混杂，无法直接识别修订的因果贡献。"]
    out += ["## 5　探索收获与慢环",
            "各任务 40 个不同训练种子、每种子 2 次探索。表中为每轮成功局数，分母均为 80。"
            "A0 不探索，其余臂采用相同探索预算。各臂后续探索来自自身策略，成功样本和更新计算量可以不同。",
            table(["臂", *TRAIN], [[a, *(d[a,"collect",i]["successes"] for i in range(1, 7))]
                                  for a in arms if a != "A0"]),
            "正例按局内通道均值训练。思考、路由与后续动作槽的 NLL 权重为 1、1.5、0.5，KL 系数为 0.01、0.03、0.05。"
            "路由包含首个 FSQ 槽和终止判断。每轮完整前向，梯度每两轮截断。"
            "A4 首轮规划优先使用同种子成败对，缺失时采用同任务配对。误停另比较同状态的继续与终止。"
            "DPO 温度系数和对比项权重均为 0.1。任务间只继承 LoRA 权重，AdamW 学习率 1×10⁻⁵，每任务 3 个 epoch。",
            "KL 为当前策略相对基座在完整合法词表上按正例 token 加权的更新前均值，单位 nat/token。DPO 无有效配对时留空。"
            "当前与历史按实际训练条目计，详细损失、耗时和显存见 training.csv。",
            table(["臂", "阶段", "当前", "历史", "配对", "更新步", "KL 思考", "KL 路由", "KL 动作", "DPO"],
                  [[r["arm"], r["stage"], r["n_train"], r["n_history"], r["n_pairs"], r["n_steps"],
                    *(number(r["kl_"+c], places=5) for c in CHANNELS), number(r["dpo"], places=4)] for r in fits]),
            "T1 单步动作 KL 的复核界限为 0.08 nat/token。下表的变化量取第 3 减第 1 个 epoch 的均值。"
            "训练 NLL 降低只能说明更好拟合已采集的成功轨迹。各任务各轮详见 training_epochs.csv。",
            table(["T1 臂", "峰值动作 KL", "末步动作 KL", "ΔNLL 思考", "ΔNLL 路由", "ΔNLL 动作"],
                  [[r["arm"], number(r["max_kl_action"], places=5), number(r["last_kl_action"], places=5),
                    *(number(r["delta_nll_"+c], places=5) for c in CHANNELS)] for r in fits if r["stage"] == 1])]

    out += ["## 6　诊断与解释边界",
            "以下仅计同任务同种子 A4 与 A2 的结果不一致局。失败标签按终止方式划分，"
            "无法据此将规划错误与抓放失误分开。逐局结果索引见 discordant.csv。",
            table(["集", "失败臂", "合计", "误停", "动作预算", "上下文", "其他"], loss_counts(failures))]
    worst = min(TRAIN + GUARD, key=lambda t: pairs["A4","A2",t]["estimate"])
    out.append(f"相对 A2 的最小任务差出现在 {worst}，为 {effect(pairs['A4','A2',worst])} pp。"
               f"留出增长差在 {sum(hp['A4','A2',t,'growth']['estimate'] > 1e-10 for t in HELD)}/4 个任务上为正。"
               f"最终评测 A4 与 A2 的 v1 误停数分别为 {d['A4','eval',6]['v1_premature']} 和 "
               f"{d['A2','eval',6]['v1_premature']}。")
    if d["A4", "held", 6]["hit_rate"] == 0:
        out.append("A4 留出阶段没有成功注入经验，无法检验前缀的使用能力。先检查相似度与检索阈值。")
    elif hp["A4","A2","U","growth"]["lo"] <= 0:
        out.append("A4 已注入经验，但扣除 A2 后的增长区间仍包含零或负值。首局水平、种子难度、"
                   "前缀是否相关和已训练权重的读取能力均可影响结果。最直接的区分方法是冻结同一 A4 检查点和"
                   "相同种子，对照递增经验、固定初始经验和空前缀。")
    if pairs["A4","A2","Avg"]["lo"] <= 0:
        out.append("主任务相对 A2 的区间尚未排除零或负收益，当前结果不能确立复杂方案优于纯在线巩固。")
    out.append("A4 与 A2 同时改变检索、失败样本使用和后续探索分布。即使差异为正，也只能支持整套方案。"
               "单次固定任务顺序无法估计训练随机性和任务排列方差。任务依据历史分数筛选，结论限于这 12 项原生任务。")
    out += ["## 7　统计与可追溯性",
            f"共 {len(rows):,} 条实际交互记录。A0 只计单次固定评测与独立留出流。其余各臂的逐轮评测含末轮 40 局护栏。",
            table(["臂", "探索", "T 与 G 评测", "U 留出"], [[a, counts[a,"collect"], counts[a,"eval"], counts[a,"held"]]
                                                     for a in arms]),
            "同任务同种子配对。主任务对 20 个种子编号整列重采样，保留跨轮和任务的对应关系。"
            "留出部分按任务分层，重采样整条配对流。区间采用 20,000 次百分位 bootstrap，种子 20261224。"
            "三条流的小样本区间离散，零宽区间也不能排除新种子上的差异。"
            "CSV 给出配对单位的胜平负，以及忽略平局的双侧精确符号检验。"
            f"共 {len(pairs)+len(hp)} 项探索性检验，用 Holm 法校正。区间为逐项区间。",
            "Stage 2 触发条件与 +20 pp 目标分开记录。KL 复核线 ln 2 对应几何平均似然比 2，"
            "用于提示人工检查，不能据此单独判定运动退化。",
            table(["Stage 1 判断条件", "观测"], [[k, "满足" if v else "未满足"] for k,v in decision["criteria"].items()]),
            table(["编号", "原生套件 / 任务", "动作块预算"],
                  [[t, tasks[t], next(r["budget"] for r in rows if r["task"] == t)] for t in (*TRAIN, *GUARD, *HELD)]),
            "运行提交 " + "、".join(sources) + "。Amax 原始运行目录 " + str(root) + "。",
            "仿真站使用 sim-v1/layout/ora 的官方套件与 sim-v1/abc-rigor "
            "（254140d84269579b9fda112be17b36b846449931）。复现时需显式使用该 ABC 检出版本，"
            "本项目的套件子模块引用为 48701ce。仿真物理、成功判据和动作块预算沿用官方实现。"
            "任务子集、顺序流和留出协议为本研究设计。",
            "训练使用 1000–1239 六个互斥种子段，主评测为 2000–2019，留出流为 3000–3029。"
            "每局独立复位 24 层 GDN 和 8 层注意力 KV，训练仅更新语言投影 LoRA。"
            "前缀只在开局填入，冻结的指令和图像特征分别占检索权重 0.6 和 0.4。"
            "慢环采用采集时的历史前缀快照并以 15% 概率置空。从第二轮起有历史正例时按每批 25% 回放。",
            "实现见 [rollout.py](exp_roma/rollout.py)、[bank.py](exp_roma/bank.py)、"
            "[trainer.py](exp_roma/trainer.py)、[run_experiment.py](exp_roma/run_experiment.py) 与"
            "[report.py](exp_roma/report.py)。设计见 [Phase 5 规范](PHASE5_EXECUTION_SPEC.md)。",
            "[CSV 明细](evidence/exp_roma/) 含 episodes 逐局原始 JSON 索引、matrix 逐轮转移矩阵、"
            "main 与 main_pairs 最终指标及配对差、held_curves 与 held_streams 留出曲线、held_pairs 留出差值、"
            "behavior 机制统计、training 慢环和 decision 触发条件。CSV 成功率及其差值以 1 为满分。"]
    return "\n\n".join(out) + "\n"


def report(root, out, arms):
    rows, fits = load(root, arms)
    m, h = panel(rows)
    matrix, metrics, pairs = evaluate(m, arms)
    curves, streams, scores, hp = heldout(h, arms)
    adjust_sign_tests([*pairs.values(), *hp.values()])
    diag = behavior(rows, arms)
    failures = failure_pairs(m, h, arms)
    decision = decide(arms, pairs, scores, hp, fits, rows)
    out.mkdir(parents=True, exist_ok=True)
    write(out, "episodes", rows)
    write(out, "matrix", matrix)
    write(out, "main", [dict(arm=a, **{k: x.mean() for k, x in metrics[a].items()},
                             macro12=np.mean([metrics[a][t].mean() for t in TRAIN + GUARD] +
                                             [scores[a,t]["all"].mean() for t in HELD]))
                        for a in arms])
    write(out, "main_pairs", [dict(arm=a, control=b, metric=n, **r) for (a,b,n),r in pairs.items()])
    write(out, "held_curves", curves)
    write(out, "held_streams", streams)
    write(out, "held_pairs", [dict(arm=a, control=b, task=t, metric=n, **r) for (a,b,t,n),r in hp.items()])
    write(out, "behavior", diag)
    write(out, "discordant", failures)
    write(out, "training", [{k: v for k, v in r.items() if k != "epoch_metrics"} for r in fits])
    write(out, "training_epochs", [dict(arm=r["arm"], stage=r["stage"], **epoch)
                                   for r in fits for epoch in r["epoch_metrics"]])
    write(out, "decision", [dict(criterion=k, met=v) for k,v in decision["criteria"].items()])
    doc = markdown(root, arms, rows, fits, matrix, metrics, pairs, scores, hp, diag, failures, decision)
    (out / "EXP_ROMA_RESULTS.md").write_text(doc)
    (out / "decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n")
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", default=["A0", "A2", "A4"], choices=ARMS)
    args = parser.parse_args()
    print(json.dumps(report(args.root, args.out, args.arms), ensure_ascii=False, indent=2))
