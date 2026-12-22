"""Compile CPU probe summaries on Amax without loading images, tensors, or models.

Run with CUDA_VISIBLE_DEVICES="" and a standard library Python under -IBu.
Only completed stats runs are accepted. The output is a Markdown fragment,
small CSVs, and a digest manifest in followup-06-3d-probe/table-<timestamp>.
"""

from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import time


ROOT = Path("/data1/workspace/gaoyuxuan2/ora-runtime/followup-06-3d-probe")
TASKS = {"bar":"拼杆", "cube":"旋转网格", "mug":"挂杯", "tray":"托盘平衡"}
PROBES = {"linear":"线性", "mlp":"MLP"}
LABELS = {
    "bar_yaw_sincos":"杆轴偏航",
    "bar_lane_offset_3d":"杆心相对槽起点",
    "bar_aligned_cls":"杆件平行",
    "cube_slot_offset_3d":"正确槽",
    "cube_nearest_offset_3d":"最近槽",
    "cube_overhang_cls":"足迹越界",
    "mug_peg_rel_3d":"杯柄相对最近钩尖",
    "mug_threaded_cls":"穿柄",
    "ball_tray_offset_2d":"球相对盘心",
    "tray_tilt_deg":"盘面倾角",
    "tray_dz_mm":"左右柄高差",
}
METRICS = {
    "bar":[("bar_yaw_sincos","mae_deg"), ("bar_lane_offset_3d","euclidean_mm"),
           ("bar_aligned_cls","auc"), ("bar_aligned_cls","accuracy")],
    "cube":[("cube_slot_offset_3d","xy_mm"), ("cube_slot_offset_3d","euclidean_mm"),
            ("cube_nearest_offset_3d","xy_mm"), ("cube_nearest_offset_3d","euclidean_mm"),
            ("cube_overhang_cls","auc"), ("cube_overhang_cls","f1")],
    "mug":[("mug_peg_rel_3d","euclidean_mm"), ("mug_threaded_cls","auc"), ("mug_threaded_cls","f1")],
    "tray":[("ball_tray_offset_2d","euclidean_mm"), ("tray_tilt_deg","mae_deg"), ("tray_dz_mm","mae_mm")],
}
NAMES = {"mae_deg":"MAE ° ↓", "mae_mm":"MAE mm ↓", "xy_mm":"XY mm ↓", "euclidean_mm":"3D mm ↓",
         "auc":"AUROC ↑", "accuracy":"准确率 ↑", "f1":"F1 ↑", "balanced_accuracy":"平衡准确率 ↑",
         "f1_negative":"负类 F1 ↑"}
ARMS = {"mean":"均值/先验", "prop":"本体", "vit_global":"ViT 全局", "vit":"ViT 网格",
        "l8_grid":"L8 网格", "l16_grid":"L16 网格", "l28_grid":"L28 网格",
        "l8_last":"L8 末位", "l16_last":"L16 末位", "l28_last":"L28 末位",
        "vggt3":"VGGT 联合", "vggt1":"VGGT 独立", "vggt_best":"VGGT 择优",
        "fusion3":"ViT + 联合", "fusion1":"ViT + 独立", "fusion":"ViT + 择优"}
FOCUS = ("mean", "prop", "vit", "vggt3", "vggt1", "vggt_best", "fusion")
COMP = (("vit","vggt3"), ("vit","vggt1"), ("vit","vggt_best"), ("vit","fusion"), ("vggt1","vggt3"))
LAYERS = ("l8", "l16", "l28")
SCOPES = {"pre_release":"预释放候选", "margin_4mm":"距边界不超过 4 mm"}
CONDITIONS = {"held":"夹持或双柄接触", "inside":"球心投影在盘内", "inside_held":"投影在内且双柄接触"}
EMPTY = "—"


def check_space():
    if shutil.disk_usage(ROOT).free < 200 * 2**30:
        raise RuntimeError("Disk reserve below 200 GiB")
    if time.time() >= float(os.environ.get("PROBE_DEADLINE","inf")):
        raise TimeoutError("Report deadline")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(p):
    assert p.is_relative_to(ROOT) and p.resolve(strict=True)==p
    return p.read_bytes()


def metric_title(label, metric):
    unit = "2D mm ↓" if label=="ball_tray_offset_2d" else NAMES[metric]
    return f"{LABELS[label]} {unit}"


def fmt(v, digits=2, signed=False):
    if v in ("",None):
        return EMPTY
    x = float(v)
    if not math.isfinite(x):
        return EMPTY
    if 0. < abs(x) < .5*10**(-digits):
        return f"{x:+.1e}" if signed else f"{x:.1e}"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def number(r, key, signed=False):
    return fmt(r[key], 3 if r["label"].endswith("_cls") else 2, signed)


def estimate(r, med=False):
    if not r["mean"]:
        return EMPTY
    s = number(r,"mean") + "±" + number(r,"sd")
    return s + " / " + number(r,"median") if med else s


def delta(r, full=False):
    if not r["delta_mean"]:
        return EMPTY
    value = number(r,"delta_mean",True)
    if full:
        value += "±" + number(r,"delta_sd")
    p = fmt(r["paired_p"],4)
    if full:
        p += "/" + fmt(r["fold_p"],4)
    return value + " (" + p + ")"


def count(rows):
    # All arms should have the same seed eligibility, including prior fallback.
    values = {r["n_seeds"] for r in rows}
    if len(values)!=1:
        raise ValueError(f"Different seed coverage across a comparison: {values}")
    return values.pop()


def index(records, fields):
    indexed = {tuple(row[k] for k in fields):row for row in records}
    assert len(indexed)==len(records)
    return indexed


def read_stats():
    data = {name:[] for name in ("summary","pairs","seed_deltas","labels","seeds","selection")}
    runs, histories = {}, []
    for task in TASKS:
        for historic in (False,True):
            folder = ROOT/"stats"/(task+("_history" if historic else ""))
            if historic and not folder.exists():
                continue
            check_space()
            raw = checked(folder/"manifest.json")
            manifest = json.loads(raw)
            original = checked(ROOT/"data"/(task+".jsonl"))
            assert manifest["raw_sha256"] == digest(original)
            if task=="mug":
                assert all(json.loads(line)["labels"]["mug_point"]=="handle_aperture"
                           for line in original.splitlines())
            runs[folder.name] = dict(manifest=digest(raw), input=manifest["raw_sha256"])
            if historic:
                histories.append(task)

            def load(name):
                blob = checked(folder/name)
                assert digest(blob)==manifest["csv_sha256"][name], (folder,name)
                return list(csv.DictReader(io.StringIO(blob.decode("utf-8"))))

            scope = "history" if historic else "all"
            for row in load("labels.csv"):
                data["labels"].append(dict(**row,scope=scope))
            if not historic:
                for row in load("tuning.csv"):
                    if row["arm"] in ("vggt_best","fusion"):
                        data["selection"].append({k:row[k] for k in ("task","probe","label","outer","arm","source")})
            scopes = [scope] + (list(SCOPES) if task=="cube" and not historic else [])
            if not historic:
                scopes.extend(k for k in CONDITIONS if k+"_summary.csv" in manifest["csv_sha256"])
            for current in scopes:
                prefix = "" if current==scope else current+"_"
                for name in ("summary","pairs","seeds","deltas"):
                    if current in CONDITIONS and name in ("seeds","deltas"):
                        continue
                    for row in load(prefix+name+".csv"):
                        assert row["task"]==task and row["probe"] in PROBES
                        if current in CONDITIONS:
                            if name=="summary" and row["arm"] not in FOCUS:
                                continue
                            if name=="pairs" and (row["ref"],row["arm"]) not in COMP:
                                continue
                        if name in ("seeds","deltas"):
                            if (row["label"],row["metric"]) not in METRICS[task]:
                                continue
                            if name=="seeds":
                                if current!="all" or row["arm"] not in FOCUS:
                                    continue
                            elif current=="history":
                                if not (row["ref"].endswith("_promptless") and row["arm"].endswith("_history")):
                                    continue
                            elif current=="all":
                                if (row["ref"],row["arm"]) not in COMP:
                                    continue
                            elif row["ref"]!="vit" or row["arm"] not in ("fusion","vggt_best"):
                                continue
                        dest = "seed_deltas" if name=="deltas" else name
                        data[dest].append(dict(**row,scope=current))
            print("VERIFIED",folder.name,flush=True)
    return data,runs,histories


class Book:
    def __init__(self, data, histories):
        self.data = data
        self.histories = histories
        self.summary = index(data["summary"],("task","scope","label","metric","probe","arm"))
        self.pairs = index(data["pairs"],("task","scope","label","metric","probe","ref","arm"))
        self.lines = []

    def paragraph(self, *text):
        self.lines.extend([*text,""])

    def table(self, names, rows, left=1):
        self.lines.append("|"+"|".join(names)+"|")
        self.lines.append("|"+"|".join("---" if i<left else "---:" for i in range(len(names)))+"|")
        for row in rows:
            assert len(names)==len(row), (names,row)
            self.lines.append("|"+"|".join(map(str,row))+"|")
        self.lines.append("")

    def start(self, title):
        self.paragraph(f"<details><summary>{title}</summary>")

    def end(self):
        self.paragraph("</details>")

    @staticmethod
    def keys(tasks=TASKS, scope="all"):
        for task in tasks:
            for label,metric in METRICS[task]:
                for probe in PROBES:
                    yield task,scope,label,metric,probe

    @staticmethod
    def title(key):
        return metric_title(key[2],key[3]),PROBES[key[4]]

    def score_rows(self, keys, arms, med=False):
        for key in keys:
            scores = [self.summary[key+(a,)] for a in arms]
            yield [*self.title(key),count(scores),*(estimate(r,med) for r in scores)]

    def pair_rows(self, keys, comparisons, full=False):
        for key in keys:
            tests = [self.pairs[key+c] for c in comparisons]
            yield [*self.title(key),count(tests),*(delta(r,full) for r in tests)]

    def overview(self):
        self.paragraph("## 按未见场景评估几何可读性",
                       "",
                       "每项任务按场景种子做 5 折分组交叉验证。每折 8 个种子拟合、2 个种子测试，"
                       "同一局的所有帧始终在同一侧。数值为**有效种子的等权均值 ± 样本标准差**，"
                       "n 为指标有定义的种子数，帧数见标签分布。↓ 越低越好，↑ 越高越好，分类指标取 0 至 1。"
                       "破折号表示无法估计，标准差仅在 n 至少为 2 时报告。")
        self.paragraph("**表征读法**　均值/先验使用训练折的平均标签或正类比例。本体只读当前机器人状态。"
                       "ViT 网格、VGGT 联合与独立都保留每路 4×4 位置。联合将三路图像共同编码，独立将每路单独编码后拼接。"
                       "择优由外折内的两个验证折决定，按任务、标签和探针分别选择。"
                       "ViT + 择优给两组标准化特征等权后做共同降维，检验另一表征能否补充现有读出。"
                       "拼接的增益受样本量、降维和探针容量影响，无法直接推成蒸馏后收益或理论上限。")
        self.paragraph("**指标读法**　向量取逐帧欧氏距离，网格同时报平面误差。"
                       "杆件由二倍角正余弦还原轴向，按 180° 周期取最短角差。分类以 0.5 为阈值。"
                       "杆偏差小于 20° 为正类、至少 70° 为负类，中间角度只参加回归。"
                       "网格与挂杯分别以越界、已穿柄为正类。AUROC 和平衡准确率要求每个测试种子同时有两类，"
                       "正类 F1 只在有正例时定义。纯负种子的误报应结合 summary.csv 的 pooled F1 查看。"
                       "训练只有单类时回退到该折先验。")
        for task, title in TASKS.items():
            self.paragraph(f"### {title}")
            self.table(["目标","探针","n",*(ARMS[a] for a in FOCUS)],
                       self.score_rows(self.keys([task]),FOCUS),2)

    def gains(self):
        self.paragraph("## 视觉互补性与宽基线对照")
        self.paragraph("**差值为正表示改善。** 回归取参照误差减候选误差，分类取候选分数减参照分数。"
                       "前四列均以 Ora ViT 网格为参照，末列用 VGGT 独立编码作参照。"
                       "末列为正意味着同一模型在该指标上联合编码的读出更好，不能单独归因于某个注意力模块。"
                       "括号是逐种子配对差值双侧符号翻转检验的原始 p 值。")
        self.table(["目标","探针","n","联合","独立","择优","ViT + 择优","联合相对独立"],
                   self.pair_rows(self.keys(),COMP),2)
        self.paragraph("外折之间训练集有重叠，逐种子随机翻转的可交换性是额外假设。"
                       "检验未校正多重比较，仅作探索。下面也把同一测试折的差值先取均值，再对折整体翻转。"
                       "完整 5 折时双侧检验的最小 p 值为 0.0625。")
        self.start("展开配对差值、离散度及按折翻转的敏感性分析")
        self.paragraph("每格以改善均值 ± 种子间标准差呈现，括号内依次为按种子和按外折翻转的 p 值。"
                       "折汇总时对有效折等权。单个种子的差值见 seed_deltas.csv。")
        for task, title in TASKS.items():
            self.paragraph("**"+title+"**")
            self.table(["目标","探针","n","择优相对 ViT","拼接相对 ViT","联合相对独立"],
                       self.pair_rows(self.keys([task]),COMP[2:],True),2)
        self.end()

    def layers(self):
        self.paragraph("## 视觉塔到语言层的可读性变化")
        self.paragraph("ViT 全局只保留一个均值向量。网格列从同一观测的视觉 token 按相机和位置池化。"
                       "末位列只读观测预填最后一位 n−1。L8、L16、L28 均在对应完整注意力层之后读取。"
                       "网格与末位拥有不同空间带宽，末位还可利用提示和状态。应优先在同类读出内纵向比较。")
        for kind, arms in (("空间网格",("vit_global","vit","l8_grid","l16_grid","l28_grid")),
                           ("决策位置",("prop","l8_last","l16_last","l28_last"))):
            self.paragraph(f"### {kind}")
            self.table(["目标","探针","n",*(ARMS[a] for a in arms)], self.score_rows(self.keys(),arms),2)
        self.start("展开空间池化与跨层配对检验")
        self.paragraph("各格为改善均值与逐种子双侧 p 值。前两列的候选均为 ViT 网格，后两列比较第 28 层与第 8 层。")
        comps = [("vit_global","vit"),("prop","vit"),("l8_grid","l28_grid"),("l8_last","l28_last")]
        self.table(["目标","探针","n","网格相对全局","网格相对本体","L28 相对 L8 网格","L28 相对 L8 末位"],
                   self.pair_rows(self.keys(),comps),2)
        self.end()

    def history(self):
        self.paragraph("## 同一批观测下的真实历史与孤立预填")
        if not self.histories:
            self.paragraph("没有通过样本和历史前缀校验的完整配对统计。本轮无法判断历史条件下的几何可读性变化。")
            return
        self.paragraph("只比较能重建历史且三种条件都有效的同一子集。三者均读当前动作决策前的 n−1。"
                       "带提示单帧从空缓存重新输入任务提示，无提示单帧重放当前输入并重置位置，真实历史保留此前的文本与递归状态，"
                       "且已发生至少 9 次动作 KV 驱逐。两组差值均以真实历史为候选。"
                       "历史长度、位置偏移和递归状态会一起变化，缺少保留动作 KV 的独立干预，无法据此识别驱逐的因果效应。")
        for task in self.histories:
            rec = json.loads(checked(ROOT/"features"/task/"history.json"))
            counts = Counter(int(x["seed"]) for x in rec["samples"])
            evictions = [int(x["prior_evictions"]) for x in rec["samples"]]
            assert set(counts)==set(range(10))
            self.paragraph(f"**{TASKS[task]}**　共 {sum(counts.values())} 帧，每种子 {min(counts.values())} 至 "
                           f"{max(counts.values())} 帧，过往驱逐 {min(evictions)} 至 {max(evictions)} 次。"
                           "三列读出均为均值 ± 标准差 / 中位，改善列括号为配对 p 值。")
            rows = []
            for key in self.keys([task],"history"):
                for layer in LAYERS:
                    a,b,h = (layer+"_"+suffix for suffix in ("last","promptless","history"))
                    scores = [self.summary[key+(arm,)] for arm in (a,b,h)]
                    tests = [self.pairs[key+(arm,h)] for arm in (a,b)]
                    rows.append([*self.title(key),layer.upper(),count(scores+tests),
                                 *(estimate(r,True) for r in scores),*(delta(r) for r in tests)])
            self.table(["目标","探针","层","n","带提示单帧","无提示单帧","真实历史","相对带提示","相对无提示"],rows,3)

    def fine(self):
        self.paragraph("## 旋转网格的预释放与毫米级边界")
        self.paragraph("两个切片都直接使用全任务折外预测，没有在切片上重新训练。"
                       "预释放候选均在抓持中，且已出现张爪趋势，或到最近格中心的平面距离小于 40 mm 且竖直速度不高于 10 mm/s。"
                       "边界带按正确槽有符号足迹余量的绝对值不超过 4 mm 筛选，包含边界内外两侧及各阶段。"
                       "两个集合可重叠。目标为正确槽和最近槽两种相对位移，以及相对正确槽的越界判定。")
        for scope,title in SCOPES.items():
            info = self.summary["cube",scope,"cube_overhang_cls","accuracy","linear","mean"]
            n, pos = int(info["n_frames"]), int(info["positive"] or 0)
            self.paragraph(f"### {title} · {n} 帧，越界 {pos} 帧")
            if not n:
                self.paragraph("没有可用帧，不能计算该切片的读出误差。")
                continue
            self.table(["目标","探针","n",*(ARMS[a] for a in FOCUS)],
                       self.score_rows(self.keys(["cube"],scope),FOCUS),2)
            self.start("展开"+title+"的中位数与配对差值")
            rows = []
            for key in self.keys(["cube"],scope):
                med = [number(self.summary[key+(a,)],"median") for a in ("prop","vit","vggt_best","fusion")]
                tests = [self.pairs[key+c] for c in COMP[2:4]]
                rows.append([*self.title(key),count(tests),*med,*(delta(r) for r in tests)])
            self.table(["目标","探针","n","本体中位","ViT 中位","择优中位","拼接中位","择优相对 ViT","拼接相对 ViT"],rows,2)
            self.end()

    def appendices(self):
        self.paragraph("## 附录与复核口径")
        self.conditional()
        self.start("展开标签分布、方差与类别计数")
        self.paragraph("统计覆盖任务主样本，标准差与方差分母为有效帧数减一。位移单位 mm，角度单位 °，"
                       "方差为对应单位的平方。正余弦和二元标签无量纲。偏航的绝对轴角列取相对槽轴的锐角。")
        rows = []
        for r in self.data["labels"]:
            if r["scope"]!="all":
                continue
            name, axis = r["label"], r["axis"]
            if name=="bar_yaw_sincos":
                axis = {"0":"sin 2θ","1":"cos 2θ","axial_abs_deg":"绝对轴角 °"}[axis]
            elif name.endswith(("_3d","_2d")):
                axis = "xyz"[int(axis)] + " mm"
            else:
                axis = "0/1" if name.endswith("_cls") else ("°" if name.endswith("_deg") else "mm")
            vals = [format(float(r[k]),".5g") if r[k] else EMPTY for k in ("mean","sd","variance","minimum","maximum")]
            rows.append([TASKS[r["task"]],LABELS[name],axis,r["n"],r["excluded"],r["positive"] or EMPTY,*vals])
        self.table(["任务","目标","分量","帧数","排除","正例","均值","标准差","方差","最小","最大"],rows,3)
        self.end()
        self.start("展开类别不平衡检查")
        self.paragraph("平衡准确率对正负两类召回率等权。负类 F1 只在有负例的种子上计算。"
                       "若大多数帧都越界，较高的正类 F1 可能仅反映先验比例。")
        keys = [(task,"all",name,m,p) for task in TASKS for name,metric in METRICS[task] if metric=="auc"
                for m in ("balanced_accuracy","f1_negative") for p in PROBES]
        self.table(["目标","探针","n",*(ARMS[a] for a in FOCUS)],self.score_rows(keys,FOCUS),2)
        self.end()
        for task,title in TASKS.items():
            self.start("展开"+title+"全部表征的均值、标准差和中位数")
            self.paragraph("回归列的中位数取全部有效折外帧的误差中位数。分类列取有效种子分数中位数。"
                           "固定拼接列分别使用联合或独立 VGGT，择优拼接只按内折 VGGT 单支的表现选来源。")
            for name,metric in METRICS[task]:
                self.paragraph("**"+metric_title(name,metric)+"**")
                rows = []
                for arm in ARMS:
                    a,b = (self.summary[task,"all",name,metric,p,arm] for p in PROBES)
                    rows.append([ARMS[arm],count([a,b]),estimate(a),number(a,"median"),estimate(b),number(b,"median")])
                self.table(["表征","n","线性均值 ± SD","中位","MLP 均值 ± SD","中位"],rows)
            self.end()
        self.start("展开内折选择、统计方法与 CSV 字段")
        self.paragraph("先在拟合种子内按原始坐标做标准化，去掉常数维。以训练 Gram 矩阵做双空间 PCA，"
                       "上限 256 维，再按训练样本平均平方范数归一。低维本体和低秩输入不强行补足维度。"
                       "融合组按各分支有效维数的平方根缩放后等权拼接。每个外折的 8 个训练种子再分两折，各用 4 个训练、4 个验证，"
                       "同样重拟合标准化和 PCA。按种子等权平均物理误差或二元对数损失选择参数，网格以三维距离选参，平面误差作并列报告。")
        self.paragraph("线性组使用 Ridge 或不惩罚截距的 L2 Logistic，正则取 100、10、1、0.1、0.01 或 0.001。"
                       "各标签的 MLP 网络相互独立，一个 256 维隐藏层，LayerNorm、GELU 和 0.2 Dropout。"
                       "全批 AdamW，学习率 0.002，权重衰减 0.001，内折在第 3、8、18、36 轮间选取停止点。"
                       "每种配置只使用一个确定的初始化序列，跨种子标准差不包含多次网络初始化的波动。")
        votes = Counter((r["task"],r["label"],r["probe"],r["source"]) for r in self.data["selection"]
                        if r["arm"]=="vggt_best")
        rows = []
        for task in TASKS:
            for name in dict.fromkeys(label for label,_ in METRICS[task]):
                row = [TASKS[task],LABELS[name]]
                for p in PROBES:
                    joint, indep = (votes[task,name,p,src] for src in ("vggt3","vggt1"))
                    assert joint+indep==5
                    row.append(f"{joint} / {indep}")
                rows.append(row)
        self.table(["任务","目标","线性选联合 / 独立折数","MLP 选联合 / 独立折数"],rows,2)
        self.paragraph("CSV 的 scope 标注样本范围。all 表示主样本，history 表示同帧历史配对，"
                       "pre_release 和 margin_4mm 分别为预释放和 ±4 mm 切片。额外的 held、inside、inside_held "
                       "依次表示夹持或双柄接触、球心投影在盘内、投影在内且双柄接触，限核心七臂和五个主对照。task 采用 bar、cube、mug、tray。"
                       "arm 的 last、grid、promptless 和 history 分别为末位、网格、去提示单帧和历史末位。"
                       "vggt3 与 vggt1 分别为联合和独立，fusion3 与 fusion1 为对应固定拼接。")
        self.table(["文件","口径与关键字段"],[
            ["summary.csv","各臂全部指标。mean、sd 按有效种子汇总，median 为上文中位数，pooled 合并有效帧。n_seeds 为有效种子数，n_frames 为有效预测帧数，n_valid 为有标签的帧数。"],
            ["pairs.csv","配对比较。ref 为参照，arm 为候选。delta_mean 为正代表改善。paired_p 和 fold_p 分别按测试种子和测试折翻转。"],
            ["seed_deltas.csv","主指标逐种子差值。保留视觉主对照、细分切片择优和拼接、历史相对无提示等比较。baseline 和 candidate 为原始分数，delta 统一改善方向。"],
            ["seeds.csv","主样本七个核心表征的逐种子主指标。score 为该种子的折外分数，fold 从 0 编号。"],
            ["labels.csv","标签分量分布。axis 从 0 起，n 是有效帧数，positive 为二元标签正例数。"],
            ["selection.csv","每个外折、标签与探针对 VGGT 或拼接臂的选择。source 为选中的固定臂。"],
        ],2)
        self.end()

    def conditional(self):
        rows = []
        for task in TASKS:
            for scope,title in CONDITIONS.items():
                for key in self.keys([task],scope):
                    if key+("vit",) not in self.summary:
                        continue
                    scores = [self.summary[key+(arm,)] for arm in ("prop","vit","vggt_best","fusion")]
                    tests = [self.pairs[key+c] for c in COMP[2:4]]
                    rows.append([title,*self.title(key),scores[0]["n_frames"],count(scores+tests),
                                 *(estimate(r) for r in scores),*(delta(r) for r in tests)])
        if rows:
            self.start("展开夹持、球心投影在盘内等条件下的读出")
            self.paragraph("拼杆、网格、挂杯用原日志的对向指夹持判据。托盘要求两柄各自接触手部几何，不能保证稳固。"
                           "盘内只要求球心在盘局部平面的投影处于可用矩形，不检查盘球接触。各条件均截取同一批折外预测，可重叠。"
                           "表中帧数统计有效预测，n 为有效种子数。后两列为相对 ViT 网格的改善及逐种子配对 p 值。")
            self.table(["条件","目标","探针","帧数","n","本体","ViT","择优","拼接","择优改善","拼接改善"],rows,3)
            self.end()

    def render(self):
        self.overview()
        self.gains()
        self.layers()
        self.history()
        self.fine()
        self.appendices()
        return "\n".join(self.lines)+"\n"


def main():
    assert __debug__ and os.geteuid() and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    assert ROOT.resolve(strict=True)==ROOT
    os.umask(0o077)
    check_space()
    data,runs,histories = read_stats()
    markdown = Book(data,histories).render()
    dest = ROOT/f"table-{time.time_ns()}"
    dest.mkdir()
    print("TABLE_DIR",dest,flush=True)
    for name,rows in data.items():
        check_space()
        keys = list(dict.fromkeys(key for row in rows for key in row))
        assert keys
        with (dest/(name+".csv")).open("x",newline="") as f:
            writer = csv.DictWriter(f,keys,lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k:format(float(v),".10g") if len(v)>12 and v[0] in "-+.0123456789" else v
                                 for k,v in row.items()})
    with (dest/"tables.md").open("x") as f:
        f.write(markdown)
    files = {p.name:dict(bytes=p.stat().st_size,sha256=digest(checked(p))) for p in sorted(dest.iterdir())}
    with (dest/"tables.json").open("x") as f:
        json.dump(dict(sources=runs,files=files),f,indent=2)
    print("TABLES_DONE",dest,{k:v["bytes"] for k,v in files.items()},flush=True)


if __name__=="__main__":
    main()
