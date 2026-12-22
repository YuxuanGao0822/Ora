"""CPU-only analysis of paired cache interventions. Launch with CUDA_VISIBLE_DEVICES="".

The old probe library is imported from this checkout. Its run-scoped globals
point only to our temporary output directory. The 06 artifacts are read only.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"probe3d"))
import probes as q

P = q.ROOT.parent/"followup-07-memory-ablation"
Q = q.ROOT
ARMS = ("A1","A2","A3","A4","A5","A5p","A6")
LAYERS = (8,16,28)
READS = ("last","grid")
NAMES = {"bar_lane_offset_3d":"杆心 3D mm", "bar_yaw_sincos":"轴角 °",
         "ball_tray_offset_2d":"球偏 2D mm", "tray_tilt_deg":"倾角 °", "tray_dz_mm":"柄高差 mm"}
CONTRASTS = {
    "A1-A3": ("真实历史", {"A1":1,"A3":-1}),
    "A1-A2": ("历史及位置", {"A1":1,"A2":-1}),
    "A3-A2": ("位置", {"A3":1,"A2":-1}),
    "A1-A4": ("有 KV 时的 GDN", {"A1":1,"A4":-1}),
    "A5-A3": ("无 KV 时的 GDN", {"A5":1,"A3":-1}),
    "A1-A5": ("有 GDN 时的 KV", {"A1":1,"A5":-1}),
    "A4-A3": ("无 GDN 时的 KV", {"A4":1,"A3":-1}),
    "GDN_avg": ("GDN 平均", {"A1":.5,"A4":-.5,"A5":.5,"A3":-.5}),
    "KV_avg": ("KV 平均", {"A1":.5,"A5":-.5,"A4":.5,"A3":-.5}),
    "(A1-A4)-(A5-A3)": ("GDN × KV", {"A1":1,"A4":-1,"A5":-1,"A3":1}),
    "A6-A1": ("滑窗及位置", {"A6":1,"A1":-1}),
    "A1-A5p": ("提示之外的 KV", {"A1":1,"A5p":-1}),
    "A5p-A5": ("提示 KV", {"A5p":1,"A5":-1}),
}


def sha(path):
    assert path.resolve(strict=True)==path
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def inputs(task):
    data = Q/"data"/(task+".jsonl")
    idx = P/"features"/task/"index.json"
    manifest = dict(source_sha256=sha(data), index_sha256=sha(idx),
                    probes_sha256=sha(Path(q.__file__).resolve()), features={})
    raw = [json.loads(line) for line in data.read_bytes().splitlines()]
    samples = json.loads(idx.read_bytes())["samples"]
    order = np.argsort([s["row"] for s in samples])
    ids = np.array([samples[i]["row"] for i in order])
    assert len(set(ids))==len(ids) and ids.min()>=0 and ids.max()<len(raw)
    rows = [raw[j] for j in ids]
    assert len({(r["seed"],r["chunk"]) for r in rows})==len(rows)
    for r,i in zip(rows, order, strict=True):
        assert r["task"]==task and (r["seed"],r["chunk"])==(samples[i]["seed"],samples[i]["chunk"])
    if task=="bar":
        history = Q/"features"/task/"history.json"
        archived = json.loads(history.read_bytes())
        assert archived["input_sha256"]==manifest["source_sha256"]
        keys = lambda group:[(r["row"],r["seed"],r["chunk"]) for r in group]
        assert keys(samples)==keys(archived["samples"]) and len(rows)==200
        manifest["history_sha256"] = sha(history)
    q.seeds = np.array([r["seed"] for r in rows])
    assert np.array_equal(np.unique(q.seeds),np.arange(10))
    q.dump_csv("samples.csv",[dict(row=int(j),seed=r["seed"],chunk=r["chunk"],feature_index=int(i))
                              for j,r,i in zip(ids,rows,order,strict=True)])
    return rows,order,manifest


def partition(n):
    splits, fold, plan = {}, {}, []
    for i,(train,test) in enumerate(q.grouped(np.arange(n),5)):
        fold.update({int(g):i for g in np.unique(q.seeds[test])})
        for j,(fit,val) in enumerate(q.grouped(train,2)):
            splits[i,j] = fit,val
        splits[i,2] = train,test
    for (i,j),(train,test) in splits.items():
        left,right = [sorted(map(int,np.unique(q.seeds[v]))) for v in (train,test)]
        assert set(left).isdisjoint(right) and len(left)==(8 if j==2 else 4)
        plan.append(dict(outer=i,inner=j if j!=2 else "refit",n_fit=len(train),n_held=len(test),
                         fit=left,held=right))
    q.dump_csv("folds.csv",plan)
    return splits,fold


def cross_fit(args,targets,order,splits,manifest):
    # Keep all original labels in the same order, including the masked binary
    # bar class. Removing an output changes the batched initialization/dropout.
    assert tuple(targets)==tuple(q.TASKS[args.task])
    banks = {}
    for layer in args.layers:
        for read in args.readouts:
            width = None
            for arm in args.arms:
                q.guard()
                p = P/"features"/args.task/f"{arm}_l{layer}_{read}.npy"
                manifest["features"][p.name] = sha(p)
                data = np.load(p,mmap_mode="r",allow_pickle=False)
                assert data.ndim==2 and data.shape[0]==len(order)
                width = width or data.shape[1]
                assert data.shape[1]==width and width>0
                x = torch.from_numpy(data[order]).float().contiguous()
                assert torch.isfinite(x).all(),p
                banks[layer,read,arm] = q.kernels(x,splits)
                q.report("KERNEL",p.name,tuple(x.shape))
                del x,data
    torch.set_num_threads(min(3,args.threads))
    tuning, pred = [], {}
    for i in range(5):
        for (layer,read,arm),bank in banks.items():
            inner = {}
            for j in (0,1,2):
                q.guard()
                tr,te = splits[i,j]
                x,z = q.project(bank[i,j],tr,te)
                estimates = q.fit_predict(x,z,targets,tr,7190+3*i+j)
                for probe,output in estimates.items():
                    for name,v in output.items():
                        if j<2:
                            inner.setdefault((probe,name),[]).extend(
                                q.losses(name,targets[name][te],v,q.seeds[te]))
                            continue
                        params = q.LAMBDAS if probe=="linear" else q.EPOCHS
                        scores = inner[probe,name]
                        cost = np.mean(scores,0) if scores else np.full(len(params),np.inf)
                        k = int(cost.argmin())
                        key = name,probe,layer,read,arm
                        pred.setdefault(key,np.full_like(targets[name],np.nan))[te] = v[k]
                        tuning.append(dict(label=name,probe=probe,layer=layer,readout=read,arm=arm,
                                           outer=i,d=x.size(1),option=params[k],validation=cost[k],
                                           n_val_seeds=len(scores)))
        q.report("OUTER",i)
    q.dump_csv("tuning.csv",tuning)
    np.savez(q.out/"oof.npz",**{"_".join(map(str,k)):v for k,v in pred.items()})
    return pred


def summarize(args,targets,pred,fold):
    seed_rows,summary,scores = [],[],{}
    for key,estimated in pred.items():
        name,probe,layer,read,arm = key
        if q.is_binary(name):
            continue
        y = targets[name]
        assert np.isfinite(estimated).all()
        valid = np.isfinite(y).all(1)
        [(metric,err)] = q.regression_errors(name,y[valid],estimated[valid]).items()
        groups = q.seeds[valid]
        meta = dict(task=args.task,label=name,metric=metric,probe=probe,layer=layer,readout=read,arm=arm)
        values = []
        for g in range(10):
            current = err[groups==g]
            assert len(current)>0,(name,g)
            values.append(q.avg(current))
            seed_rows.append(dict(**meta,seed=g,fold=fold[g],n_frames=len(current),score=values[-1],
                                  median=q.median(current)))
        scores[key] = np.array(values)
        summary.append(dict(**meta,n_seeds=len(values),n_frames=len(err),mean=q.avg(values),
                            sd=q.sd(values),median=q.median(err),median_seed_score=q.median(values)))
    q.dump_csv("seeds.csv",seed_rows)
    q.dump_csv("summary.csv",summary)
    return scores,summary


def paired(args,scores,fold):
    pairs,deltas = [],[]
    def record(name,probe,layer,read,contrast,diff):
        meta = dict(task=args.task,label=name,probe=probe,layer=layer,readout=read,contrast=contrast)
        blocks = [np.mean([v for g,v in enumerate(diff) if fold[g]==i]) for i in range(5)]
        for g,v in enumerate(diff):
            deltas.append(dict(**meta,seed=g,fold=fold[g],delta=v))
        wins,losses = int(sum(diff < -1.e-12)),int(sum(diff > 1.e-12))
        pairs.append(dict(**meta,n_seeds=len(diff),delta_mean=q.avg(diff),delta_sd=q.sd(diff),
                          delta_median=q.median(diff),wins=wins,losses=losses,ties=len(diff)-wins-losses,
                          paired_p=q.signflip(diff),fold_p=q.signflip(blocks)))
    for name,probe,layer in dict.fromkeys(k[:3] for k in scores):
        for contrast,(_,weights) in CONTRASTS.items():
            if not set(weights).issubset(args.arms):
                continue
            changes = {}
            for read in args.readouts:
                diff = sum(w*scores[name,probe,layer,read,a] for a,w in weights.items())
                changes[read] = diff
                record(name,probe,layer,read,contrast,diff)
            if len(changes)==2:
                record(name,probe,layer,"last-grid",contrast,changes["last"]-changes["grid"])
        if len(args.readouts)==2:
            for a in args.arms:
                diff = scores[name,probe,layer,"last",a] - scores[name,probe,layer,"grid",a]
                record(name,probe,layer,"last-grid",a,diff)
    q.dump_csv("pairs.csv",pairs)
    q.dump_csv("deltas.csv",deltas)
    return pairs


def reproduce(args,scores,order,manifest):
    if args.task!="bar" or "last" not in args.readouts:
        return []
    directory = Q/"stats"/"bar_history"
    baseline = json.loads((directory/"manifest.json").read_bytes())
    manifest["reference_sha256"] = sha(directory/"manifest.json")
    assert baseline["raw_sha256"]==manifest["source_sha256"]
    for name in ("folds.csv","seeds.csv","tuning.csv"):
        assert sha(directory/name)==baseline["csv_sha256"][name]
    assert read_csv(directory/"folds.csv")==read_csv(q.out/"folds.csv")
    previous = {(r["label"],r["probe"],r["arm"],int(r["seed"])):float(r["score"])
                for r in read_csv(directory/"seeds.csv") if not q.is_binary(r["label"])}
    options = {(r["label"],r["probe"],r["arm"],int(r["outer"])):float(r["option"])
               for r in read_csv(directory/"tuning.csv")}
    current = {(r["label"],r["probe"],r["arm"],int(r["layer"]),int(r["outer"])):float(r["option"])
               for r in read_csv(q.out/"tuning.csv") if r["readout"]=="last"}
    rows = np.array([int(r["row"]) for r in read_csv(q.out/"samples.csv")])
    results = []
    for arm,mode in (("A1","history"),("A2","promptless")):
        if arm not in args.arms:
            continue
        for layer in args.layers:
            q.guard()
            original = f"l{layer}_{mode}"
            ref = np.load(Q/"features"/"bar"/(original+".npy"),allow_pickle=False,mmap_mode="r")[rows]
            now = np.load(P/"features"/"bar"/f"{arm}_l{layer}_last.npy",allow_pickle=False,mmap_mode="r")[order]
            assert now.shape==ref.shape and np.isfinite(ref).all()
            max_abs = float(np.abs(now.astype(np.float32)-ref.astype(np.float32)).max())
            same = int((now==ref).all(1).sum())
            for label in q.TASKS["bar"]:
                if q.is_binary(label):
                    continue
                for probe in q.MODELS:
                    old = np.array([previous[label,probe,original,g] for g in range(10)])
                    new = scores[label,probe,layer,"last",arm]
                    equal = sum(options[label,probe,original,i]==current[label,probe,arm,layer,i] for i in range(5))
                    results.append(dict(arm=arm,original=original,layer=layer,label=label,probe=probe,
                                        same_frames=same,max_feature_abs=max_abs,same_option_folds=equal,
                                        old_mean=q.avg(old),new_mean=q.avg(new),mean_delta=q.avg(new-old),
                                        max_seed_abs=float(np.abs(new-old).max())))
    if results:
        q.dump_csv("reproduction.csv",results)
        q.report("REPRODUCTION",min(r["same_frames"] for r in results),"exact rows, max score delta",
                 max(r["max_seed_abs"] for r in results))
    return results


def table(lines,header,rows):
    lines.extend(["|"+"|".join(header)+"|","|"+"|".join(["---"]*len(header))+"|"])
    for row in rows:
        assert len(row)==len(header)
        lines.append("|"+"|".join(map(str,row))+"|")
    lines.append("")


def markdown(args,summary,pairs,reproduction):
    task = "拼杆" if args.task=="bar" else "托盘平衡"
    probe_title = {"linear":"线性","mlp":"MLP"}
    reads = {"last":"决策末位","grid":"视觉网格","last-grid":"末位减网格"}
    cells = {(r["label"],r["probe"],r["layer"],r["readout"],r["arm"]):r for r in summary}
    targets = [n for n in NAMES if n in q.TASKS[args.task]]
    lines = [f"## {task} · 同帧干预的折外几何误差","",
             "均值 ± 样本标准差按 10 个场景种子等权计算。每个种子先求留出帧的误差均值。"
             "向量使用欧氏距离，轴角取模 180° 的最短角差，标量取绝对误差。误差越低越好。"
             "末位取观测预填 n−1，网格保留三路图像的空间位置。",""]
    for label in targets:
        count = next(r["n_frames"] for r in summary if r["label"]==label)
        lines.extend([f"### {NAMES[label]} · {count} 帧",""])
        body = []
        for read in args.readouts:
            for probe in q.MODELS:
                for layer in args.layers:
                    row = [reads[read],probe_title[probe],layer]
                    for arm in args.arms:
                        r = cells[label,probe,layer,read,arm]
                        row.append(f'{r["mean"]:.2f}±{r["sd"]:.2f}')
                    body.append(row)
        table(lines,["读出","探针","层",*args.arms],body)
    lines.extend(["### 按种子配对的效应与交互","",
                  "**符号按误差相减。** A1−A4 为 A1 误差减去 A4 误差，负值表示前者更好。"
                  "GDN 和 KV 的平均效应分别将该机制在另一机制有无时的两个差值等权平均。"
                  "交互为 (A1−A4)−(A5−A3)，负值表示保留 KV 时加入 GDN 的误差变化更偏向下降。"
                  "末位减网格在每个种子上先算各自的干预效应再相减，单臂行直接减两种读出的误差。"
                  "差中差的符号本身不代表某种机制有益。","",
                  "各格依次为差值均值 ± 种子间标准差，负/正/平的种子数，按种子/按折的双侧符号翻转 p 值。"
                  "前者枚举 1,024 种翻转，后者将每折两个差值取均值再枚举 32 种翻转。"
                  "训练集在折间重叠，符号可交换性并无保证。检验未校正多重比较，仅用于探索。",""])
    effects = {(r["label"],r["probe"],r["layer"],r["readout"],r["contrast"]):r for r in pairs}
    for read in dict.fromkeys(r["readout"] for r in pairs):
        names = list(dict.fromkeys(r["contrast"] for r in pairs if r["readout"]==read))
        for label in targets:
            title = reads[read]+" · "+NAMES[label]
            hidden = read!="last"
            lines.extend([f"<details><summary>{title}</summary>" if hidden else f"#### {title}",""])
            body = []
            for probe in q.MODELS:
                for c in names:
                    what = CONTRASTS[c][0] if c in CONTRASTS else "单臂"
                    row = [probe_title[probe],what+" "+c]
                    for layer in args.layers:
                        r = effects[label,probe,layer,read,c]
                        row.append(f'{r["delta_mean"]:+.3f}±{r["delta_sd"]:.3f} · '
                                   f'{r["wins"]}/{r["losses"]}/{r["ties"]} · '
                                   f'{r["paired_p"]:.4f}/{r["fold_p"]:.4f}')
                    body.append(row)
            table(lines,["探针","比较",*(f"L{j}" for j in args.layers)],body)
            if hidden:
                lines.extend(["</details>",""])
    if reproduction:
        lines.extend(["### 与 followup-06 的同帧复现核对","",
                      "核对 200 个样本的行号、种子、动作块、标签源与内外折划分。"
                      "A1 对应 history，A2 对应 promptless。相同帧数指末位向量逐元素相等。"
                      "同参折数为 5 个外折中选中相同正则或停止轮次的折数。",""])
        table(lines,["臂","层","标签","探针","相同帧","特征最大绝对差","同参折数","旧均值","新均值","单种子最大绝对差"],
              [[r["arm"],r["layer"],NAMES[r["label"]],probe_title[r["probe"]],r["same_frames"],
                f'{r["max_feature_abs"]:.4g}',r["same_option_folds"],f'{r["old_mean"]:.4f}',
                f'{r["new_mean"]:.4f}',f'{r["max_seed_abs"]:.4g}'] for r in reproduction])
    lines.extend(["<details><summary>探针方法与明细索引</summary>","",
                  "所有条件使用相同的种子分组。每个外折用 8 个种子拟合，2 个测试。训练折再分两折，每次 4 个种子拟合、4 个验证。"
                  "每次仅在拟合折估计逐维标准化和 PCA，维数上限 256。"
                  "线性 Ridge 正则在 100、10、1、0.1、0.01、0.001 间选择。"
                  "MLP 隐层宽 256，采用 LayerNorm、GELU 与 0.2 Dropout，AdamW 全批更新，在 3、8、18、36 轮间选择。"
                  "两种探针都按内折验证种子的平均物理误差逐条件选择超参数，再在全部外折训练种子上拟合。"
                  "每折沿用旧初始化序列，种子间波动不含重复初始化的不确定性。","",
                  "summary.csv 的 median 为合并折外帧的误差中位数，median_seed_score 为种子均值的中位数。"
                  "seeds.csv 保存逐种子分数，pairs.csv 与 deltas.csv 分别保存配对汇总和逐种子差值。"
                  "wins、losses、ties 分别计负、正和绝对值不超过 1e−12 的差值。"
                  "samples.csv 将原始数据行对齐到特征序号，folds.csv 与 tuning.csv 记录划分和选参。","",
                  "</details>",""])
    with (q.out/"tables.md").open("x") as f:
        f.write("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task",choices=("bar","tray"))
    parser.add_argument("--threads",type=int,default=8)
    parser.add_argument("--deadline",type=float,default=float(os.environ.get("PROBE_DEADLINE","inf")))
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    parser.add_argument("--layers",nargs="+",type=int,choices=LAYERS,default=LAYERS)
    parser.add_argument("--readouts",nargs="+",choices=READS,default=READS)
    args = parser.parse_args()
    assert __debug__ and os.geteuid() and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    assert P.resolve(strict=True)==P and Q.resolve(strict=True)==Q and 1<=args.threads<=8
    assert all(len(seq)==len(set(seq)) for seq in (args.arms,args.layers,args.readouts))
    assert any(set(weights).issubset(args.arms) for _,weights in CONTRASTS.values())
    os.umask(0o077)
    q.ROOT,q.args = P,args
    q.guard()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    final = P/"stats"/args.task
    assert final.resolve()==final and not final.exists()
    q.out = final.with_name(f".{args.task}-{time.time_ns()}")
    q.out.mkdir(parents=True)
    q.report("TEMP",q.out)
    rows,order,manifest = inputs(args.task)
    targets = q.labels(rows)
    splits,fold = partition(len(rows))
    pred = cross_fit(args,targets,order,splits,manifest)
    scores,summary = summarize(args,targets,pred,fold)
    pairs = paired(args,scores,fold)
    reproduction = reproduce(args,scores,order,manifest)
    markdown(args,summary,pairs,reproduction)
    q.guard()
    manifest.update(stats_sha256=sha(Path(__file__).resolve()),threads=args.threads,task=args.task,
                    n=len(rows),elapsed_s=time.monotonic()-q.START,torch=torch.__version__,numpy=np.__version__,
                    files={p.name:sha(p) for p in sorted(q.out.iterdir())})
    with (q.out/"manifest.json").open("x") as f:
        json.dump(manifest,f,indent=2,allow_nan=False)
    assert not final.exists()
    q.out.rename(final)
    q.report("DONE",final)


if __name__=="__main__":
    main()
