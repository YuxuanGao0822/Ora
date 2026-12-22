"""Frozen one-row readouts and paired, offline route audit. No policy sampling."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
from statistics import fmean
import time

RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P, Q = RT/"followup-07-memory-ablation", RT/"followup-06-3d-probe"
D = RT/"followup-03-deep-audit"
ARMS = ("A1","A2","A3","A4","A5","A5p","A6")
CLASSES = ("action","think","done")
TASK = "reasoning_pnp_c_build_target_length"
DONE = 252173


def lse(z):
    m = max(z)
    return m + math.log(math.fsum(math.exp(x-m) for x in z))


def readout(z, ids, think):
    assert all(map(math.isfinite,z))
    i, j = ids.index(think), ids.index(DONE)
    best = max(z)
    token = ids[z.index(best)]
    scores = [lse([x for k,x in enumerate(z) if k not in (i,j)]), z[i], z[j]]
    logs = [s-lse(scores) for s in scores]
    return dict(logits=z, token=token, ties=z.count(best),
                greedy="think" if token==think else "done" if token==DONE else "action",
                mass_top=CLASSES[scores.index(max(scores))], class_logp=logs,
                **{"p_"+c: math.exp(x) for c,x in zip(CLASSES,logs)})


def capture(model, policy, records):
    """Direct L28 lens and native final normalized readout, single-row BF16 GEMV.

    A T=1 softmax summarizes raw evidence on the complete first-token support.
    Actual route selection is greedy over sorted token IDs, before repeat guards.
    """
    import torch
    p = policy.protocol
    ids = sorted(set(map(int,p.route.allowed_token_ids)))
    think = int(p.think_token_id)
    assert p.done_token_id == DONE and len(p.action_schedule) == 5
    assert set(ids) == set(p.action_schedule[0]) | {DONE,think}
    assert len(ids)==len(p.action_schedule[0])+2
    assert not model.training and not model.lm_head.weight.requires_grad
    spans = []
    for _, group in itertools.groupby(enumerate(ids), lambda it: it[1]-it[0]):
        block = [t for i,t in group]
        spans.append([block[0],block[-1]])
    result = dict(support_inclusive=spans,think_id=think,done_id=DONE)
    with torch.inference_mode():
        index = torch.tensor(ids,device=model.lm_head.weight.device,dtype=torch.long)
        rows = []
        for name in ("l28_last","final_last"):
            h = records[name]
            assert h.dtype == torch.bfloat16 and h.numel() == model.lm_head.weight.shape[1]
            logits = model.lm_head(h.reshape(1,1,-1))[0,0]
            rows.append(logits.index_select(0,index).float())
        for key,z in zip(("l28","final"),torch.stack(rows).tolist(),strict=True):
            result[key] = readout(z,ids,think)
    return result


def kl(logp, logq):
    v = math.fsum(math.exp(x)*(x-y) for x,y in zip(logp,logq,strict=True))
    assert math.isfinite(v) and v >= -1e-8
    return max(0.,v)


def logsoftmax(z):
    den = lse(z)
    return [x-den for x in z]


def compare(a, b):
    left, right = a["class_logp"], b["class_logp"]
    out = dict(class_kl=kl(left,right), token_kl=kl(logsoftmax(a["logits"]),logsoftmax(b["logits"])),
               token_flip=int(a["token"]!=b["token"]), class_flip=int(a["greedy"]!=b["greedy"]),
               mass_flip=int(a["mass_top"]!=b["mass_top"]), tie=int(b["ties"]>1))
    for c,d in itertools.permutations(CLASSES,2):
        out[c+"_to_"+d]=int(a["greedy"]==c and b["greedy"]==d)
    for i,c in enumerate(CLASSES):
        out["p_"+c]=b["p_"+c]
        out["delta_"+c]=b["p_"+c]-a["p_"+c]
        out[c+"_up"]=int(out["delta_"+c]>0)
        out[c+"_down"]=int(out["delta_"+c]<0)
        out["top_"+c]=int(b["greedy"]==c)
        def binary(z):
            return [z[i],lse(z[:i]+z[i+1:])]
        out[c+"_kl"]=kl(binary(left),binary(right))
    return out


def room():
    if shutil.disk_usage(P).free < 200 << 30:
        raise RuntimeError("Disk reserve below 200 GiB")
    if time.time() >= float(os.environ.get("PROBE_DEADLINE","inf")):
        raise TimeoutError("Deadline")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def lines(path):
    with path.open("rb") as f:
        yield from map(json.loads,f)


def timeline(seed, ep):
    room()
    assert ep.resolve(strict=True)==ep and ep.is_relative_to(D/"attempts")
    ref = json.loads((D/"control"/f"base-{TASK}-{seed}.json").read_bytes())
    assert ref["job"]==["base",TASK,seed] and ref["path"]==str(ep) and not ref["changed"]
    for name in ("summary.json","episode_trace.jsonl","policy_text.jsonl","captures.jsonl","interventions.jsonl"):
        if name in ref["files"] or (ep/name).exists():
            assert sha(ep/name)==ref["files"][name]
    r = json.loads((ep/"summary.json").read_bytes())
    assert r["arm"]=="base" and r["seed"]==seed and r["task"]==TASK and r["trace_matches_worker"]
    n = r["chunks"]
    actions, states, hashes, closed, guard = {}, {}, {}, [], {}
    for e in lines(ep/"episode_trace.jsonl"):
        kind = e["turn_type"]
        if kind == "action":
            k = e["chunk_idx"]-1
            assert len(e["action_tokens"])==5 and k==len(actions)
            actions[k]=e["action_tokens"]
        if kind=="capture" and e["phase"] in ("initial","start"):
            k=e["chunk_idx"]
            states[k],hashes[k]=e["state20"],e["rgb_sha256"]
        if kind=="episode_closed" and e.get("reason")=="task_done":
            closed.append(e)
        if kind=="debug" and "anti_stall.repeat_attempted" in e["fields"]:
            guard[len(actions)-1]=e["fields"]["anti_stall.repeat_attempted"]
    assert len(actions)==n
    metrics={e["chunk"]:e["metrics"] for e in lines(ep/"captures.jsonl")}
    done=[e for e in lines(ep/"policy_text.jsonl") if e["kind"]=="done"]
    attempts=[e for e in lines(ep/"interventions.jsonl") if e["event"]=="stop_attempt"] if (
              ep/"interventions.jsonl").exists() else []
    assert len(done)==len(attempts)==len(closed)==int(ref["stop"])
    stop = bool(done)
    at = {}
    if stop:
        d,a,c = done[0],attempts[0],closed[0]
        assert d["chunk"]==a["chunk"]==n and not a["rejected"]
        assert d["token_ids"]==a["token_ids"] and a["token_ids"][-1]==a["token_id"]==c["token_id"]==DONE
        assert d["observation_seq"]==a["observation_seq"]
        at=metrics[n]
    fail = stop and not r["success"]
    info = dict(seed=seed,chunks=n,reason=r["termination_reason"],success=r["success"],
                done=int(stop),route_done=int(stop and len(done[0]["token_ids"])==1),
                during_text=int(stop and len(done[0]["token_ids"])>1),
                done_unmet=int(stop and at.get("success") is False),done_failed=int(fail),
                done_unmet_failed=int(fail and at.get("success") is False),
                done_capture_met=at.get("success"),stop_connected_mm=at.get("connected_mm"),
                fsq_repeats=sum(actions[k]==actions[k-1] for k in range(1,n)),
                guard_events=sum(bool(x) for x in guard.values()))
    def motion(k):
        # start(k) sees the physical state after k-1. Only use preceding observed states.
        span = flat = quiet = None
        if k>=21:
            obs = range(k-20,k+1)
            span = 1000*max(math.dist(states[i][s:s+3],states[j][s:s+3])
                            for i,j in itertools.combinations(obs,2) for s in (0,10))
            length = [metrics[i].get("connected_mm") for i in obs]
            if all(v is not None for v in length):
                flat = int(max(length)==min(length))
                if type(metrics[k].get("success")) is bool:
                    quiet = int(span<=5 and flat and metrics[k]["success"] is False)
        return span,flat,quiet
    moves = [motion(k) for k in range(n)]
    candidates = [k for k,m in enumerate(moves) if m[2]==1]
    streaks = [len(list(group)) for _,group in itertools.groupby(
        enumerate(candidates), lambda pair:pair[1]-pair[0])]
    info.update(quiet_assessable=sum(m[2] is not None for m in moves),quiet_count=len(candidates),
                quiet_longest_run=max(streaks,default=0),first_quiet=candidates[0] if candidates else None)
    def audit(row):
        k = row["chunk"]
        assert row["state"]==states[k] and row["rgb_sha256"]==hashes[k]
        span,flat,quiet=moves[k] if k<n else motion(k)
        return dict(done_failed=int(fail),done_unmet_failed=info["done_unmet_failed"],
                    blocks_to_done=n-k if stop else None,actual_done_frame=int(stop and k==n),
                    last20_before_failed_done=int(fail and 0<n-k<=20),
                    archived_first_token=actions[k][0] if k in actions else None,
                    fsq_repeat=int(actions[k]==actions[k-1]) if 0<k<n else None,
                    repeat_guard=guard.get(k),span_mm=span,connected_flat=flat,quiet=quiet,
                    connected_mm=metrics[k].get("connected_mm"),met=metrics[k].get("success"))
    return info,audit


def write_csv(path, table):
    with path.open("x",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def means(rows):
    return {k:fmean(row[k] for row in rows) for k in rows[0]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("bar",))
    task=parser.parse_args().task
    os.umask(0o077)
    assert __debug__ and os.geteuid() and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    assert P.resolve(strict=True)==P
    room()
    src=Q/"data"/(task+".jsonl")
    history=Q/"features"/task/"history.json"
    path=P/"features"/task/"routes.jsonl"
    source=list(lines(src))
    arch=json.loads(history.read_bytes())
    assert arch["input_sha256"]==sha(src)
    keys={e["row"]:(e["seed"],e["chunk"]) for e in arch["samples"]}
    assert len(keys)==len(arch["samples"])
    paired=defaultdict(dict)
    support=None
    for rec in lines(path):
        i,arm,r=rec["row"],rec["arm"],rec["route"]
        assert keys[i]==(rec["seed"],rec["chunk"])==(source[i]["seed"],source[i]["chunk"])
        assert arm in ARMS and arm not in paired[i]
        meta=(r["support_inclusive"],r["think_id"],r["done_id"])
        if support is None:
            support=meta
        assert meta==support and meta[-1]==DONE
        paired[i][arm]=r
    assert set(keys)==set(paired) and all(set(v)==set(ARMS) for v in paired.values())
    episodes,frames,pairs=[],[],[]
    for seed in range(10):
        ids=sorted(i for i,(s,k) in keys.items() if s==seed)
        ep,={Path(source[i]["episode"]) for i in ids}
        info,audit=timeline(seed,ep)
        here=[dict(row=i,seed=seed,chunk=source[i]["chunk"],**audit(source[i])) for i in ids]
        frames.extend(here)
        episodes.append(dict(**info,anchors=len(ids),min_chunk=min(r["chunk"] for r in here),
                             max_chunk=max(r["chunk"] for r in here),
                             quiet_anchors=sum(r["quiet"]==1 for r in here),
                             nearest_gap=min((r["blocks_to_done"] for r in here if info["done"]),default=None)))
    stats,by_seed=[],[]
    for layer in ("l28","final"):
        for arm in ARMS:
            groups=defaultdict(lambda:defaultdict(list))
            for frame in frames:
                row=paired[frame["row"]]
                a,b=row["A1"][layer],row[arm][layer]
                vals=compare(a,b)
                vals["archived_match"]=int(b["token"]==frame["archived_first_token"])
                pairs.append(dict(layer=layer,arm=arm,row=frame["row"],seed=frame["seed"],chunk=frame["chunk"],
                                  ref_token=a["token"],arm_token=b["token"],ref_class=a["greedy"],
                                  arm_class=b["greedy"],**vals))
                groups["all"][frame["seed"]].append(vals)
                for name in ("quiet","connected_flat","fsq_repeat","done_failed","done_unmet_failed",
                             "last20_before_failed_done","actual_done_frame"):
                    if frame[name]:
                        groups[name][frame["seed"]].append(vals)
            for name,group in groups.items():
                header=dict(layer=layer,arm=arm,subset=name)
                pooled=[r for rows in group.values() for r in rows]
                per=[means(rows) for rows in group.values()]
                by_seed.extend(dict(**header,seed=s,n=len(rows),**v)
                               for (s,rows),v in zip(group.items(),per,strict=True))
                stats.append(dict(**header,n=len(pooled),seeds=len(group),**means(pooled),
                                  **{"seedmean_"+k:v for k,v in means(per).items()}))
    dest=P/"stats"/"bar_routes"
    tmp=dest.with_name(f".bar_routes-{time.time_ns()}")
    tmp.mkdir(parents=True)
    assert not dest.exists() and tmp.resolve()==tmp
    for filename,table in (("episodes",episodes),("frames",frames),("pairs",pairs),
                           ("by_seed",by_seed),("summary",stats)):
        room()
        write_csv(tmp/(filename+".csv"),table)
    report(tmp,episodes,frames,stats)
    manifest=dict(sha256_inputs={str(x):sha(x) for x in (src,path,history,Path(__file__))},
                  support=support,sha256_outputs={f.name:sha(f) for f in tmp.iterdir()})
    with (tmp/"manifest.json").open("x") as f:
        json.dump(manifest,f,allow_nan=False,indent=2)
    tmp.rename(dest)
    print("ROUTES_DONE",dest,len(frames),len(pairs),flush=True)


def report(tmp,episodes,frames,stats):
    counts=lambda k:sum(r[k] for r in episodes)
    n=lambda k:sum(r[k]==1 for r in frames)
    with (tmp/"routes.md").open("x",encoding="utf-8") as f:
        def say(s=""):
            print(s,file=f)
        say("# 拼杆历史干预与受限路由")
        say()
        say(f"10 局、{len(frames)} 个配对动作前锚点。原记录确认 {counts('done')} 局发出 252173，"
            f"其中首 token 直接结束 {counts('route_done')} 局、文本中结束 {counts('during_text')} 局。"
            f"发出时任务未达标且结算仍失败 {counts('done_unmet_failed')} 局。"
            "锁步 start(k) 的第 k 块在途，判定同时保留当时观测和结算结果。")
        say()
        say(f"样本含真实结束帧 {n('actual_done_frame')} 个。误停终局前 20 块关联锚点 "
            f"{n('last20_before_failed_done')} 个。整局关联不能替代结束帧。"
            f"全轨迹 {counts('quiet_assessable')} 个可判定动作前帧中，低位移候选 {counts('quiet_count')} 个。"
            f"双腕低位移且无进展的候选帧 {n('quiet')} 个，可判定 {sum(r['quiet'] is not None for r in frames)} 个。"
            "定义为此前 20 个观测间隔中每腕 XYZ 两两最大距离均 ≤5 mm、connected_mm 恒定且当前未成功。"
            "该代理量可能漏掉重复转圈，也可能包含正常原地操作。"
            f"当前与上一动作五个 FSQ 码全相同 {n('fsq_repeat')} 帧，全局连续重复 {counts('fsq_repeats')} 对。")
        say()
        say("两层均用 BF16 单行冻结输出头。L28 直接读原始残差，未经末层归一化，数值尺度不宜跨层比较。"
            "final 为真实末层归一化读出。合法 token 为首槽 FSQ、think 和 252173。"
            "KL 以 nat 计，方向 A1 到各臂，T=1、无 top-k，三类概率由 token 概率相加。"
            "实际路由按单个合法 token 贪心取最大，同分取最小 ID，之后可能触发动作防重复。"
            "P 是诊断性软分布，不能解释为真实停止概率。表中翻转按贪心 token 所属类统计。")
        say()
        say("A1 末层贪心首 token 对原轨迹的一致率为 "
            f"{next(r['archived_match'] for r in stats if r['subset']=='all' and r['arm']=='A1' and r['layer']=='final'):.1%}。"
            "回放只使用存档前缀，数值内核及重复保护可能影响一致率。未采样新动作，不能据此推断闭环成功率。")
        for group,title in (("all","全部"),("quiet","低位移候选"),("fsq_repeat","相邻动作完全重复"),
                            ("done_unmet_failed","来自误停失败局"),("last20_before_failed_done","终止失败前 20 块")):
            rows=[r for r in stats if r["subset"]==group]
            if not rows:
                continue
            say()
            say(f"## {title}，{rows[0]['n']} 帧，{rows[0]['seeds']} 个种子")
            say()
            say("|层|臂|三类 KL|token KL|类翻转|token 翻转|P(done)|Δdone|P(think)|Δthink|")
            say("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                say(f"|{r['layer']}|{r['arm']}|{r['class_kl']:.4g}|{r['token_kl']:.4g}|{r['class_flip']:.1%}|"
                    f"{r['token_flip']:.1%}|{r['p_done']:.4g}|{r['delta_done']:+.4g}|"
                    f"{r['p_think']:.4g}|{r['delta_think']:+.4g}|")
        say()
        say("表内各帧等权。summary.csv 含六种有向翻转占比、类别概率和最大值翻转、逐类二元 KL、"
            "概率增减比例及等种子加权结果。by_seed.csv 可复核种子差异。帧有时序依赖，分组仅用于描述。")


if __name__=="__main__":
    main()
