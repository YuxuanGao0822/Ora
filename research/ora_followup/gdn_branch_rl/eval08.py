"""CPU-only Stage 2 queue and independent audit. No worker is launched here.

From ora-runtime, with CUDA_VISIBLE_DEVICES="" and venv-native/bin/python -IBu:
    eval08.py SHA queue TRAIN_TAG EVAL_TAG [--early-round N]
    eval08.py SHA summarize TRAIN_TAG EVAL_TAG

Default to both final adapters. A recorded safety stop permits only the latest
common valid iteration, named explicitly BEFORE evaluation. An explicit paired
cutoff to protect the evaluation reserve is labelled as a shorter budget.
An arbitrary incomplete training directory does not qualify. No selection
uses evaluation scores. No partial trial set is published as a full study.
"""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import statistics as st
import sys
import time
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from experiment import RT, SRC, P, DEADLINE, TRAY, DISH, MIRROR, check, guard, put, read, sha
from gate import lines, checked, local
from paired import preflight, recovery
from queue08 import queue

REV = "88b958391af7f29bcbbd166727d104d45391b713"
ARMS = ("Base", "A", "B")
SIZES = {TRAY: 10, DISH: 5, MIRROR: 5}
METRICS = ("terminal_success", "hold_complete", "table_return_with_ball")
PROCESS = ("median_abs_dz_mm", "median_tilt", "descending_abs_dz_mm", "descending_tilt_deg")
MODEL = SRC/"research/ora_baseline/model.json"
OUT = P/"deliver/evidence/gdn-branch-rl"


def backbone(verify):
    """Read only the frozen model and this checkout's pinned file identities."""
    m = read(MODEL)
    assert m["model"] == "Amazon-FAR/Ora-BF16" and m["revision"] == REV
    if verify:
        for row in m["files"]:
            guard()
            path = RT/"models/bf16-88b95839"/row["name"]
            assert path.resolve(strict=True) == path and path.is_relative_to(RT/"models/bf16-88b95839")
            n = path.stat().st_size
            assert n == row["size"]
            if "sha256" in row:
                assert sha(path) == row["sha256"]
            else:
                assert hashlib.sha1(f"blob {n}\0".encode()+path.read_bytes()).hexdigest() == row["blob"]
    return dict(model=m["model"], revision=REV, manifest_sha256=sha(MODEL), files=len(m["files"]))


def selection(root, n, early):
    """Match the paired coordinator, including the case of A finishing one extra step."""
    assert (root/"finish").is_file() and (P/"control"/(root.name+"-stop")).is_file()
    final = root/"final.json"
    budget = root/"budget.json"
    if budget.exists():
        b = read(budget)
        assert early == b["pairs"] == len(b["previous_pair_times"])+b.get("resumed_pairs",0) and 1 <= early < n
        assert b["end"] == read(root/"design.json")["train_end"]
        assert b["end"]-b["at"] < b["forecast_s"] and not (root/"early.json").exists()
        assert b["forecast_s"] == 1.10*st.mean(b["previous_pair_times"][-3:])+45.
        assert read(final) == {a:str(root/f"{a}-{early:02d}") for a in "AB"}
        assert not list(root.glob(f"[AB]-{early+1:02d}/metrics.json"))
        return early, dict(reasons=["evaluation_reserve"], source=str(budget), sha256=sha(budget))
    if early is None:
        assert not (root/"early.json").exists()
        assert read(final) == {a:str(root/f"{a}-{n:02d}") for a in "AB"}
        return n, None
    assert 1 <= early < n
    i = early+1
    if (root/"early.json").exists():
        marker = read(root/"early.json")
        arm = marker["arm"]
        assert arm in ("A","B") and marker["iteration"] == i
        prev_root = P/"study1" if early==1 and (root/"resume.json").exists() else root
        assert marker["previous"] == str(prev_root/f"{arm}-{early:02d}")
        src = root/f"{arm}-{i:02d}"/"metrics.json"
        m = read(src)
        assert m["arm"] == arm and m["iteration"] == i and m["should_stop"]
        reasons = m["stop_reasons"]
        assert reasons and set(reasons) <= {"kl_to_ref","repeated_chunk_rate"}
        assert all(m["consecutive"][r] >= 2 for r in reasons) and not m["optimizer_step"]
        assert read(final) == {a:str(root/f"{a}-{early+1:02d}" if a=="A" and arm=="B" else
                                    prev_root/f"{a}-{early:02d}") for a in "AB"}
    else:
        # A nonfinite objective/gradient raises before the next receipt.
        # Support loss, OOM, timeouts and unrelated failures are not a waiver.
        assert not final.exists()
        src, = list(root.glob(f"[AB]-{i:02d}/error.json"))
        arm = src.parent.name[0]
        m = read(src)
        assert m["error_type"] == "FloatingPointError" and "nonfinite" in m["error"].lower()
        assert not (src.parent/"metrics.json").exists()
        reasons = [m["error"]]
    assert not list(root.glob(f"[AB]-{i+1:02d}/metrics.json"))
    return early, dict(arm=arm, iteration=i, reasons=reasons, source=str(src), sha256=sha(src))


def take(row, names):
    return {k:row[k] for k in names.split()}


def channel_metrics(m):
    fields = take(m, "token_count mean_entropy rollout_k3 kl_to_ref mean_abs_diff mean_is_ratio "
                     "tis_frac clip_frac policy_loss")
    for c in ("think","action","done"):
        rec = m["channels"][c]
        assert not rec["sampled_missing"]
        for key in ("token_count","mean_entropy","rollout_k3","kl_to_ref"):
            fields[f"{c}_{key}"] = rec[key]
    assert all(v is None or math.isfinite(v) for v in fields.values())
    return fields


def training(tag, early):
    root = local(P/tag)
    plan = read(root/"design.json")
    assert plan["gate"].isalnum()
    assert plan == preflight(SimpleNamespace(**plan))
    resume = read(root/"resume.json") if (root/"resume.json").is_file() else None
    if resume:
        assert resume == recovery(plan)
    gate = local(P/"gate"/plan["gate"])
    assert read(gate/"update/metrics.json")["revision"] == REV
    audit = read(P/"audit.json")
    assert audit["seeds"] == list(range(20)) and audit["training"] == [20,59]
    assert min(audit["min_cross_tray_ball_mm"]) > 0
    checked(P/"resets.csv", audit["checksums"][str((P/"resets.csv").relative_to(RT))])
    wanted = len(plan["schedule"])
    assert 10 <= wanted <= 12
    last, stop = selection(root, wanted, early)
    curves = {"training":[], "train-groups":[], "train-episodes":[]}
    specs = {"Base":dict(adapter=None,digest=None)}
    hashes = {}
    options = None
    for arm in "AB":
        prior, steps = None, 0
        for i in range(1,last+1):
            guard()
            j = (i-1)*2 + int(arm=="B")
            update_root = P/resume["source"] if resume and i==1 else root
            batch = resume["source"] if resume and i<=2 else tag
            d = local(update_root/f"{arm}-{i:02d}")
            assert read(update_root/f"receipt-{j:02d}.json") == dict(out=str(d),valid=True)
            m = read(d/"metrics.json")
            assert m["stage"] == "train" and (m["arm"],m["iteration"]) == (arm,i)
            assert m["sha"] == (resume["old_sha"] if resume and i==1 else plan["sha"]) and m["revision"] == REV
            if resume and i>=2:
                assert m["repeat_limit"]==resume["repeat_limit"]==.92
            assert not m["should_stop"] and not m["stop_reasons"] and m["behavior_sha256"] == prior
            assert m["window_turns"] == plan["window_turns"] and len(m["groups"]) == 4
            options = options or m["options"]
            assert m["options"] == options and (options["arm"],options["rank"],options["alpha"]) == ("gdn_only",16,32)
            assert m["adapter"] == str(d/"adapter.pt")
            checked(d/"adapter.pt",m["adapter_sha256"])
            assert m["optimizer_step"] == (m["active_episodes"] > 0)
            steps += int(m["optimizer_step"])
            hashes[d.name] = sha(d/"metrics.json")
            head = dict(arm=arm, iteration=i, update_sha=m["sha"], rollout_batch=batch)
            curves["training"].append(dict(**head, **take(m,"adapter_sha256 behavior_sha256 optimizer_step "
                "active_episodes zero_var_group_frac binary_success mean_reward repeated_chunk_rate grad_norm "
                "peak_gpu_gib peak_allocated_gib elapsed_s chunks turns"), **channel_metrics(m),
                metrics_sha256=hashes[d.name]))
            for g, group in enumerate(m["groups"]):
                assert len(group["episodes"]) == 4 and group["index"] == g
                fields = dict(**head, group=g, seed=group["seed"])
                curves["train-groups"].append(dict(**fields, **take(group,"backward binary_success mean_reward "
                    "repeated_chunk_rate grad_norm peak_gpu_gib elapsed_s chunks turns"), **channel_metrics(group)))
                for k, ep in enumerate(group["episodes"]):
                    ref = plan["schedule"][i-1][4*g+k]
                    assert 20 <= ref["seed"] <= 43 and ref["seed"] == ep["seed"] == group["seed"]
                    assert ep["snapshot"] == str(Path(ref["snapshot"])/"policy.pt")
                    assert ep["policy_seed"] == ref["policy_seed"]
                    key = f"{batch}-{j:02d}-{4*g+k:02d}"
                    assert ep["path"] == str(P/"episodes"/key)
                    job = read(P/"queue"/batch/f"job-{j:02d}-{4*g+k:02d}.json")
                    assert all(job[name] == v for name,v in ref.items()) and job["arm"] == arm
                    assert job["levels"] == plan["levels"] and job["id"] == key
                    s = read(P/"done"/(key+".json"))
                    assert s["sha"]==(resume["old_sha"] if resume and i<=2 else plan["sha"])
                    assert s["mode"] == "train" and s["status"] == "complete" and s["task"] == TRAY
                    assert not s["adaptive"] and not s["guard"] and s["horizon"] == 140
                    assert s["adapter_sha256"] == job["digest"] == prior and s["id"] == key
                    assert all(s[v] == ep[v] for v in ("seed","policy_seed","reward","terminal_success",
                                                        "snapshot_sha256","chunks","turns"))
                    assert arm == "B" or not ep["scales"]
                    curves["train-episodes"].append(dict(**fields,id=key,branch=k,decays=len(ep["scales"]),
                        **take(ep,"policy_seed reward terminal_success advantage group_mean group_std active "
                                "chunks turns repeated_chunk_rate joint_backward_calls snapshot_sha256"),
                        **take(s,"reason seconds survival descent"),
                        **{"reward_"+n:v for n,v in s["parts"].items()}, **channel_metrics(ep)))
            prior = m["adapter_sha256"]
        assert steps > 0
        specs[arm] = dict(adapter=m["adapter"],digest=prior)
    meta = dict(training=tag, train_sha=plan["sha"], design_sha256=sha(root/"design.json"),
                resume_sha256=sha(root/"resume.json") if resume else None,
                gate=plan["gate"], gate_sha256=sha(gate/"gate.json"), gate_update_sha256=plan["gate_hash"],
                audit_sha256=sha(P/"audit.json"), planned_iterations=wanted, evaluated_iteration=last,
                safety_stop=stop, metrics_sha256=hashes, options=options, specs=specs)
    curves.update(branch_comparisons(curves["train-episodes"]))
    return meta, curves


def branch_comparisons(rows):
    """Cluster paired training trajectories by the original snapshot.

    The policy is changing throughout. This is a descriptive audit, not a
    test of out-of-sample policy success.
    """
    keys = ("iteration", "seed", "policy_seed")
    by = {a:{tuple(r[k] for k in keys):r for r in rows if r["arm"]==a} for a in "AB"}
    assert by["A"].keys()==by["B"].keys() and 2*len(by["A"])==len(rows)
    metrics = ("terminal_success","reward","descent","survival","repeated_chunk_rate","chunks")
    output = []
    for seed in [None]+sorted({key[1] for key in by["A"]}):
        ids = [k for k in by["A"] if seed is None or k[1]==seed]
        out = dict(seed="all" if seed is None else seed, n=len(ids))
        pairs = [(by["A"][k],by["B"][k]) for k in ids]
        assert all(a["snapshot_sha256"]==b["snapshot_sha256"] and
                   a["branch"]==b["branch"] for a,b in pairs)
        for name in metrics:
            values = [(a[name],b[name]) for a,b in pairs if a[name] is not None and b[name] is not None]
            out["paired_n_"+name] = len(values)
            for i,a in enumerate("AB"):
                out[a+"_"+name] = st.mean(v[i] for v in values) if values else None
            out["delta_B_A_"+name] = st.mean(y-x for x,y in values) if values else None
        for a in "AB":
            out[a+"_success_count"] = sum(by[a][k]["terminal_success"] for k in ids)
            out[a+"_budget_count"] = sum(by[a][k]["reason"]=="budget" for k in ids)
        for suffix in ("00","01","10","11"):
            out["AB_"+suffix] = sum((a["terminal_success"],b["terminal_success"]) ==
                                   tuple(map(int,suffix)) for a,b in pairs)
        output.append(out)
    return {"train-snapshot-pairs":output}


def jobs(specs):
    # Interleave tasks and rotate arms within a seed. No partial prefix is a result.
    cases = [(t,s) for k in range(5) for t,s in
             ((MIRROR,k),(TRAY,k),(DISH,k),(TRAY,k+5))]
    result = []
    for i, (task,seed) in enumerate(cases):
        for j in range(3):
            arm = ARMS[(i+j)%3]
            result.append(dict(mode="eval",arm=arm,task=task,seed=seed,
                policy_seed=10000+seed if task==MIRROR else None,
                horizon=1152 if task==MIRROR else 768, **specs[arm]))
    assert len(set((r["arm"],r["task"],r["seed"]) for r in result)) == len(result) == 60
    return result


def publish(args):
    meta, _ = training(args.train, args.early_round)
    base = backbone(True)
    entries = jobs(meta["specs"])
    for d in ("done","episodes","claimed","workers"):
        assert not any((P/d).glob(args.batch+"-*"))
    assert not (P/"control"/(args.batch+"-stop")).exists()
    guard()
    queue(args.batch, entries, "3456", 3, DEADLINE-time.time()+1)
    folder = P/"queue"/args.batch
    put(folder/"eval.json", dict(batch=args.batch,sha=args.sha,base=base,early_round=args.early_round,
        config_sha256=sha(folder/"config.json"), jobs={p.name:sha(p) for p in sorted(folder.glob("job-*.json"))},
        **meta))
    print("EVAL_QUEUE_READY",args.batch,60,meta["evaluated_iteration"],meta["specs"],flush=True)


def median(values):
    xs = [v for v in values if v is not None]
    return st.median(xs) if xs else None


def tray_details(s, frames):
    # Match experiment.episode: start(N) observations carry a phase-locked
    # live measurement. Only the last sample is replaced by the drained end.
    rows = [f["live"] for f in frames[:-1]]
    if rows:
        rows[-1] = s["final"]
    assert s["hold_complete"] == any(r["hold_complete"] for r in rows)
    lower = [r for r in rows if r["hold_complete"] and r["safe"]]
    touch = next((j for j,r in enumerate(lower) if r["tray_table_contact"] and not r["lifted"]),None)
    view = lower if touch is None else lower[:touch+1]
    assert s["table_return_with_ball"] == (touch is not None)
    assert s["median_tilt"] == median(r["tilt"] for r in view)
    assert s["median_abs_dz_mm"] == median(abs(r["dz"]) for r in view)
    # Pre-specify a separate actual-descent measure. Use only adjacent live
    # observations at the same controller phase, never the final drain.
    falling = []
    prior = None
    for rec in frames[:-1]:
        cur = rec["live"]
        if not cur["hold_complete"]:
            continue
        if not cur["safe"]:
            break
        if prior is not None and cur["chunk"]==prior["chunk"]+1 and prior["z"]-cur["z"]>=.001:
            falling.append(cur)
        if cur["tray_table_contact"] and not cur["lifted"]:
            break
        prior = cur
    return dict(hold_complete=s["hold_complete"],table_return_with_ball=s["table_return_with_ball"],
        descending_chunks=len(falling),
        descending_abs_dz_mm=median(abs(r["dz"]) for r in falling),
        descending_tilt_deg=median(r["tilt"] for r in falling),
        median_abs_dz_mm=s["median_abs_dz_mm"],median_tilt=s["median_tilt"],safe_window_chunks=len(view),
        first_hold_chunk=next((r["chunk"] for r in rows if r["hold_complete"]),None),
        first_unsafe_after_hold=next((r["chunk"] for r in rows if r["hold_complete"] and not r["safe"]),None),
        return_chunk=None if touch is None else view[-1]["chunk"], final_safe=s["final"]["safe"])


def trial(job, version):
    guard()
    key = job["id"]
    d = local(P/"episodes"/key)
    hashes = read(local(d/"shas.json"))
    for name in ("summary.json","loaded.json","turns.jsonl","physical.jsonl"):
        checked(d/name,hashes[name])
    s = read(d/"summary.json")
    assert s == read(P/"done"/(key+".json"))
    assert all(s[k] == job[k] for k in ("id","mode","seed","task","policy_seed","horizon"))
    assert s["status"] == "complete" and s["sha"] == version and s["gpu"] in (3,4,5,6)
    assert s["guard"] and s["adaptive"] and s["saved"] is None and not s["trials"]
    assert 0 <= s["chunks"] <= s["horizon"] and (s["reason"] == "done" or
        (s["reason"] == "budget" and s["chunks"] == s["horizon"]))
    assert type(s["terminal_success"]) is bool and s["terminal_success"] == s["final"]["success"]
    assert s["binary_success"] == int(s["terminal_success"])
    loaded = read(d/"loaded.json")
    assert loaded["snapshot"] is None and not loaded["train"] and loaded["enabled"] == (job["arm"]!="Base")
    assert loaded["prefix_turns"] == loaded["prefix_kv"] == loaded["prefix_position"] == 0
    assert all(loaded[k] == job[k] for k in ("adapter","digest","policy_seed","seed"))
    assert loaded["digest"] == s["adapter_sha256"] and loaded["gpu"] == s["gpu"]
    assert loaded["effective_seed"] == (job["policy_seed"] or 0)
    turns = lines(d/"turns.jsonl")
    assert len(turns) == s["turns"] > 0 and turns[0]["returned_ids"][0] == 248068
    assert turns[0]["sampling"] == [0.,10,.05,25]
    assert sum(t["kind"]=="action" for t in turns) == s["chunks"]
    assert sum(t["kind"]=="done" for t in turns) == int(s["reason"]=="done")
    if s["reason"] == "done":
        assert turns[-1]["kind"] == "done" and turns[-1]["returned_ids"][-1] == 252173
    for j,t in enumerate(turns):
        assert t["turn"] == j+1 and t["gdn_scale"] == 1. and not t["scan"]
        tt,tk,at,ak = t["sampling"]
        assert (tt,tk,ak) == (0.,10,25) and .05 <= at <= 1.
    frames = lines(d/"physical.jsonl")
    assert len(frames) == s["chunks"]+1 and frames[-1]["settled"] == s["final"]
    assert s["final"]["completed"] == s["final"]["chunk"] == s["chunks"]
    assert all(r["k"]==k and r["alpha"]==1. for k,r in enumerate(frames[:-1]))
    extra = tray_details(s,frames) if s["task"]==TRAY else {}
    return dict(arm=job["arm"], **take(s,"id task seed policy_seed gpu horizon chunks turns reason "
        "terminal_success repeated_chunk_rate seconds reset_s adapter_sha256"), **extra,
        effective_seed=loaded["effective_seed"], guard_hits=sum(t["guarded"] for t in turns),
        text_turns=sum(t["kind"] in ("text","truncated") for t in turns), raw_manifest_sha256=sha(d/"shas.json"))


def summaries(rows):
    by = {(r["task"],r["seed"],r["arm"]):r for r in rows}
    assert len(by) == len(rows) == 60
    pairs, summary, contrasts = [], [], []
    for task, n in SIZES.items():
        binary = METRICS if task == TRAY else METRICS[:1]
        measures = PROCESS if task == TRAY else ()
        for seed in range(n):
            item = dict(task=task,seed=seed)
            for a in ARMS:
                r = by[task,seed,a]
                for name in ("id","chunks","reason",*binary,*measures):
                    item[a+"_"+name] = r[name]
            pairs.append(item)
        for arm in ARMS:
            arr = [by[task,seed,arm] for seed in range(n)]
            row = dict(task=task,arm=arm,n=n,chunks=sum(r["chunks"] for r in arr),
                       worker_seconds=sum(r["seconds"] for r in arr))
            for name in binary:
                row[name] = sum(r[name] for r in arr)
                row[name+"_rate"] = row[name]/n
            for name in measures:
                row[name] = median(r[name] for r in arr)
                row[name+"_n"] = sum(r[name] is not None for r in arr)
            summary.append(row)
        for left,right in (("A","Base"),("B","Base"),("B","A")):
            for name in (*binary,*measures):
                values = [(by[task,s,left][name],by[task,s,right][name]) for s in range(n)]
                diff = [x-y for x,y in values if x is not None and y is not None]
                item = dict(task=task,contrast=left+"-"+right,metric=name,n_total=n,n_paired=len(diff),
                            delta_mean=st.mean(diff) if diff else None,delta_median=median(diff))
                if name in binary:
                    win,loss = diff.count(1),diff.count(-1)
                    m = win+loss
                    p = min(1.,2*sum(math.comb(m,i) for i in range(min(win,loss)+1))/2**m)
                    item.update(fail_to_success=win,success_to_fail=loss,ties=n-m,paired_exact_p=p)
                contrasts.append(item)
    return {"eval-episodes":rows,"eval-pairs":pairs,"eval-summary":summary,"eval-contrasts":contrasts}


def summarize(args):
    folder = local(P/"queue"/args.batch)
    info = read(folder/"eval.json")
    assert info["batch"] == args.batch and info["training"] == args.train and info["base"] == backbone(False)
    checked(folder/"config.json",info["config_sha256"])
    config = read(folder/"config.json")
    assert config["count"] == 60 and config["gpus"] == "3456" and config["lanes"] == 3
    assert len(info["jobs"]) == len(list(folder.glob("job-*.json"))) == 60
    missing = [i for i in range(60) if not (P/"done"/f"{args.batch}-{i:03d}.json").exists()]
    if missing:
        raise SystemExit(f"INCOMPLETE {60-len(missing)}/60. Missing job indices {missing}. No aggregate published.")
    meta, tables = training(args.train,info["early_round"])
    assert all(info[k] == v for k,v in meta.items())
    rows = []
    for i,spec in enumerate(jobs(meta["specs"])):
        fn = f"job-{i:03d}.json"
        checked(folder/fn,info["jobs"][fn])
        expected = dict(**spec,batch=args.batch,id=f"{args.batch}-{i:03d}")
        assert read(folder/fn) == expected
        rows.append(trial(expected,info["sha"]))
    tables.update(summaries(rows))
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/"eval-manifest.json").exists()
    assert all(not (OUT/(name+".csv")).exists() for name in tables)
    files = {}
    for name,data in tables.items():
        guard()
        path = OUT/(name+".csv")
        with path.open("x",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
            w.writeheader()
            w.writerows(data)
        files[path.name] = sha(path)
    put(OUT/"eval-manifest.json",dict(**info, summary_sha=args.sha, complete=True,n_trials=len(rows),
        queue_sha256=sha(folder/"eval.json"),files=files,
        process_window="Recorded hold-complete safe samples through first safe table contact without lift. "
        "Uses live chunk measurements with the final sample replaced by the drained endpoint. "
        "Includes hovering after hold, excludes unsafe frames. Separately, descending_* selects live "
        "frames with >=1 mm height reduction from the preceding safe post-hold block, before loss or "
        "through first placement. Empty windows are missing, never zero.",
        counting="Success uses only the settled native evaluator. Binary outcomes are counts over all seeds. "
        "Process summaries are medians across available per-episode medians in degrees and mm. "
        "Contrasts are left minus right. Exact paired binary p-values are exploratory, unadjusted. "
        "Training binary_success is a branch fraction, separate from mean_reward. Group grad_norm is cumulative."))
    print("EVAL_COMPLETE",len(rows),OUT,tables["eval-summary"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    parser.add_argument("mode",choices=("queue","summarize"))
    parser.add_argument("train")
    parser.add_argument("batch")
    parser.add_argument("--early-round",type=int)
    args = parser.parse_args()
    os.umask(0o077)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and args.train != args.batch
    assert all(t.isalnum() and len(t)<=64 for t in (args.train,args.batch))
    check(args.sha)
    if args.mode == "queue":
        publish(args)
    else:
        assert args.early_round is None
        summarize(args)
