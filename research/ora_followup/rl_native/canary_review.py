"""CPU audit of immutable native canary results. Publish summaries without raw texts or models."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

P = Path("/data1/workspace/gaoyuxuan2/ora-runtime/followup-05-rl-native")
REPO = P/"src"
CH = ("think", "action", "done")
KNAP = "reasoning_pnp_d_knapsack"
MIRROR = "reasoning_pnp_a_mirror_image"
PLATES = "load_plates_into_dish_rack"


def read(path):
    assert path.resolve(strict=True) == path and path.is_relative_to(P)
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(name, obj):
    with (out/name).open("x") as f:
        print(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), file=f)


def table(name, rows, default=()):
    keys = list(dict.fromkeys([*default, *(k for row in rows for k in row)]))
    assert keys
    with (out/name).open("x", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


def flatten(row):
    values = {k:v for k,v in row.items() if not isinstance(v,(dict,list))}
    for c, data in row.get("channels",{}).items():
        values.update({f"{c}_{k}":v for k,v in data.items()})
    return values


def audit_b(paths):
    records, tests, sources = [], [], []
    for path in paths:
        s = read(path/"summary.json")
        assert s["step_a_sha256"] == digest(a/"summary.json")
        sources.append(dict(path=str(path), sha=s["sha"], digest=digest(path/"summary.json"),
                            error=s.get("error"), gate=s["gate_pass"]))
        if (path/"short.json").exists():
            doc = read(path/"short.json")
            runs = doc["measurements"]
            for pair, m in doc.get("comparisons", {"0-1":doc}).items():
                i,j = map(int,pair.split("-"))
                tests.append(dict(run=path.name, sha=s["sha"], passed=doc["pass"], pair=pair,
                                  checkpoint_i=runs[i]["checkpoint"], checkpoint_j=runs[j]["checkpoint"],
                                  loss_i=runs[i]["loss"], loss_j=runs[j]["loss"],
                                  relative_l2=m["relative_l2"], cosine=m["cosine"]))
        if not s.get("group"):
            continue
        group = s["group"]
        calls = [p["successful_backward_calls"] for p in group["passes"]]
        counts = {key:sum(p[key] for p in calls) for key in calls[0]}
        records.append(dict(run=path.name,sha=s["sha"],arm=s["arm"],passed=s["gate_pass"],
                            projections=s["projections"],params=s["trainable_params"],
                            wall_s=group["group_wall_s"],backward_s=group["backward_s"],
                            windows=sum(p["windows"] for p in group["passes"]),
                            grad_norm=group["cumulative_grad_norm"],finite=group["finite"],
                            **group["memory"], **counts, **group["grad_norm"],
                            **{"sum_"+k:v for k,v in group["channel_sum_vs_full"].items()}))
    table("backward.csv",records,["arm","passed"])
    table("checkpoint.csv",tests)
    return sources


def paired(eval_rows,selection):
    values = {(r["task"],r["seed"],r["adapter_file"]):r for r in eval_rows}
    assert len(values)==len(eval_rows)
    pairs, summary = [], []
    for i in selection.get("evaluated",[]):
        if not i:
            continue
        which = f"adapter-{i:02d}.pt"
        for task in (KNAP, MIRROR, PLATES):
            for seed in range(10 if task == KNAP else 5):
                old = values.get((task,seed,None))
                new = values.get((task,seed,which))
                complete = bool(old and new)
                row = dict(task=task,seed=seed,adapter=which,paired=complete)
                for name, trial in (("base",old),("candidate",new)):
                    if not trial:
                        continue
                    assert trial["policy_seed"] == 10000+seed
                    row.update({name+"_"+k:trial[k] for k in ("job_id","terminal_success","ever_success",
                                  "chunks","selected_score","placed_score","plan_parseable","plan_optimal")})
                if complete:
                    row["delta"] = int(new["terminal_success"])-int(old["terminal_success"])
                pairs.append(row)
            for lo, hi in ([(0,4),(5,9),(0,9)] if task==KNAP else [(0,4)]):
                sub = [r for r in pairs if r["adapter"]==which and r["task"]==task and
                       lo<=r["seed"]<=hi and r["paired"]]
                totals = {f"{name}_{k}":sum(r[f"{name}_{k}"] is True for r in sub)
                          for name in ("base","candidate")
                          for k in (("terminal_success","plan_parseable","plan_optimal")
                                    if task == KNAP else ("terminal_success",))}
                summary.append(dict(task=task, seeds=f"{lo}-{hi}", adapter=which, n=len(sub),
                                    gains=sum(r["delta"]==1 for r in sub),
                                    losses=sum(r["delta"]==-1 for r in sub), **totals))
    table("eval-pairs.csv",pairs,["task","seed","adapter","paired","base_terminal_success",
                                   "candidate_terminal_success","delta"])
    table("eval-summary.csv",summary,["task","seeds","adapter","n","gains","losses"])
    return summary


def audit_c(c):
    recovery = None
    if (c/"previous.json").exists():
        recovery = c
        link = read(c/"previous.json")
        c = Path(link["path"])
        old, new = read(c/"summary.json"), read(recovery/"summary.json")
        assert old["sha"] == link["sha"] and old["deadline"]==new["deadline"]==link["deadline"]
        assert old["status"]=="error" and new["iterations_done"]==0
        assert read(c/"selection.json")==read(recovery/"selection.json")
        for i in (1,2):
            name=f"adapter-{i:02d}.pt"
            assert digest(c/name)==digest(recovery/name)
    def opt(name):
        return read(c/name) if (c/name).is_file() else {}
    details = {f:opt(f+".json") for f in ("summary","trainer_exit","trainer_error","selection",
                                          "budget-cut","split_check","trainer_ready")}
    details["source_runs"] = [str(c)]
    if recovery:
        details.update(recovery_summary=new,
                       total_wall_s=new["started"]+new["seconds"]-old["started"],
                       recovered_missing=[read(x) for x in sorted((recovery/"missing").glob("*.json"))])
        details["source_runs"].append(str(recovery))
    curves, metrics, optim, durations = [], [], {}, []
    path = c/"trainer_progress.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if "episode" in event:
                ep = event["episode"]
                optim[Path(ep["path"]).name] = flatten(ep)
    for file in sorted(c.glob("iteration-*.json")):
        item = read(file)
        trainer = item["trainer"]
        assert digest(Path(trainer["adapter"])) == trainer["adapter_sha256"] == item["sha256"]
        curves.append(dict(**flatten(item), **{k:v for k,v in flatten(trainer).items() if k!="iteration"},
                           flags=",".join(item["flags"]), stop_reasons=",".join(item["stop_reasons"])))
    fields = ["iteration","optimizer_step","active_episodes","zero_var_group_frac","mean_reward",
              "policy_loss","clip_frac","mean_is_ratio","kl_to_ref","grad_norm"]
    fields.extend(f"{ch}_{k}" for ch in CH for k in ("mean_entropy","kl_to_ref","grad_norm"))
    table("iterations.csv",curves,fields)
    files = sorted((c/"metrics").glob("*.json"))
    if recovery:
        files.extend(sorted((recovery/"metrics").glob("*.json")))
    assert len(set(f.stem for f in files))==len(files)
    for file in files:
        src=file.parents[1]
        data = read(file)
        assert file.stem == data["job_id"]
        job = read(src/"done"/file.name)
        assert job["sha"]==read(src/"start.json")["sha"]
        assert read(src/"queue"/file.name)==read(c/"queue"/file.name)
        assert digest(src/"episodes"/file.stem/"think.jsonl")==data["think_sha256"]
        assert job["seed"] == data["seed"] and job["success"] == data["terminal_success"]
        assert data["task"] == job["task"] and job["policy_seed"] == data["policy_seed"]
        adapter = job["adapter_load"]
        row = dict(**flatten(data),source_run=src.name,git_sha=job["sha"],
                   gpu=job["gpu"],worker=job["worker"],load_s=adapter["load_s"],
                   bytes_copied=adapter["bytes_copied"],policy_pid=adapter["policy_pid"])
        assert adapter["adapter"] == data["adapter_file"]
        if adapter["bytes_copied"]:
            durations.append(adapter["load_s"])
        if data["stage"]=="train":
            assert data["task"]==KNAP and 20<=data["seed"]<120
            assert job["max_chunks"]==300 and not job["guard"] and job["route"]["top_k"]==0
            for k,v in job["channels"].items():
                row[k+"_rollout_entropy"] = v["mean_entropy"]
            if file.stem in optim:
                assert optim[file.stem]["reward"] == int(data["terminal_success"])
                row.update({"train_"+k:v for k,v in optim[file.stem].items() if k!="path"})
        else:
            assert data["seed"]<20 and job["max_chunks"]==1152 and job["guard"] and job["adaptive"]
            assert job["sampling"]==dict(text_temperature=0.,text_top_k=10,action_temperature=.05,action_top_k=25)
        metrics.append(row)
    table("episodes.csv",metrics,["job_id","stage","task","seed","policy_seed","iteration",
                                  "terminal_success","plan_parseable","plan_feasible","plan_optimal"])
    details["eval"] = paired([r for r in metrics if r["stage"]=="eval"],details["selection"])
    details["unscored_eval_jobs"] = sorted({f.stem for f in (c/"queue").glob("e*.json")}
                                           - {r["job_id"] for r in metrics})
    details["resources"] = {}
    for source in details["source_runs"]:
        details["resources"][source] = {}
        for log in sorted(Path(source).glob("pool-*/resources.jsonl")):
            points = [json.loads(s) for s in log.read_text().splitlines()]
            details["resources"][source][log.parent.name] = dict(peak_mib=max(x["used_mib"] for x in points),
                   min_free_disk_bytes=min(x["disk_free"] for x in points))
    details.update(hot_load_count=len(durations),hot_load_median=statistics.median(durations) if durations else None,
                   hot_load_max=max(durations,default=None),jobs=len(metrics),replayed=len(optim),
                   train_count=sum(m["stage"]=="train" for m in metrics),
                   terminal_success_train=sum(int(m["terminal_success"]) for m in metrics if m["stage"]=="train"),
                   all_policy_pids=sorted({m["policy_pid"] for m in metrics}))
    return details


if __name__ == "__main__":
    os.umask(0o077)
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and __debug__ and os.geteuid() and sys.flags.isolated
    sha, arg_a, arg_c, *runs = sys.argv[1:]
    assert Path.cwd()==P and Path(sys.prefix).resolve()==P/"venv-native"
    assert subprocess.check_output(["git","-C",REPO,"rev-parse","HEAD"],text=True).strip()==sha
    assert not subprocess.check_output(["git","-C",REPO,"status","--porcelain"])
    assert shutil.disk_usage(P).free>=200*2**30
    a = P/arg_a
    out = P/f"canary-review-{time.time_ns()}"
    out.mkdir()
    print("AUDIT_DIR",out)
    for name in ("shapes.csv","a2.json","a2.csv","summary.json"):
        src = a/name
        assert src.resolve(strict=True)==src and src.is_relative_to(P)
        shutil.copyfile(src,out/("alignment.json" if name=="summary.json" else name))
    index = dict(sha=sha, A=dict(run=str(a),sha=read(a/"summary.json")["sha"],
                                digest=digest(a/"summary.json")), B=audit_b([P/name for name in runs]))
    if arg_c!="-":
        index["C"]=audit_c(P/arg_c)
    dump("audit.json",index)
    sums = {f.name:digest(f) for f in sorted(out.iterdir())}
    dump("hashes.json",sums)
    print("AUDIT_OK",sums)
