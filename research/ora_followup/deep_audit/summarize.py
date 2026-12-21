"""Amax only. Invoke with run_card and station Python. Never import CUDA or start a trial."""
from __future__ import annotations
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import time
from collections import Counter, defaultdict
from statistics import mean

sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import (ROOT, META, BASE, ALL, ABLATE, FRESH, PREGRASP, FACTOR, SUPPLEMENT,
                    ZERO, DISCRETE, REVISION, verify_host, mark, read, sha, SPLITS, audit)
from aggregate import dist, aggregate, csv_file
from phases import phases

POINTS = ("t_grasp","t_pre_release","t_post_release_1","t_settled","terminal")
NUMBERS = ("xy_mm","overhang_mm","aligned_overhang_mm","height_mm","bottom_gap_mm","axis_err_deg",
           "abs_yaw_err_deg","upright_err_deg","local_z_tilt_deg","eccentricity_mm",
           "relative_yaw_deg","wrist_margin_deg","v_mm_s","omega_rad_s")


def phase_tables(records,out):
    events, episodes, times, totals, counts = [], [], [], [], []
    for row in records:
        ep = row["episode"]
        episodes.append(ep)
        for i,e in enumerate(row["events"]):
            item = dict(task=ep["task"], seed=ep["seed"], success=ep["success"], arm=ep["arm"],
                        privileged=ep["privileged"], split=ep["split"], event=i)
            events.append(dict(**item, **{k:v for k,v in e.items() if k not in POINTS}))
            for moment in POINTS:
                v = e.get(moment)
                if v:
                    yy = v.get("yaw_err_deg")
                    times.append(dict(**item, body=e["body"],side=e["side"],point=moment,
                        category=e["category"],kind=e["kind"],settled_source=e.get("settled_source"),
                        abs_yaw_err_deg=abs(yy) if yy is not None else None, **v))
    for task in sorted({x["task"] for x in episodes}):
        for split,seeds in SPLITS.items():
            ids = [x["seed"] for x in episodes if x["task"] == task and x["seed"] in seeds]
            for success in (True,False,None):
                def include(x):
                    return x["task"] == task and x["seed"] in ids and (success is None or success==x["success"])
                trial = [x for x in episodes if include(x)]
                rows = [x for x in events if include(x)]
                meta = dict(task=task,split=split,success_group="any" if success is None else str(success),
                            n_episodes=len(trial),arm="base",privileged=False)
                for category in sorted({x["category"] for x in rows}):
                    sub = [x for x in rows if x["category"]==category]
                    counts.append(dict(**meta,category=category,event_rows=len(sub),
                                       episode_seeds=sorted({x["seed"] for x in sub})))
                for point in POINTS:
                    pts = [x for x in times if include(x) and x["point"]==point and x["kind"]=="grasp"]
                    for col in NUMBERS:
                        by_seed = defaultdict(list)
                        for x in pts:
                            if x.get(col) is not None:
                                by_seed[x["seed"]].append(x[col])
                        if by_seed:
                            # Avoid weighting a long repeated pickup sequence as many independent trials.
                            stats = dist(dist(xs)["median"] for xs in by_seed.values())
                            totals.append(dict(**meta,point=point,metric=col,events=sum(map(len,by_seed.values())),
                                               **stats))
    for name,rows in (("event_points",times),("events",events),("physics",episodes),
                      ("phase_quantiles",totals),("phase_categories",counts)):
        csv_file(out/(name+".csv"),rows)
    audit.save(out/"physical_evidence.json",records)


def resources(j,d):
    start = read(d/"start.json")
    with (d/"gpu.csv").open() as f:
        rows = [r for r in csv.reader(f) if len(r)==6 and r[4].strip().isnumeric()]
    stage = next(name for name,jobs in (("P1",BASE),("supplement",SUPPLEMENT),("zero",ZERO),
                 ("2A",ABLATE),("2B",FACTOR),("pregrasp",PREGRASP),("3A",FRESH),("3B",DISCRETE)) if j in jobs)
    return dict(arm=j[0],task=j[1],seed=j[2],split="exploratory" if j[2]<5 else "held_out",
                stage=stage, gpu=start["gpu"],start=start["time"],free=start["available"],
                commit=start["commit"],samples=len(rows),mean_util=mean(float(r[4]) for r in rows) if rows else None,
                max_sampled_mib=max([int(r[2]) for r in rows],default=None))


def package():
    fd = verify_host()
    assert fd >= 0 and shutil.disk_usage(ROOT).free > 100<<30
    final = "--final" in sys.argv
    assert not final or (ROOT/"complete.json").is_file()
    out = ROOT/f"audit-{time.time_ns()}"
    out.mkdir()
    print("AUDIT",out)
    available = [j for j in ALL if mark(j).is_file()]
    rows, physics = [],[]
    checks = 0
    for j in available:
        r = read(mark(j))
        p = Path(r["path"])
        assert sha(p/"episode_trace.jsonl") == r["trace_sha256"] and sha(p/"summary.json") == r["summary_sha256"]
        if r.get("reuse"):
            continue
        for rel,expect in r["files"].items():
            assert sha(p/rel) == expect, str(p/rel)
            checks += 1
        d = p.parents[3]
        assert r["active_sha256"] == sha(d/"active.json")
        rows.append(dict(**resources(j,d),end=r["audit_time"],elapsed_s=r["elapsed"],
                         privileged=r["privileged"],matched=r.get("match"),zero=r.get("zero")))
        if j in BASE:
            physics.append(phases(p))
        print("CHECKED",j,checks,flush=True)
    phase_tables(physics,out)
    csv_file(out/"resources.csv",rows)
    issues = [read(f) for f in sorted((ROOT/"attempts").glob("*/*/failure.json"))]
    audit.save(out/"isolated.json",issues)
    excluded = []
    for ticket in sorted((META/"frame-invalid").glob("*.json")):
        r = read(ticket)
        p = Path(r["path"])
        assert all(sha(p/name) == digest for name,digest in r["files"].items())
        assert not final or p != Path(read(META/ticket.name)["path"])
        excluded.append(dict(job=r["job"], commit=r["commit"], path=str(p),
                             elapsed_s=r["elapsed"], chunks=r["chunks"], changed_chunks=len(r["changed"]),
                             ticket_sha256=sha(ticket), trace_sha256=r["trace_sha256"],
                             reason="live grasp frame used as encoder axes", scored=False))
    audit.save(out/"frame_excluded.json",excluded)
    result = aggregate(out)
    if final:
        assert len(physics)==70 and result["complete"] and all(read(mark(j))["match"] for j in ZERO)
        # Hash all source data, including quarantined outputs, raw frames and logs. The
        # immutable episode manifests are cross-checked separately above. Exclude the
        # caller's active audit output and mutable lock files.
        with gzip.open(out/"source.sha256.gz","xt") as f:
            for src in sorted(ROOT.rglob("*")):
                if (src.parts[len(ROOT.parts)].startswith(("audit-","source-")) or not src.is_file()
                        or src.suffix in (".lock",".lease",".tmp") or src.is_symlink()):
                    continue
                print(sha(src),str(src.relative_to(ROOT)),sep="  ",file=f)
    audit.save(out/"status.json",dict(analysis_commit=os.environ["PROBE_SHA"],revision=REVISION,
              final=final, jobs=result["counts"], raw_audited=checks, phase_episodes=len(physics),
              failures=len(issues), created=time.time(),disk_free=shutil.disk_usage(ROOT).free))
    manifest = {f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()}
    with (out/"SHA256SUMS").open("x") as f:
        for name,h in manifest.items():
            print(h,name,sep="  ",file=f)
    assert all(sha(out/name)==h for name,h in manifest.items())
    print("REPORT",out,sha(out/"SHA256SUMS"),result["counts"],flush=True)


if __name__ == "__main__":
    package()
