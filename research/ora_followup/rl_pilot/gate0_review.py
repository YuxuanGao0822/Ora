"""Collect a failed Gate 0 on the CPU. No model import, training, or GPU allocation.

Read a completed fallback, the preflight logs and the pre-existing HF evidence.
Require an intact checkpoint identity, matched decoding, full trace coverage,
normal exit, no job locks and reservation processes actually present on all cards.
Write only a new evidence directory under the pilot root.
"""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import os
import shutil
import statistics
import subprocess
import sys

RT = Path.cwd()
P = RT / "followup-04-rl-pilot"
R = Path(__file__).resolve().parents[3]
JOB = RT / "followup-01"
TASK = "reasoning_pnp_d_knapsack"
CARDS = (1, 3, 4, 5, 6)
REV = "88b958391af7f29bcbbd166727d104d45391b713"
SG = "de700e693026ae36891047ba6524bd4ac74f17ce"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def history(seed):
    root = RT / ("followup-02-probes" if seed < 5 else "followup-03-deep-audit")
    control = read(root / "control" / f"base-{TASK}-{seed}.json")
    d = root/"base/v1"/TASK/f"seed-{seed:03d}" if seed < 5 else Path(control["path"])
    assert d.is_relative_to(root) and digest(d/"summary.json") == control["summary_sha256"]
    row = read(d / "summary.json")
    assert row["task"] == TASK and row["seed"] == seed and row["status"] == "complete"
    assert row["arm"] == "base" and row["base_revision"] == REV
    if seed == 0:
        assert digest(d/"episode_trace.jsonl") == control["trace_sha256"]
    return d, row, control["summary_sha256"]


def capture_cards():
    # /proc/locks avoids holding or writing job files, even briefly.
    locked = set()
    for line in Path("/proc/locks").read_text().splitlines():
        for field in line.split():
            if field.count(":") == 2:
                dev1, dev2, ino = field.split(":")
                locked.add((int(dev1, 16), int(dev2, 16), int(ino)))
    result = []
    for gpu in CARDS:
        stat = (JOB / f"job-{gpu}.lock").stat()
        key = os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino
        assert key not in locked

        def smi(query):
            return command("nvidia-smi", "-i", str(gpu), query, "--format=csv,noheader,nounits")

        used, pct = map(int, smi("--query-gpu=memory.used,utilization.gpu").split(","))
        pid, own = map(int, smi("--query-compute-apps=pid,used_gpu_memory").split(","))
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\x00").split(b"\x00")
        assert cmd[-3].endswith(b"/reserve_v2.py") and int(cmd[-2]) == gpu
        parent = int(cmd[-1])
        assert int(command("ps", "-p", str(pid), "-o", "ppid=")) == parent
        assert used >= 79871 and own >= 79840
        result.append(dict(card=gpu, used_mib=used, child_mib=own, util_pct=pct, child=pid,
                           parent=parent, job_locked=False))
    assert not (JOB / "RELEASE_RESERVE").exists()
    return result


def main():
    os.umask(0o077)
    assert __debug__ and os.geteuid() and R.is_relative_to(P) and P.resolve() == P
    expected, trial_id, logfile = sys.argv[1:]
    assert command("git", "-C", R, "rev-parse", "HEAD") == expected
    assert trial_id.startswith("hf-") and trial_id[3:].isdigit() and Path(logfile).name == logfile
    d = P / trial_id
    assert d.resolve() == d
    run = read(d / "summary.json")
    assert "EXIT_CODE=0" in (P/"logs"/logfile).read_text()
    result = read(d / "result.json")
    assert result["status"] == "complete" and result["success_trace_complete"]
    assert result["task"] == TASK and result["seed"] == 0 and result["policy_seed"] == 10000
    assert len(rows(d/"trial"/"physical.jsonl")) == result["chunks"]
    logs = P / "logs"
    receipt = P / "venv-sglang/lib/python3.12/site-packages/sglang/one_model_patch.json"
    assert read(receipt)["upstream_revision"] == SG and "file audit passed" in (logs/"verified.log").read_text()
    for name in ("sglang","sg-verified"):
        assert command("git","-C",P/"refs"/name,"rev-parse","HEAD") == SG
    errors = (logs/"wheel.log").read_text().split("START ")[1:]
    assert len(errors) == 2
    for backend, message in zip(("fa3","flashinfer"), errors):
        assert message.startswith(backend + "\n") and f"{backend} EXIT=1" in message
        assert "libnvrtc.so.13: cannot open shared object file" in message and "OMNI_READY" not in message
    build = (logs/"aotbuild.log").read_text()
    assert all(e in build for e in ("__nv_fp8_e8m0","__nv_cvt_float_to_e8m0","EXIT_CODE=255"))
    previous = [history(i) for i in range(8)]
    zero, old, _ = previous[0]
    match = ("policy_seed","prompt","image_quality","camera_shapes","decode_options","preset",
             "sim_clock","task","seed","chunk_budget")
    assert all(result[k] == old[k] for k in match)
    bench = []
    for _, row, sha in previous + [(d,result,digest(d/"result.json"))]:
        rec = {k:row[k] for k in ("task","seed","chunks","reasoning_turns","elapsed_seconds",
                                   "success","ever_success","termination_reason","policy_seed")}
        rec.update(source="HF_MLP_compile" if row is result else "HF_historical",
                   commit=row.get("commit",run["sha"]), summary_sha256=sha)
        bench.append(rec)

    turns = rows(d/"turns.jsonl")
    stats = run["compile"]
    assert stats["graphs"] and stats["real_compiled_calls"] and stats["turns"] == len(turns)
    assert all(t["turn"] == i for i,t in enumerate(turns,1))
    current = [t["ids"] for t in turns if t["kind"] == "action"]
    past = [t["action_tokens"] for t in rows(zero/"episode_trace.jsonl") if t["turn_type"] == "action"]
    assert len(current) == result["chunks"] and len(past) == old["chunks"]
    common = min(len(past), len(current))
    mismatch = [i for i,(a,b) in enumerate(zip(past,current),1) if a != b]
    same = dict(overlap=common, equal_actions=common-len(mismatch),
                first_action_mismatch=mismatch[0] if mismatch else None,
                identical_actions=current == past)
    # Raw HF turns include the forced opening token. Compare the text prefix
    # only after checking the historical serializer omitted it.
    first = turns[0]["ids"]
    reference = read(zero/"text_turns.json")[0]["token_ids"]
    assert first[0] == 248068
    prefix = next((i for i,(a,b) in enumerate(zip(first[1:],reference)) if a != b),
                  min(len(first)-1,len(reference)))
    same.update(opening_common_prefix=prefix, current_opening=len(first)-1,
                history_opening=len(reference))
    wall = {k:sum(t["seconds"] for t in turns if t["kind"] == k) for k in sorted({t["kind"] for t in turns})}
    counts = {k:sum(t["kind"] == k for t in turns) for k in wall}
    resources = rows(d/"resources.jsonl")
    samples = [r for r in resources if run["trial_start_s"] <= r["seconds"] <=
               run["trial_start_s"] + run["trial_wall_s"]]
    assert len(samples) >= 2
    # A sampled approximation. Discard the post-exit CPU counter drop.
    delta = [(b["live_process_cpu_seconds"]-a["live_process_cpu_seconds"], b["seconds"]-a["seconds"])
             for a,b in zip(samples,samples[1:]) if b["live_process_cpu_seconds"] >= a["live_process_cpu_seconds"]]
    resource = dict(mean_gpu_pct=statistics.mean(r["gpu_pct"] for r in samples),
                    cpu_cores=sum(x for x,_ in delta)/sum(y for _,y in delta),
                    samples=len(samples), peak_gpu_mib=run["peak_sampled"]["gpu_mib"],
                    peak_rss_mib=run["peak_sampled"]["rss_mib"])
    assert run["sha"] == result["revisions"]["ora"] and run["success"] == result["success"]
    groups = {}
    for n in (4,8):
        times = [e["elapsed_seconds"] for e in bench[:n]]
        groups[f"0-{n-1}"] = dict(mean_s=statistics.mean(times), median_s=statistics.median(times),
                                    min_s=min(times),max_s=max(times))
    files = [p for p in d.rglob("*") if p.is_file() and not p.is_relative_to(d/"cache")]
    files.extend(logs/f for f in ("aotbuild.log","wheel.log","fa3build.log","sginstall.log","kernel.elf",
                  "sgfetch.log","sgverify.log","sourcearchive.log","preflight.log","indexes.log","network.log",
                  "network2.log","verified.log","cu126.log","cmaketools.log","aotdeps.log", logfile))
    files.extend([P/"locked.txt",P/"compat.txt",P/"preinstalled.txt",receipt])
    files.extend((P/"refs").glob("*.orig"))
    inventory = {str(p.relative_to(P)): digest(p) for p in files}
    free = shutil.disk_usage(P).free
    assert free >= 200 * 2**30
    cards = capture_cards()
    out = P/"evidence"/("gate0-" + str(int(datetime.datetime.now().timestamp())))
    out.mkdir()
    for name, table in (("durations.csv",bench),("cards.csv",cards)):
        with (out/name).open("x",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    summary = dict(gate0="failed_shared_kernel", gate1="not_run", phase2="not_run",
                   sglang_completed=0, training_episodes=0, revision=REV, report_commit=expected,
                   sglang_revision=SG, receipt_sha256=digest(receipt), folder=d.name, fallback=run,
                   turn_counts=counts, turn_seconds=wall, comparison=same, resources=resource,
                   hf_history=groups, matched=list(match), cards=cards, free_bytes=free,
                   time=datetime.datetime.now().astimezone().isoformat())
    for name, data in (("gate0.json",summary),("hashes.json",inventory)):
        with (out/name).open("x") as f:
            print(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),file=f)
    print("CPU_REVIEW_OK",out,flush=True)


if __name__ == "__main__":
    main()
