"""Independent post-run integrity and cost review. Amax, station Python, run_card.

Pass the audit-N directory name and SHA256SUMS digest printed on the final
REPORT line. Do not rewrite the snapshot when its own logs have grown.
"""
import csv
import gzip
import hashlib
import os
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import csv_file
from design import ALL, META, ROOT, REVISION, audit, mark, read, sha, verify_host
from summarize import resources


def entries(stream):
    seen = set()
    for line in stream:
        digest, name = line.rstrip("\n").split("  ", 1)
        assert re.fullmatch(r"[0-9a-f]{64}", digest) and name not in seen
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        seen.add(name)
        yield name, digest


def appended(path, expected):
    """Only accept an exact old digest at a complete line boundary."""
    h = hashlib.sha256()
    length = 0
    with path.open("rb") as f:
        for line in f:
            if h.hexdigest() == expected:
                return length
            h.update(line)
            length += len(line)
    return None


def source_check(folder, covered):
    counts, changes = Counter(), []
    with gzip.open(folder/"source.sha256.gz", "rt") as f:
        for name, expected in entries(f):
            path = ROOT/name
            assert path.resolve(strict=True) == path
            actual = sha(path)
            counts["total"] += 1
            if actual == expected:
                counts["equal"] += 1
            else:
                eligible = re.fullmatch(r"logs/(?:audit-final|batch|dispatch|reset-review)-[0-9-]+\.log", name)
                boundary = appended(path, expected) if eligible else None
                assert boundary is not None, f"Unexpected digest change for {name}"
                changes.append(dict(path=name, previous=expected, prefix_bytes=boundary, now=actual))
            covered.discard(name)
            if counts["total"] % 50000 == 0:
                print("REHASHED", counts["total"], flush=True)
    assert not covered, sorted(covered)[:3]
    return dict(**counts, appended_logs=changes)


def budget(rows, dimension, group):
    def timestamp(value):
        return datetime.fromtimestamp(value, timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    first, last = min(r["start"] for r in rows), max(r["end"] for r in rows)
    samples = sum(r["samples"] for r in rows)
    util = sum(r["samples"] * r["mean_util"] for r in rows if r["samples"])
    peaks = [r["max_sampled_mib"] for r in rows if r["max_sampled_mib"] is not None]
    return dict(dimension=dimension, group=group, n=len(rows), start=timestamp(first), end=timestamp(last),
                window_s=last-first, occupied_s=sum(r["end"]-r["start"] for r in rows),
                episode_s=sum(r["elapsed_s"] for r in rows), samples=samples,
                sampled_util_pct=util/samples if samples else None,
                highest_mib=max(peaks, default=None), min_free_disk_gib=min(r["free"] for r in rows)/2**30)


def run(folder, pin):
    fd = verify_host()
    assert fd >= 0 and shutil.disk_usage(ROOT).free > 100 << 30
    assert re.fullmatch(r"audit-[0-9]+", folder)
    out = ROOT/folder
    assert out.resolve(strict=True) == out and sha(out/"SHA256SUMS") == pin
    with (out/"SHA256SUMS").open() as f:
        checked = dict(entries(f))
    assert set(checked) == {p.name for p in out.iterdir()} - {"SHA256SUMS"}
    for name, digest in checked.items():
        assert sha(out/name) == digest, name
    status = read(out/"status.json")
    assert status["final"] and status["revision"] == REVISION
    complete = read(ROOT/"complete.json")
    assert complete["commit"] == status["analysis_commit"] and complete["total"] == len(ALL)
    with (out/"resources.csv").open() as f:
        records = list(csv.DictReader(f))
    tickets, aliases, skips = [], [], []
    required = {"complete.json", "interface.json"}
    for j in ALL:
        path, skip = mark(j), mark(j).with_suffix(".skip")
        assert path.is_file() != skip.is_file(), j
        required.add(str((path if path.is_file() else skip).relative_to(ROOT)))
        if skip.is_file():
            skips.append(j)
            continue
        t = read(path)
        assert tuple(t["job"]) == j
        (aliases if t.get("reuse") else tickets).append(t)
    rejected = sorted((META/"frame-invalid").glob("*.json"))
    required.update(str(p.relative_to(ROOT)) for p in rejected)
    amounts = dict(unique_new=len(tickets), aliases=len(aliases), inapplicable=len(skips))
    assert all(status["jobs"][k] == n for k,n in amounts.items())
    assert complete["verified"] == len(tickets)+len(aliases)
    assert len(records) == len(tickets) and len(rejected) == len(read(out/"frame_excluded.json"))
    rows = []
    for i, t in enumerate(tickets + [read(p) for p in rejected]):
        p = Path(t["path"])
        assert p.resolve(strict=True).is_relative_to(ROOT/"attempts")
        d = p.parents[3]
        required.update(str((p/f).relative_to(ROOT)) for f in t["files"])
        required.update(str((d/f).relative_to(ROOT)) for f in ("start.json","active.json","gpu.csv"))
        rec = dict(**resources(tuple(t["job"]), d), end=t["audit_time"], elapsed_s=t["elapsed"])
        assert str(rec["gpu"]) in {"1","3","4","5","6"}
        if i < len(tickets):
            for field in ("arm","task","seed","commit","stage","samples","gpu","start","end","elapsed_s"):
                assert str(rec[field]) == records[i][field], (i, field)
        else:
            rec["stage"] = "frame_excluded"
        rows.append(rec)
    current = rows[:len(tickets)]
    groups = [budget(rows, "total", "including_excluded"), budget(current, "total", "valid")]
    for column in ("stage", "gpu", "commit"):
        pool = rows if column == "stage" else current
        for value in dict.fromkeys(r[column] for r in pool):
            groups.append(budget([r for r in pool if r[column] == value], column, value))
    print("VERIFIED_TABLES", len(checked), "REQUIRED_SOURCES", len(required), flush=True)
    raw = source_check(out, required)
    dest = ROOT/f"closeout-{time.time_ns()}"
    dest.mkdir()
    csv_file(dest/"costs.csv", groups)
    audit.save(dest/"verification.json", dict(commit=os.environ["PROBE_SHA"], final=folder,
               digest=pin, tables=len(checked), tickets=amounts, excluded=len(rejected), snapshot=raw,
               notes=["Scope is the original final source snapshot, not files added afterwards.",
                      "Only the listed logs differ; their old SHA matches the stated byte prefix.",
                      "Windows overlap. Occupied seconds sum worker launch through ticket verification.",
                      "GPU and commit groups include valid runs only. Device utilization is sample weighted.",
                      "Sampling covers the whole card, not peak process allocations. Disk free at launch."]))
    with (dest/"SHA256SUMS").open("x") as f:
        for name in ("costs.csv","verification.json"):
            print(sha(dest/name),name,sep="  ",file=f)
    print("CLOSEOUT_DONE", dest, sha(dest/"SHA256SUMS"), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
