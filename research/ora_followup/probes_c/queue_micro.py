"""Fixed 35-trial queue. Only invoke via run_card.py in the station environment."""
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "probes"))
import lane as l
import audit
from audit import RT, ROT, MIR, OFFSET, ROD, read, save, sha

ROOT = RT / "followup-03-micro"
META = ROOT / "control"
PREVIOUS = "0b57d290791c2a282b1e75138edd15054839478a"
REVIEW = "0ca494dc9962bf4ea02a71d79951deaef71a8e0be93d7014d59cc2faf5adc27b"
l.ROOT, l.META, l.HERE = ROOT, META, HERE
from lane import log, key, trial, mark, serial

GRID = [(ROT, 1), (ROT, 4), *((MIR, i) for i in range(1, 5)), *((OFFSET, i) for i in range(4))]
ZEROS = [("zero", MIR, 2), ("zero", ROD, 0), ("zero_spatial", ROD, 2),
         ("zero_spatial", MIR, 3), ("zero", MIR, 1), ("zero", ROT, 4),
         ("zero", OFFSET, 3), ("zero_spatial", ROT, 1), ("zero", ROD, 2), ("zero", MIR, 3)]
PREFILL = [("prefill", ROT, i) for i in (3, 0, 2)]
ACTION = [("micro_spatial", ROD, i) for i in (2, 0)] + [
    (a, t, k) for t, k in GRID for a in ("micro_spatial", "micro")]
JOBS = ZEROS[:4] + PREFILL[:1] + ZEROS[4:] + PREFILL[1:] + ACTION


def setup():
    assert len(JOBS) == len(set(JOBS)) == 35
    fd = l.verify()
    subprocess.run(["git", "-C", l.REPO, "diff", "--quiet", PREVIOUS, "--", "ora",
                    "research/ora_followup/probes", "research/ora_sim", "research/ora_baseline"], check=True)
    assert sha(audit.ROOT / "audit-reviewed-1797801367/pairs.json") == REVIEW
    assert ROOT.is_dir() and ROOT.resolve() == ROOT
    with serial():
        if not (ROOT / "plan.json").exists():
            save(ROOT / "plan.json", dict(jobs=JOBS, old_commit=PREVIOUS, old_pairs_sha256=REVIEW,
                 initial_commit=l.COMMIT, revision=audit.REVISION))
        assert read(ROOT / "plan.json")["jobs"] == [list(j) for j in JOBS]
    return fd


def verify(j):
    a, t, k = j
    p = trial(j)
    ref = "spatial" if a.endswith("_spatial") or a == "prefill" else "base"
    old = audit.ROOT / ref / "v1" / t / p.name
    c = read(audit.ROOT / "control" / (key((ref, t, k)) + ".json"))
    r, b = read(p / "summary.json"), read(old / "summary.json")
    assert b["commit"] == c["commit"] == PREVIOUS and c["summary_sha256"] == sha(old / "summary.json")
    assert (r["arm"], r["task"], r["seed"]) == j
    assert r["trace_matches_worker"] and r["hello_verified"] and r["base_revision"] == audit.REVISION
    assert r["status"] == "complete" or (r["termination_reason"] == "token_limit" and not r["success"])
    assert r["commit"] == r["revisions"]["ora"]
    assert all(r.get(f) == b.get(f) for f in (*audit.CONFIG, "prompt", "base_revision", "stride"))
    assert r["backend"] == "Transformers BF16 SDPA" and r["chunk_budget"] == 1152
    rec, orig = audit.read_trace(p, r), audit.read_trace(old, b)
    assert orig["trace_sha256"] == c["trace_sha256"]
    h = read(p / "opening_input.json")
    assert h["verified"] and h["prefill"] == (a == "prefill")
    assert rec["rgbs"][0] == orig["rgbs"][0] == h["jpeg_sha256"]
    assert rec["states"][0] == orig["states"][0]
    assert rec["geometry"]["initial"] == orig["geometry"]["initial"]
    assert h["effective_prompt"] == h["original_prompt"] + (
        "\n" + orig["geometry"]["initial"]["prompt"] if a.endswith("_spatial") else "")
    changes = []
    count = 0
    with (p / "plans.jsonl").open() as f:
        for count, line in enumerate(f, 1):
            z = json.loads(line)
            assert z["chunk"] == count and z["changed"] == (z["before"] != z["sent"])
            if z["changed"]:
                changes.append(count)
    assert count == r["chunks"] and (not changes or j in ACTION)
    exact = {field: rec[field] == orig[field] for field in ("actions", "states", "rgbs", "scores")}
    diffs = {}
    for field in exact:
        u, v = rec[field], orig[field]
        diffs[field] = next((i for i in sorted(u.keys() | v.keys()) if u.get(i) != v.get(i)), None)
    if a == "prefill":
        matched = None
    elif not changes:
        matched = all(exact.values()) and all(r[f] == b[f] for f in audit.OUTCOME)
    else:
        # First modified chunk k can change the end of k-1 through FOH.
        end = changes[0]
        matched = all(diffs[f] is None or diffs[f] > end - offset for f, offset in
                      (("actions", 0), ("states", 1), ("rgbs", 1), ("scores", 2)))
    evidence = dict(job=j, gpu=l.GPU, commit=r["commit"], reference=ref, reference_sha256=c["trace_sha256"],
                    success=r["success"], chunks=count, changes=changes, equal=exact,
                    first_difference=diffs, matched=matched, trace_sha256=rec["trace_sha256"],
                    files={f.name: sha(f) for f in p.iterdir() if f.is_file()})
    assert "poses.jsonl.gz" in evidence["files"]
    with serial():
        save(mark(j), evidence)
    log("VERIFIED", j, r["success"], count, "modified", len(changes), "paired", matched, diffs)


def claim():
    with serial():
        finished = {j: read(mark(j)) for j in JOBS if mark(j).is_file()}
        if len(finished) == len(JOBS) and not (ROOT / "complete.json").exists():
            save(ROOT / "complete.json", dict(jobs=[finished[j] for j in JOBS], commit=l.COMMIT))
        if (META / "pause").exists():
            return
        for j in JOBS:
            if j in finished or trial(j).exists():
                continue
            if j in ACTION:
                controls = [z for z in ZEROS if (z[1] == ROD) == (j[1] == ROD)
                            and z[0].endswith("_spatial") == j[0].endswith("_spatial")]
                if not any(finished.get(z, {}).get("matched") for z in controls):
                    continue
            lease = (META / (key(j) + ".lease")).open("a")
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lease.close()
                continue
            return j, lease


def main():
    fd = setup()
    log("LANE", l.GPU, l.COMMIT)
    while True:
        l.check_head()
        work = claim()
        if not work:
            log("NO_AVAILABLE_JOBS", sum(mark(j).is_file() for j in JOBS))
            return
        j, lease = work
        a, t, k = j
        with lease:
            with socket.socket() as s, socket.socket() as b:
                for x in (s, b):
                    x.bind(("127.0.0.1", 0))
                ports = [str(x.getsockname()[1]) for x in (s, b)]
            env = dict(os.environ, ORA_PROBE_ARM=a, ORA_PROBE_ACTIVE=str(META / f"{time.time_ns()}-{l.GPU}.active"))
            cmd = [l.STATION, "-IBu", HERE / "run.py", "--suite", "v1", "--task", t, "--seed", str(k),
                   "--out", ROOT / a, "--model-port", ports[0], "--station-port", ports[1], "--stride", "16"]
            log("START", j)
            subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, pass_fds=(fd, lease.fileno()), check=True)
            verify(j)


if __name__ == "__main__":
    main()
