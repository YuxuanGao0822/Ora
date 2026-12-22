"""CPU coordinator. The pools and trainer start exclusively under run_card.py.
No interactive credential access, remote services, or changes to pre-existing processes.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P, station = RT/"followup-05-rl-native", RT/"sim-v1/station/bin/python"
native = P/"venv-native/bin/python"
repo = P/"src"
KNAP, MIRROR, PLATES = "reasoning_pnp_d_knapsack", "reasoning_pnp_a_mirror_image", "load_plates_into_dish_rack"
GPUS = [3,4,5,6]
LIMIT = 12600
now = time.time


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".partial")
    with tmp.open("x") as f:
        print(json.dumps(data, ensure_ascii=False, allow_nan=False), file=f)
    assert not path.exists()
    tmp.rename(path)


def guard():
    if shutil.disk_usage(P).free < 200 * 2**30:
        raise RuntimeError("Disk reserve")


class Deadline(Exception):
    pass


def launch(g, program, *args):
    guard()
    assert g in GPUS + [1] and g not in processes and Path.cwd() == RT
    cmd = ["python3", "followup-01/run_card.py", str(g), native if g == 1 else station,
           "-IBu", HERE/program, sha, run, *args]
    with (run/f"launch-{g}.log").open("x") as log:
        processes[g] = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print("START", g, processes[g].pid, flush=True)


def monitor():
    guard()
    if now() >= deadline - 60:
        raise Deadline("budget including cleanup")
    issues = [*run.glob("error-*.json"), *run.glob("trainer_error.json")]
    if issues:
        raise RuntimeError(f"Child diagnostic {issues}")
    for g, p in processes.items():
        if g == 1 and ((run/"STOP_TRAINER").exists() or (run/"trained-08.json").exists()) and p.poll() in (0, None):
            continue
        if p.poll() is not None:
            raise RuntimeError(f"Card {g} child exited {p.returncode}")


def wait_for(paths):
    while not all(p.is_file() for p in paths):
        monitor()
        time.sleep(1)
    monitor()


def jobs(entries, it):
    from canary_metrics import episode_metrics
    info = {}
    for key, task, seed, ps, weight in entries:
        monitor()
        adapter = None if weight == 0 else f"adapter-{weight:02d}.pt"
        req = dict(task=task, seed=seed, policy_seed=ps, train=it > 0, adapter=adapter,
                   digest=digests[weight])
        write(run/"queue"/(key+".json"), req)
        info[key] = req
    pending = list(info)
    results = {}
    while pending:
        monitor()
        for key in pending.copy():
            if not it and (run/"missing"/(key+".json")).exists():
                print("MISSING",key,flush=True)
                pending.remove(key)
                continue
            if not (run/"done"/(key+".json")).is_file():
                continue
            spec = info[key]
            path = run/"episodes"/key
            row = episode_metrics(path, "train" if it else "eval", spec["task"], spec["seed"])
            row.update(job_id=key, iteration=it, adapter_file=spec["adapter"], seed=spec["seed"],
                       task=spec["task"], policy_seed=spec["policy_seed"], completed_unix=now())
            write(run/"metrics"/(key+".json"), row)
            results[key] = row
            pending.remove(key)
            print("EPISODE", key, row.get("terminal_success"), row.get("chunks"), len(pending),
                  round(now()-started,2), flush=True)
        if pending:
            time.sleep(1)
    return results


def loop():
    wait_for([run / "trainer_ready.json"] + [run / f"ready-{g}.json" for g in GPUS])
    print("POOLS_READY", round(now()-started,2), flush=True)
    incumbent, best, top = 0, None, -1.
    early = []
    budget_cut = False
    for it in range(1,9):
        begin = now()
        group_names, entries = [], []
        for gi, seed in enumerate(seeds[(it-1)*4:it*4]):
            keys = []
            for member in range(4):
                key = f"t{it:02d}-{gi:02d}-{member:02d}"
                keys.append(key)
                entries.append((key,KNAP,seed,200000+100*it+4*gi+member,incumbent))
            group_names.append(keys)
        rows = jobs(entries, it)
        assert len(rows) == 16
        ready = now()
        groups = [[str(run/"episodes"/k) for k in names] for names in group_names]
        write(run/f"train-{it:02d}.json", dict(groups=groups))
        done = run/f"trained-{it:02d}.json"
        wait_for([done])
        stats = read(done)
        mean = sum(int(r["terminal_success"]) for r in rows.values()) / 16
        assert abs(stats["mean_reward"] - mean) < 1.e-6
        digest_new = digest(run/f"adapter-{it:02d}.pt")
        digests[it] = digest_new
        if incumbent and mean > top:
            best, top = incumbent, mean
        rr = stats["repeated_chunk_rate"]
        flags = [k for k,v in stats["consecutive"].items() if v]
        early = sorted(stats["stop_reasons"])
        assert bool(early) == stats["should_stop"]
        data = dict(iteration=it, sampled_adapter=incumbent, new_adapter=it, sha256=digest_new,
                    flags=sorted(flags), stop_reasons=early, mean_repeated_chunk_rate=rr,
                    rollout_seconds=ready-begin, train_seconds=now()-ready, elapsed=now()-started,
                    trainer=stats)
        history.append(data)
        write(run/f"iteration-{it:02d}.json", data)
        incumbent = it
        print("ITERATION", it, mean, rr, stats["kl_to_ref"], early, round(now()-started), flush=True)
        if early or it == 8:
            break
        # Do not start a round we cannot expect to complete within the shared
        # cap, including the 5 waves of 12 evaluation jobs. No eval feedback.
        forecast = statistics.mean(x["rollout_seconds"]+x["train_seconds"] for x in history)
        reserve = max(1200., 5*statistics.mean(r["elapsed_seconds"] for r in rows.values()))
        if deadline-now() < forecast + reserve + 60:
            budget_cut = True
            write(run/"budget-cut.json", dict(after=it, remaining_s=deadline-now(),
                                               round_estimate_s=forecast, eval_reserve_s=reserve))
            break
    (run/"STOP_TRAINER").touch(exist_ok=False)
    # Best is a pre-update adapter actually scored in a later training batch.
    # No holdout data enter selection. Only alias a file that is byte-identical.
    target = best or incumbent
    candidates = [0, incumbent]
    if digests[target] != digests[incumbent]:
        candidates.append(target)
    write(run/"selection.json", dict(best=best, best_reward=top if best else None, final=incumbent,
                                     evaluated=candidates, early=early))
    evaluate(candidates)
    return "early_stop_evaluated" if early else ("budget_cut_evaluated" if budget_cut else "complete")


def evaluate(candidates, previous=None):
    cases = [(task, i) for i in range(5) for task in (KNAP,MIRROR,PLATES)]
    cases.extend((KNAP, i) for i in range(5,10))
    entries = [(f"e{index:02d}-{idx}",task,seed,10000+seed,weight)
               for index,(task,seed) in enumerate(cases) for idx,weight in enumerate(candidates)]
    if previous:
        remaining = []
        for entry in entries:
            key,task,i,ps,weight = entry
            name = key+".json"
            original = read(previous/"queue"/name)
            assert (original["task"],original["seed"],original["policy_seed"],original["digest"]) == (task,i,ps,digests[weight])
            if (previous/"metrics"/name).exists():
                assert (previous/"done"/name).exists()
                continue
            remaining.append(entry)
        entries = remaining
    jobs(entries, 0)


def continue_eval(previous):
    assert previous.resolve(strict=True)==previous and previous.parent==P
    prev = read(previous/"summary.json")
    assert prev["deadline"]==deadline and prev["gate_dirs"]==config["gate_dirs"]
    assert prev["status"]=="error" and prev["mode"]==mode and prev["iterations_done"]==2
    assert read(previous/"trainer_exit.json")["updates"]==2
    selection = read(previous/"selection.json")
    assert selection["evaluated"] == [0,2,1]
    for i in (1,2):
        name=f"adapter-{i:02d}.pt"
        sig=read(previous/f"trained-{i:02d}.json")["adapter_sha256"]
        assert digest(previous/name)==sig
        os.link(previous/name,run/name)
        digests[i]=sig
    write(run/"selection.json",selection)
    write(run/"previous.json",dict(path=str(previous),sha=prev["sha"],deadline=deadline))
    for gpu in GPUS:
        launch(gpu,"canary_pool.py",str(deadline))
    wait_for([run/f"ready-{g}.json" for g in GPUS])
    print("POOLS_READY", round(now()-started,2), flush=True)
    evaluate(selection["evaluated"],previous)
    return "eval_recovered" if not list((run/"missing").glob("*.json")) else "partial"


def gate(a_dir, b_dirs):
    guard()
    a = read(a_dir/"summary.json")
    assert a["gate_pass"] and a["a2"] and a["selected"] in ("split","whole")
    bs = [read(x/"summary.json") for x in b_dirs]
    assert {b["arm"] for b in bs} == {"all_lm","full_attn_only","gdn_only"} and len(bs) == 3
    for b in bs:
        assert b["gate_pass"] and b["mode"] == a["selected"] and b["group"]["finite"]
        assert b["step_a_sha256"] == digest(a_dir/"summary.json") and b["group"]["G"] == 4
        assert len(b["group"]["passes"]) == 4 and b["updates"] == 0
        if b["arm"] == "all_lm":
            assert b["short"]["pass"] and b["group"]["within_vram"]
        subprocess.run(["git","-C",repo,"merge-base","--is-ancestor",b["sha"],sha],check=True)
    return a["selected"]


def cleanup():
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    (run/"STOP").touch(exist_ok=True)
    # Give each pool time for normal EOF. Fallback targets only sessions
    # started below, with an identity check. Never signal a reservation.
    end = min(now()+40,deadline-12)
    while now() < end and any(p.poll() is None for p in processes.values()):
        time.sleep(.3)
    forced = []
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for g,p in processes.items():
            if p.poll() is None and os.getpgid(p.pid) == p.pid:
                os.killpg(p.pid,sig)
                forced.append([g,int(sig)])
        if any(p.poll() is None for p in processes.values()):
            time.sleep(3)
    pool_reports = {g: read(run/f"pool-{g}"/"exit.json") for g in GPUS
                    if (run/f"pool-{g}"/"exit.json").exists()}
    return dict(exit_codes={g:p.wait(timeout=3) for g,p in processes.items()}, forced=forced,
                pools=pool_reports)


def shutdown(sig, frame):
    raise RuntimeError(f"Coordinator interrupted by {sig}")


if __name__ == "__main__":
    assert __debug__ and os.geteuid() and sys.flags.isolated and Path.cwd() == RT
    assert Path(sys.prefix).resolve() == P/"venv-native" and HERE.parents[2] == repo
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.umask(0o077)
    sha = sys.argv[1]
    assert subprocess.check_output(["git","-C",repo,"rev-parse","HEAD"],text=True).strip() == sha
    assert not subprocess.check_output(["git","-C",repo,"status","--porcelain"])
    prior = Path(os.environ["CANARY_EVAL_FROM"]) if "CANARY_EVAL_FROM" in os.environ else None
    a_dir, *b_dirs = [Path(name) for name in sys.argv[2:]]
    assert all(x.resolve() == x and x.parent == P for x in (a_dir,*b_dirs))
    mode = gate(a_dir,b_dirs)
    started = now()
    # An infrastructure retry before sampling may only consume the remainder.
    clock_file = P/"canary-c-clock.json"
    if not clock_file.exists():
        write(clock_file,dict(started=started, deadline=started+LIMIT))
    clock = read(clock_file)
    deadline = clock["deadline"]
    assert deadline-clock["started"] == LIMIT and started < deadline <= started + LIMIT
    run = P/f"canary-c-{time.time_ns()}"
    run.mkdir()
    for sub in ("queue","claimed","episodes","done","metrics","missing"):
        (run/sub).mkdir()
    processes, history, digests = {}, [], {0:None}
    seeds = random.Random(6101).sample(list(range(21,120)),32)
    config = dict(sha=sha,started=started,deadline=deadline,mode=mode,
                  train_seeds=seeds,iterations=8,group_size=4,train_budget=300,eval_budget=1152,
                  gate_dirs=[str(x) for x in (a_dir,*b_dirs)])
    print("C_DIR",run,flush=True)
    for file in ("start.json","config.json"):
        write(run/file,config)
    status = "error"
    for s in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(s,shutdown)
    try:
        output = subprocess.check_output([station,"-IBu",HERE/"split.py",sha],cwd=P,text=True,timeout=120)
        print(output,flush=True)
        split = Path(output.split("SPLIT_OK ")[-1].strip())
        assert split.parent == P and split.resolve(strict=True) == split
        fresh, previous = read(split),read(P/"evidence/split.json")
        assert fresh["revisions"]["ora"] == sha
        for key in ("source_sha256","entries","overlap","unordered_overlap"):
            assert fresh[key] == previous[key]
        write(run/"split_check.json", dict(source=str(split),sha256=digest(split),
                previous_sha256=digest(P/"evidence/split.json"),same_entries=True))
        if prior:
            status = continue_eval(prior)
        else:
            launch(1,"canary_train.py")
            for gpu in GPUS:
                launch(gpu,"canary_pool.py",str(deadline))
            status = loop()
    except Deadline:
        status = "wall_limit"
        print("C_TIME_CAP", now()-started, flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        safety = cleanup()
        result = dict(**config, **safety, status=status, seconds=now()-started,
                      iterations_done=len(history), finished=len(list((run/"done").glob("*.json"))),
                      queued=len(list((run/"queue").glob("*.json"))))
        print("C_END",result,flush=True)
        write(run/"summary.json",result)
