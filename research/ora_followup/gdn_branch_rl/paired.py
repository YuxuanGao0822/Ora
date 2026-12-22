"""Interleave two policy versions without training on stale branches.

Run the CPU coordinator after the physical, scan and joint update gates only.
The generation pool stays warm across versions. One trainer handles A and B,
loading each arm's full adapter and optimizer state before its next update.
"""
import argparse
from pathlib import Path
import os
import random
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from experiment import START, DEADLINE, RT, P, check, guard, put, read, sha, TRAY, DISH, MIRROR
from queue08 import verified


def launch(version, tag, gpu, file, *argv):
    assert gpu in "13456"
    with (P/"logs"/f"{tag}-{gpu}.log").open("x") as log:
        return subprocess.Popen(["python3","followup-01/run_card.py",gpu,sys.executable,
                                 "-IBu",HERE/file,version,*argv],stdout=log,stderr=subprocess.STDOUT)


def preflight(args):
    gate = P/"gate"/args.gate
    evidence = read(gate/"gate.json")
    verify = read(gate/"update/metrics.json")
    assert evidence["launch_check"] and not evidence["errors"] and evidence["levels"]
    assert evidence["n_verified"]>=8 and evidence["n_scan"]==40 and evidence["continuity"]
    assert verify["stage"]=="gate" and verify["gate_pass"] and all(verify["tests"].values())
    assert verify["projected_16_s"]<=720 and verify["peak_gpu_gib"]<55
    assert not verify["optimizer_step"] and verify["window_turns"] in (2,4)
    assert set(verify["channels"])=={"action","think","done"}
    assert all(c["token_count"] and not c["sampled_missing"] and c["rollout_k3"]<.01
               for c in verify["channels"].values())
    snaps = verified()
    keys = sorted(k for k,v in snaps.items() if v)
    assert keys == evidence["verified_seeds"] and len(snaps)==24
    assert all(20<=k<=43 for k in keys)
    random.Random(829376).shuffle(keys)
    schedule = []
    for i in range(10):
        selected = [keys[(i*4+j)%len(keys)] for j in range(4)]
        schedule.append([dict(seed=s,snapshot=snaps[s],policy_seed=2000000+100*i+j*4+k,
                              decay_seed=3100000+100*i+j*4+k)
                         for j,s in enumerate(selected) for k in range(4)])
    return dict(sha=args.sha, gate=args.gate, levels=evidence["levels"],window_turns=verify["window_turns"],
                train_end=DEADLINE-args.eval_reserve,eval_reserve=args.eval_reserve,
                gate_hash=sha(gate/"update/metrics.json"),projected_s=verify["projected_16_s"], schedule=schedule)


def trainer(args,root,plan):
    from update import Trainer
    t = Trainer(args.sha)
    try:
        put(root/"ready.json",dict(pid=os.getpid()))
        for number in range(20):
            path = root/f"request-{number:02d}.json"
            while not path.exists():
                guard()
                if (root/"finish").exists() or time.time()>=plan["train_end"]:
                    return
                time.sleep(1.)
            req = read(path)
            result = t.run(req)
            put(root/f"receipt-{number:02d}.json",dict(out=req["out"], valid=not result["should_stop"]))
    finally:
        t.close()


def coordinate(args):
    plan = preflight(args)
    root, queue = P/args.tag, P/"queue"/args.tag
    end = plan["train_end"]
    assert time.time()<end
    root.mkdir()
    queue.mkdir()
    put(root/"design.json",plan)
    put(queue/"config.json",dict(gpus="3456",lanes=3,until=DEADLINE,persistent=True))
    stop = P/"control"/(args.tag+"-stop")
    workers = []
    parents = {}
    latest = dict(A=None,B=None)
    pair_times = []
    # Each cohort is released only after its own preceding optimizer receipt.
    def publish(n):
        i,arm = n//2,"AB"[n%2]
        prev = latest[arm]
        info = read(prev/"metrics.json") if prev else {}
        assert info.get("iteration",0)==i
        items = []
        for j,job in enumerate(plan["schedule"][i]):
            key = f"{args.tag}-{n:02d}-{j:02d}"
            item = dict(**job,mode="train",task=TRAY,arm=arm,horizon=140,batch=args.tag,id=key,
                        levels=plan["levels"],adapter=info.get("adapter"),digest=info.get("adapter_sha256"))
            put(queue/f"job-{n:02d}-{j:02d}.json",item)
            items.append(key)
        print("PUBLISHED",i+1,arm,items[0],time.time(),flush=True)
        parents[n] = (items,prev)

    def wait_ready(predicate, timeout):
        while not predicate():
            guard()
            if stop.exists() or time.time()>=timeout or any(p.poll() not in (None,0) for p in workers):
                raise RuntimeError("Worker error or phase limit")
            time.sleep(1.)
    try:
        publish(0)
        publish(1)
        for gpu in "3456":
            workers.append(launch(args.sha,args.tag,gpu,"experiment.py",args.tag))
        workers.append(launch(args.sha,args.tag,"1","paired.py",args.tag,args.gate,"--learner"))
        for n in range(20):
            arm = "AB"[n%2]
            if arm=="A":
                pair_start = time.time()
                if pair_times:
                    forecast = 1.10 * statistics.mean(pair_times[-3:]) + 45.
                    if end-pair_start < forecast:
                        put(root/"budget.json", dict(pairs=n//2, at=pair_start, end=end,
                            previous_pair_times=pair_times, forecast_s=forecast))
                        print("PAIRED_BUDGET_STOP",n//2,end-pair_start,forecast,flush=True)
                        break
            items,prev = parents[n]
            wait_ready(lambda:all((P/"done"/(k+".json")).exists() for k in items),end)
            for j,k in enumerate(items):
                result = read(P/"done"/(k+".json"))
                spec = plan["schedule"][n//2][j]
                assert result["seed"]==spec["seed"] and result["policy_seed"]==spec["policy_seed"]
                assert not result["guard"] and not result["adaptive"] and result["horizon"]==140
            dirs = [str(P/"episodes"/k) for k in items]
            request = dict(stage="train",iteration=n//2+1,arm=arm,deadline=end,window_turns=plan["window_turns"],
                           previous=str(prev) if prev else None,groups=[dirs[j:j+4] for j in range(0,16,4)],
                           out=str(root/f"{arm}-{n//2+1:02d}"))
            put(root/f"request-{n:02d}.json",request)
            receipt = root/f"receipt-{n:02d}.json"
            wait_ready(receipt.exists,end)
            if not read(receipt)["valid"]:
                put(root/"early.json",dict(arm=arm,iteration=n//2+1,previous=str(prev)))
                break
            latest[arm] = Path(request["out"])
            if arm=="B":
                pair_times.append(time.time()-pair_start)
            print("UPDATED",n,arm,read(latest[arm]/"metrics.json")["elapsed_s"],time.time(),flush=True)
            if n+2<20:
                publish(n+2)
        put(root/"final.json",{arm: str(v) if v else None for arm,v in latest.items()})
    finally:
        (root/"finish").touch(exist_ok=True)
        stop.touch(exist_ok=True)
        for proc in workers:
            proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    parser.add_argument("tag")
    parser.add_argument("gate")
    parser.add_argument("--learner",action="store_true")
    parser.add_argument("--eval-reserve",type=int,default=6000)
    args = parser.parse_args()
    check(args.sha)
    assert args.tag.isalnum() and args.gate.isalnum() and args.eval_reserve>=4200
    if args.learner:
        root = P/args.tag
        plan = read(root/"design.json")
        assert plan["sha"]==args.sha and plan["gate"]==args.gate
        trainer(args,root,plan)
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==""
        coordinate(args)
