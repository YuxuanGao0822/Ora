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
from experiment import ORIGINAL_DEADLINE, DEADLINE, RT, P, check, guard, put, read, sha, TRAY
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
                train_end=ORIGINAL_DEADLINE-args.eval_reserve,eval_reserve=args.eval_reserve,
                gate_hash=sha(gate/"update/metrics.json"),projected_s=verify["projected_16_s"], schedule=schedule)


def recovery(plan):
    """Read-only handover of the two committed steps and two sampled batches."""
    old = P/"study1"
    first = read(old/"design.json")
    assert first["sha"]=="2f6646cb1e5173452f17144bb14148cc3eeaab33"
    assert dict(first,sha=plan["sha"])==plan
    assert (old/"finish").exists() and (P/"control/study1-stop").exists()
    assert "EXIT_CODE=0" in (P/"logs/paired1.log").read_text()
    last = {arm:str(old/(arm+"-01")) for arm in "AB"}
    assert read(old/"final.json")==last
    assert read(old/"early.json")==dict(arm="A",iteration=2,previous=last["A"])
    assert read(old/"receipt-02.json")==dict(out=str(old/"A-02"),valid=False)
    fail = read(old/"A-02/metrics.json")
    assert fail["should_stop"] and fail["stop_reasons"]==["repeated_chunk_rate"]
    assert .5 < fail["repeated_chunk_rate"] <= .92 and fail["consecutive"]["repeated_chunk_rate"]==2
    assert not fail["optimizer_step"] and fail["adapter"] is None
    assert not (old/"B-02").exists() and not (old/"request-03.json").exists()
    assert all(not (old/"A-02"/f).exists() for f in ("optimizer.pt","adapter.pt"))
    info = dict(source="study1",old_sha=first["sha"],new_sha=plan["sha"],
                old_limit=.50,repeat_limit=.92,old_attempt=sha(old/"A-02/metrics.json"),
                source_design=sha(old/"design.json"),previous=last,states={},batches={})
    for n,arm in enumerate("AB"):
        prev = Path(last[arm])
        m = read(prev/"metrics.json")
        assert read(old/f"receipt-{n:02d}.json")==dict(out=str(prev),valid=True)
        assert m["arm"]==arm and m["iteration"]==1 and m["sha"]==first["sha"]
        assert m["optimizer_step"] and not m["should_stop"] and m["behavior_sha256"] is None
        assert sha(prev/"adapter.pt")==m["adapter_sha256"] and sha(prev/"optimizer.pt")==m["optimizer_sha256"]
        info["states"][arm] = dict(metrics=sha(prev/"metrics.json"), adapter=m["adapter_sha256"],
            optimizer=m["optimizer_sha256"], old=m["consecutive"], revised=dict(m["consecutive"],
                repeated_chunk_rate=int(m["repeated_chunk_rate"]>.92)))
        ids = []
        for j,expected in enumerate(plan["schedule"][1]):
            guard()
            key=f"study1-{n+2:02d}-{j:02d}"
            spec=read(P/"queue/study1"/f"job-{n+2:02d}-{j:02d}.json")
            result=read(P/"done"/(key+".json"))
            ep=P/"episodes"/key
            assert result==read(ep/"summary.json") and result["status"]=="complete"
            assert result["sha"]==first["sha"] and result["mode"]=="train"
            assert spec["id"]==result["id"]==key and spec["arm"]==arm and spec["levels"]==plan["levels"]
            assert spec["digest"]==m["adapter_sha256"]==result["adapter_sha256"]
            assert spec["adapter"]==str(prev/"adapter.pt") and spec["horizon"]==result["horizon"]==140
            assert all(spec[k]==v for k,v in expected.items())
            assert all(result[k]==expected[k] for k in ("seed","policy_seed"))
            assert result["snapshot"]==str(Path(expected["snapshot"])/"policy.pt")
            info["batches"][key]=sha(ep/"shas.json")
            ids.append(str(ep))
        if arm=="A":
            assert [e["path"] for g in fail["groups"] for e in g["episodes"]]==ids
            assert fail["behavior_sha256"]==m["adapter_sha256"]
    return info


def trainer(args,root,plan):
    from update import Trainer
    t = Trainer(args.sha)
    try:
        put(root/"ready.json",dict(pid=os.getpid()))
        for number in range(2 if (root/"resume.json").exists() else 0,20):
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
    resume = recovery(plan) if args.resume_pair else None
    root, queue = P/args.tag, P/"queue"/args.tag
    end = plan["train_end"]
    assert time.time()<end
    root.mkdir()
    queue.mkdir()
    put(root/"design.json",plan)
    if resume:
        put(root/"resume.json",resume)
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
        if resume:
            latest = {arm:Path(path) for arm,path in resume["previous"].items()}
            for n,which in enumerate("AB",2):
                parents[n] = ([f"study1-{n:02d}-{j:02d}" for j in range(16)],latest[which])
            print("RESUMED",args.tag, resume["states"],flush=True)
        else:
            publish(0)
            publish(1)
        for gpu in "3456":
            workers.append(launch(args.sha,args.tag,gpu,"experiment.py",args.tag))
        workers.append(launch(args.sha,args.tag,"1","paired.py",args.tag,args.gate,"--learner"))
        for n in range(2 if resume else 0,20):
            arm = "AB"[n%2]
            if arm=="A":
                pair_start = time.time()
                if pair_times:
                    forecast = 1.10 * statistics.mean(pair_times[-3:]) + 45.
                    if end-pair_start < forecast:
                        put(root/"budget.json", dict(pairs=n//2, resumed_pairs=int(bool(resume)), at=pair_start, end=end,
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
                           resumed_pair=bool(resume and n in (2,3)),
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
    parser.add_argument("--resume-pair",action="store_true")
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
