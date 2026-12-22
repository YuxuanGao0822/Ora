"""Milestone 1 controller. CPU-only. Start with the Amax SHA and the preflight receipt."""
import collections
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common09 import P, ROOT, HERE, RT, SLOTS, check, owned, room, read, write, digest, model_hash


def design(sha, pre):
    assert pre["tests_1_to_4"] and pre["hook"]["identical_physics"]==20
    subprocess.run(["git","-C",ROOT,"diff","--exit-code",pre["sha"],sha,"--",
                    *[HERE/f for f in ("act09.py","backbone.py","common09.py","expert.py",
                                      "gate09.py","scoring.py","station09.py")]],check=True)
    assert subprocess.check_output(["git","-C",P/"station-pin","rev-parse","HEAD"],
                                   text=True).strip()=="dd6917bf9b1a745bbed5eac3e84cdc194c1f165e"
    # Twelve uniform visits per seed, never duplicated within a round.
    seeds = list(range(20,60))
    rng = random.Random(900172)
    rng.shuffle(seeds)
    rounds = []
    for i in range(40):
        row = [seeds[(12*i+j)%40] for j in range(12)]
        rng.shuffle(row)
        assert len(set(row))==12
        rounds.append(row)
    assert collections.Counter(sum(rounds,[])) == {s:12 for s in seeds}
    return dict(sha=sha,started=time.time(),coordinator=os.getpid(),precheck_sha=pre["sha"],
                training=rounds,smoke=list(range(20,32)),smoke_discarded=True,decision="round40",
                eval_primary=list(range(10)),eval_blind=list(range(10,20)),control="Static",
                static="first action grid held for all later residuals",policy_seed=0,
                devices={"learn":1,"rollouts":SLOTS}, common_rng=True)


class Study:
    def __init__(self,root,config):
        self.path = root
        self.cfg = config
        self.steps = collections.Counter()
        self.processes = {}
        self.state = "bootstrap"

    def start(self):
        for g in "13456":
            with (self.path/"logs"/f"{g}.log").open("x") as f:
                command = ["python3","followup-01/run_card.py",g,sys.executable,"-IBu",
                           str(HERE/"worker09.py"),self.cfg["sha"],self.path.name,g]
                self.processes[g] = subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)

    def issue(self, slot, label, stage, arm, iteration, **extra):
        index = self.steps[slot]
        self.steps[slot] += 1
        write(self.path/"commands"/f"{slot}-{index:03d}.json",
              dict(sha=self.cfg["sha"],slot=slot,id=label,stage=stage,arm=arm,iteration=iteration,**extra))
        return label

    def wait(self, names):
        todo = {name:self.path/"receipts"/(name+".json") for name in names}
        batch = {}
        last = time.monotonic()
        while todo:
            room()
            failed = {g:j.poll() for g,j in self.processes.items() if j.poll() is not None}
            if failed or (self.path/"finish").exists():
                raise RuntimeError(("Worker stopped",failed,self.state))
            for key, path in list(todo.items()):
                if path.exists():
                    r = read(path)
                    assert r["id"] == key and r["sha"] == self.cfg["sha"]
                    batch[key] = r
                    todo.pop(key)
            if time.monotonic()-last>60:
                print("WAIT",time.strftime("%F %T"),self.state,len(todo),list(todo)[:6],flush=True)
                last = time.monotonic()
            if todo:
                time.sleep(.6)
        return [batch[name] for name in names]

    def learn(self,stage,i,arm,**extra):
        key = self.issue("1", f"update-{stage}-{arm}-{i:02d}", stage,arm,i,**extra)
        return self.wait([key])[0]

    def paired(self, stage, rounds, pre):
        self.state = stage+"-init"
        zero = self.learn(stage,0,"both")
        assert zero["design"] == pre["controls"]
        weights = zero["weights"]
        for i, seeds in enumerate(rounds,1):
            self.state = f"{stage}-{i:02d}"
            start = time.time()
            keys, updates = {}, {}
            arms = "CS" if i%2 else "SC"
            for a in arms:
                keys[a] = [self.issue(slot,f"{self.state}-{a}-{seed:02d}",stage,a,i,
                                      seed=seed,noise_seed=(900000 if stage=="train" else 700000)+i*100+seed,
                                      **weights[a]) for slot,seed in zip(SLOTS,seeds,strict=True)]
            first = None
            for a in arms:
                rows = self.wait(keys[a])
                assert [r["seed"] for r in rows]==seeds
                signatures = [(r["initial"],r["noise_seed"]) for r in rows]
                if first is None:
                    first = signatures
                    starts = rows
                else:
                    assert first == signatures, "training resets differ"
                for r in rows:
                    assert r["arm"]==a and r["stage"]==stage and r["iteration"]==i
                    assert 20<=r["seed"]<60 and r["model_sha"]==weights[a]["model_sha"]
                    assert r["chunks"]<=300 and r["batch_sha256"] and r["peak_reserved_gib"]<=23.1
                update = self.learn(stage,i,a,ids=keys[a])
                m = update["metrics"]
                assert m["episodes"]==12 and m["n"]==sum(r["chunks"] for r in rows)
                assert m["optimizer_steps"]>0 and not m["oom"] and m["all_finite"]
                assert m["advantage_variance"]>0 and abs(m["ratio_first"]-1.)<=1.e-5
                weights[a] = update["weight"]
                updates[a] = dict(metrics=m,episodes=keys[a],weight=weights[a],
                                  peak_worker=max(r["peak_reserved_gib"] for r in rows),
                                  holds=sum(r["hold_complete"] for r in rows),
                                  successes=sum(r["terminal_success"] for r in rows))
                print("UPDATED",self.state,a,m["n"],m["ratio_first"],updates[a]["holds"],
                      updates[a]["successes"],time.strftime("%T"),flush=True)
            pair = dict(iteration=i,stage=stage,sha=self.cfg["sha"],start=start,end=time.time(),
                        seeds=seeds,paired_resets=12,paired_noise_seeds=12,
                        same_initial_images=sum(x["initial_images"]==y["initial_images"] for x,y in zip(starts,rows)),
                        same_first_grid=sum(x["first_grid"]==y["first_grid"] for x,y in zip(starts,rows)),
                        results=updates)
            write(self.path/"pairs"/(self.state+".json"),pair)
        return weights,pair,zero

    def eval(self,weights):
        self.state = "eval"
        # Use a fixed randomized order across all arms. Five episodes per
        # worker. Within each arm the first 10 seeds are distinct from 10-19.
        jobs = [(seed,a) for seed in range(10) for a in ("Base","C","S","Static")]
        jobs += [(seed,a) for seed in range(10,20) for a in "CS"]
        random.Random(190477).shuffle(jobs)
        names = []
        for j,(seed,a) in enumerate(jobs):
            m = dict(model=None,model_sha=None) if a=="Base" else weights["S" if a=="Static" else a]
            names.append(self.issue(SLOTS[j%12], f"eval-{a}-{seed:02d}","eval",a,40,
                                    seed=seed,noise_seed=None,**m))
        results = self.wait(names)
        for seed in range(20):
            same = [r for r in results if r["seed"]==seed]
            assert len(same)==(4 if seed<10 else 2)
            assert len({r["initial"] for r in same})==1
            for r in same:
                assert r["iteration"]==40 and r["batch_sha256"] is None and r["stage"]=="eval"
                assert (r["chunks"]==768 and r["reason"]=="budget") or r["reason"]=="done"
        write(self.path/"eval-complete.json",dict(sha=self.cfg["sha"],end=time.time(),episodes=names))

    def study(self,pre):
        self.start()
        _, pair, init = self.paired("smoke",[self.cfg["smoke"]],pre)
        gate = dict(preflight=pre,sha=self.cfg["sha"],pass_all=True,
                    smoke=pair,step="complete",time=time.time(),config=init["config"])
        write(self.path/"gate0.json",gate)
        write(P/"gate0.json",gate)
        print("GATE0_PASS",time.strftime("%F %T"),flush=True)
        # Brief reporting window. No user approval gate and no training on
        # the smoke weights, even when both arms had exactly one gradient.
        for i in range(90):
            if (self.path/"reported").exists():
                break
            time.sleep(1.)
        trained, last, _ = self.paired("train",self.cfg["training"],pre)
        assert last["iteration"]==40
        write(self.path/"training-complete.json",dict(weights=trained,sha=self.cfg["sha"],end=time.time()))
        self.eval(trained)
        return trained


def main():
    sha, tag, pretag = sys.argv[1:]
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    check(sha)
    pre = read(P/pretag/"precheck.json")
    path = owned(P/tag)
    path.mkdir()
    for part in ("commands","receipts","workers","logs","weights","episodes","pairs"):
        (path/part).mkdir()
    cfg = design(sha,pre)
    cfg["pretag"] = pretag
    write(path/"design.json",cfg)
    controller = Study(path,cfg)
    try:
        trained = controller.study(pre)
    except BaseException:
        record = dict(sha=sha,step=controller.state,error=traceback.format_exc(),time=time.time())
        write(path/"failure.json",record)
        if not (path/"gate0.json").exists():
            gate = dict(**record,preflight=pre,pass_all=False)
            write(path/"gate0.json",gate)
            if not (P/"gate0.json").exists():
                write(P/"gate0.json",gate)
        raise
    finally:
        (path/"finish").touch(exist_ok=True)
        codes = {g:p.wait() for g,p in controller.processes.items()}
        write(path/"exits.json",codes)
    assert len(codes)==5 and all(n==0 for n in codes.values())
    post = model_hash()
    assert post == pre["weights"]
    write(path/"complete.json",dict(sha=sha,end=time.time(),weights=trained,
                                         backbone_after=post,exits=codes))
    print("STUDY_DONE",time.strftime("%F %T"),flush=True)


if __name__=="__main__":
    main()
