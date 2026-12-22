"""CPU-only creation of isolated, immutable sampling queues."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from experiment import P, check, read, put, DEADLINE, time, os


def verified():
    snaps = {}
    for s in sorted((P/"done").glob("*.json")):
        row = read(s)
        if row["mode"]=="collect":
            assert row["seed"] not in snaps and 20<=row["seed"]<=43
            snaps[row["seed"]] = row["saved"]
    return snaps


def queue(batch, jobs, gpus, lanes, seconds):
    dest = P/"queue"/batch
    dest.mkdir()
    for i, job in enumerate(jobs):
        key = f"{batch}-{i:03d}"
        put(dest/f"job-{i:03d}.json",dict(**job,batch=batch,id=key))
    config = dict(gpus=gpus,lanes=lanes,until=min(DEADLINE,time.time()+seconds),count=len(jobs))
    put(dest/"config.json",config)
    print(batch,config)


if __name__=="__main__":
    sha,batch,mode,*args = sys.argv[1:]
    check(sha)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    snaps = verified()
    if mode=="collect":
        selected = sorted(set(range(20,44))-set(snaps))
        if args:
            selected = list(map(int,args))
        assert selected and not set(selected).intersection(snaps)
        queue(batch,[dict(mode=mode,seed=s) for s in selected],"3456",3,3200)
    elif mode=="scan":
        assert len(snaps)==24 and sum(bool(p) for p in snaps.values())>=8
        assert any(p and read(Path(p)/"verified.json")["resume_test"] for p in snaps.values())
        jobs = []
        seeds = sorted(s for s,d in snaps.items() if d)[:2]
        for a in (.7,1.,.5,.3,0.):
            for s in seeds:
                for r in range(4):
                    # Matched branch RNG. The first G4 also measures the full 140-block cap.
                    jobs.append(dict(mode=mode, seed=s, snapshot=snaps[s], alpha=a,
                                     horizon=140 if s==seeds[0] and a==.7 else 40,
                                     policy_seed=800000+s*10+r))
        queue(batch,jobs,"1",3,3400)
    else:
        raise ValueError(mode)
