"""A locked worker takes only versioned, slot-specific jobs. Never modify Ora weights."""
import math
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common09 import HERE, P, check, digest, get_fd, owned, prepare, read, room, write


def save(path, data):
    import torch
    room()
    with owned(path).open("xb") as fp:
        torch.save(data, fp)
    return digest(path)


def inputs(run, slot):
    i = 0
    while not (run/"finish").exists():
        room()
        path = run/"commands"/f"{slot}-{i:03d}.json"
        if path.exists():
            data = read(path)
            assert data["slot"] == slot and data["sha"] == sys.argv[1]
            print("BEGIN",data["id"],time.time(),flush=True)
            yield data
            print("END",data["id"],time.time(),flush=True)
            i += 1
        else:
            if not Path(f"/proc/{read(run/'design.json')['coordinator']}").is_dir():
                raise RuntimeError("Coordinator gone")
            time.sleep(.45)


def collect(run, job, station, policy, experts):
    import torch
    import numpy as np
    from scoring import Score
    from act09 import decide, execute
    start = time.monotonic()
    seed, arm, label = job["seed"], job["arm"], job["id"]
    train = job["stage"] != "eval"
    assert train == (20 <= seed < 60)
    if not train:
        assert (run/"training-complete.json").exists() and 0 <= seed < (10 if arm in ("Base","Static") else 20)
    group = "S" if arm=="Static" else arm
    model = None
    torch.cuda.reset_peak_memory_stats()
    if group != "Base":
        weight = run/"weights"/job["model"]
        assert digest(weight) == job["model_sha"]
        model = experts[group]
        model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
        model.eval()
    num = 300 if train else 768
    generator = torch.Generator(device="cuda").manual_seed(job["noise_seed"]) if train else None
    folder = run/"episodes"/label
    folder.mkdir()
    obs = station.reset(seed)
    init = obs["physical_sha"]
    photos = obs["image_hashes"]
    score = Score(obs)
    policy.start(seed,obs["prompt"])
    packets, rewards, actions, base_actions, applied = [], [], [], [], []
    why, first, thoughts, guards = "budget", None, 0, 0
    digest_grid = None
    with (folder/"actions.jsonl").open("x") as stream:
        for k in range(num):
            if (run/"finish").exists():
                raise RuntimeError("Study halted")
            room()
            base, grid, h, row = policy.step(obs["images"],obs["state"])
            row.update(k=k,time_s=obs["sim_time_s"],frame_s=obs["captured_time_s"],image=obs["image_hashes"])
            assert row["effective_seed"] == 0
            print(json.dumps(row,allow_nan=False),file=stream,flush=True)
            thoughts += row["think_turns"]
            if base is None:
                why = "done"
                break
            guards += int(row["guard_fired"])
            if k == 0:
                import hashlib
                digest_grid = hashlib.sha256(grid.cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
                if arm=="Static":
                    first = grid.clone()
            if model is None:
                u = np.zeros((5,14),np.float32)
                cmd = base
            else:
                seen_grid = first if arm=="Static" else grid if group=="S" else None
                noise = torch.randn(1,5,14,device="cuda",generator=generator) if train else None
                u, item = decide(model,h,base,obs["state"],k,obs["sim_time_s"],seen_grid,noise)
                cmd = execute(base,u)
                if train:
                    packets.append(item)
            assert cmd.shape == (5,20) and cmd.dtype == np.float32
            obs = station.step(cmd)
            actions.append(cmd)
            base_actions.append(base)
            applied.append(u)
            rewards.append(score.step(obs,u))
            if (k+1)%50 == 0:
                print("CHUNK",label,k+1,round(time.monotonic()-start,1),flush=True)
            if train and (stop := score.stop()):
                why = stop
                break
    drained = station.drain()
    policy.end()
    extra, summary = score.finish(drained)
    if rewards:
        rewards[-1] += extra
    assert math.isclose(math.fsum(rewards),summary["episode_return"],abs_tol=1e-6)
    with (folder/"trace.jsonl").open("x") as f:
        for row in score.rows:
            print(json.dumps(row,allow_nan=False),file=f)
    with (folder/"motion.npz").open("xb") as fp:
        np.savez(fp,base=np.asarray(base_actions),executed=np.asarray(actions),u=np.asarray(applied))
    receipt = None
    if train:
        if packets:
            batch = {k:torch.stack([x[k] for x in packets]) for k in packets[0]}
        else:
            shapes = dict(h=(4096,),base=(100,),q=(20,),tau=(18,),z=(5,14),v=(),logp=())
            if arm=="S":
                shapes["grid"] = (48,4096)
            batch = {k:torch.empty(0,*tail,dtype=torch.bfloat16 if k in ("grid","h") else torch.float32)
                     for k,tail in shapes.items()}
        batch["r"] = torch.tensor(rewards,dtype=torch.float32)
        receipt = save(folder/"batch.pt",batch)
    result = dict(**job,**summary,initial=init,initial_images=photos,first_grid=digest_grid,
                  drained=drained["physical_sha"],chunks=len(actions),reason=why,think_turns=thoughts,
                  guard_hits=guards,seconds=time.monotonic()-start,policy_seed=0,
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                  batch_sha256=receipt,trace_sha256=digest(folder/"trace.jsonl"),
                  motion_sha256=digest(folder/"motion.npz"),actions_sha256=digest(folder/"actions.jsonl"))
    assert len(actions)==drained["chunk"]
    write(run/"receipts"/(label+".json"),result)


def learn(run):
    import torch
    from ppo import Trainer, CONFIG
    loaders = None
    weights = {}
    for job in inputs(run,"1"):
        arm, i, stage = job["arm"], job["iteration"], job["stage"]
        if i == 0:
            assert arm == "both"
            if stage=="train":
                assert read(run/"gate0.json")["pass_all"]
            loaders = {a:Trainer(a) for a in "CS"}
            weights = {}
            for a, loader in loaders.items():
                file = f"{stage}-{a}-00.pt"
                weights[a] = dict(model=file,model_sha=save(run/"weights"/file,loader.model.state_dict()))
            write(run/"receipts"/(job["id"]+".json"),
                  dict(**job, weights=weights, config=CONFIG,design={a:m.architecture for a,m in loaders.items()}))
            continue
        loader = loaders[arm]
        episodes = []
        for key in job["ids"]:
            entry = read(run/"receipts"/(key+".json"))
            assert entry["arm"] == arm and entry["stage"]==stage and entry["iteration"]==i
            assert entry["model_sha"]==weights[arm]["model_sha"] and entry["sha"]==job["sha"]
            path = run/"episodes"/key/"batch.pt"
            assert digest(path) == entry["batch_sha256"]
            episodes.append(torch.load(path, map_location="cpu", weights_only=True))
        metrics = loader.update(episodes,i)
        assert metrics["gate_pass"] and metrics["all_finite"] and not metrics["oom"]
        assert metrics["advantage_variance"] > 0 and abs(metrics["ratio_first"]-1) <= 1.e-5
        print("GRAD",i,arm,metrics["n"],metrics["ratio_first"],metrics["optimizer_steps"],
              metrics["final_approx_kl"],flush=True)
        file = f"{stage}-{arm}-{i:02d}.pt"
        weight = dict(model=file,model_sha=save(run/"weights"/file,loader.model.state_dict()))
        assert weight["model_sha"] != weights[arm]["model_sha"]
        opt = save(run/"weights"/("opt-"+file),loader.opt.state_dict())
        write(run/"receipts"/(job["id"]+".json"),
              dict(**job,previous=weights[arm],weight=weight,optimizer_sha256=opt,metrics=metrics))
        weights[arm] = weight
        del episodes


def pool(run, sha, gpu, fd):
    children = []
    try:
        for i in range(3):
            slot = gpu+str(i)
            with (run/"logs"/(slot+".log")).open("x") as out:
                children.append(subprocess.Popen([sys.executable,"-IBu",HERE/"worker09.py",sha,run.name,slot],
                                                 stdout=out,stderr=subprocess.STDOUT,pass_fds=(fd,)))
            time.sleep(1.5)
        while True:
            codes = [p.poll() for p in children]
            if any(code not in (None,0) for code in codes):
                raise RuntimeError(f"Sampler failed {gpu} {codes}")
            if all(code==0 for code in codes):
                return
            time.sleep(.5)
    finally:
        (run/"finish").touch(exist_ok=True)
        for p in children:
            p.wait()


def main():
    sha, tag, slot = sys.argv[1:]
    run = owned(P/tag)
    check(sha)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    fd = get_fd()
    assert slot[0] == gpu
    if len(slot)==1 and gpu!="1":
        return pool(run,sha,gpu,fd)
    folder = run/"workers"/slot
    folder.mkdir()
    prepare(folder)
    if slot != "1":
        # Reuse only compiler entries made by this M1 preflight on this host.
        import shutil
        source = owned(P/read(run/"design.json")["pretag"]/"cache"/"triton_cache_dir")
        if source.is_dir():
            shutil.copytree(source, os.environ["TRITON_CACHE_DIR"], dirs_exist_ok=True)
    import torch
    torch.set_float32_matmul_precision("highest")
    if slot=="1":
        return learn(run)
    from backbone import Backbone
    from station09 import Station
    from expert import Expert
    pol = Backbone()
    try:
        experts = {a:Expert(a).cuda().eval().requires_grad_(False) for a in "CS"}
        with Station(folder,fd) as env:
            print("READY",slot,env.revisions,flush=True)
            for job in inputs(run,slot):
                collect(run,job,env,pol,experts)
    finally:
        pol.close()


if __name__ == "__main__":
    main()
