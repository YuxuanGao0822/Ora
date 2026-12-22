"""Gate checks 1-4. No optimizer steps here. A failed gate never starts PPO."""
import sys
import time
import hashlib
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common09 import check, write, prepare, get_fd, model_hash, P, owned


def run(sha, folder):
    check(sha)
    fd = get_fd()
    prepare(folder)
    import numpy as np
    import torch
    from backbone import Backbone
    from act09 import decide, execute, identity
    from expert import Expert, architecture
    from station09 import Station
    from scoring import Score
    torch.set_float32_matmul_precision("highest")
    weights = model_hash()
    print("CHECKPOINT", weights["revision"], flush=True)
    b = Backbone()
    experts, design = {}, {}
    for arm in "CS":
        torch.default_generator.manual_seed(9001)
        m = Expert(arm).eval().to("cuda")
        design[arm] = architecture(m)
        experts[arm] = m
    denom = min(row["params"] for row in design.values())
    diff = abs(design["S"]["params"]-design["C"]["params"])/denom
    assert diff <= .05
    shared = experts["S"].state_dict()
    for key, tensor in experts["C"].state_dict().items():
        if not key.startswith("branch."):
            assert torch.equal(tensor,shared[key])
    print("PARAMS",design, flush=True)
    evidence, ref, checks = [], [], []
    with Station(folder,fd) as env:
        for hooks in (False, True):
            obs = env.reset(20)
            score = Score(obs)
            print("RESET", hooks, score.rows[0], flush=True)
            if not hooks:
                initial = obs["physical_sha"]
            else:
                assert initial == obs["physical_sha"]
            b.start(20,obs["prompt"])
            for k in range(20):
                base,grid,h,meta = b.step(obs["images"],obs["state"],hooks=hooks,audit=True)
                assert base is not None and len(meta["fsq"])==5
                logits = b.first_logits.cpu().contiguous()
                assert torch.isfinite(logits).all()
                logsha = hashlib.sha256(logits.view(torch.uint8).numpy().tobytes()).hexdigest()
                u = np.zeros((5,14),np.float32)
                if hooks:
                    old, prior, old_logits = ref[k]
                    assert meta["fsq"] == old["fsq"] and torch.equal(logits,old_logits), k
                    assert np.array_equal(base, prior)
                    for a, m in experts.items():
                        u, _ = decide(m, h, base, obs["state"], k, obs["sim_time_s"],
                                      grid if a=="S" else None, None)
                        assert not np.any(u)
                    checks.append(identity(base))
                    sent = execute(base,u)
                    assert np.array_equal(sent,base)
                else:
                    assert grid is h is None
                    sent = base
                obs = env.step(sent)
                score.step(obs,u)
                entry = dict(chunk=k+1, fsq=meta["fsq"], logits_sha256=logsha, turn=meta["turn"],
                             physical_sha=obs["physical_sha"], image_hashes=obs["image_hashes"],
                             base_sha256=hashlib.sha256(base.tobytes()).hexdigest())
                if not hooks:
                    ref.append((entry,base.copy(),logits))
                else:
                    assert entry == old, (k,entry,old)
                    evidence.append(entry)
                if k%5==4:
                    print("PASSED", hooks,k+1, flush=True)
            b.end()
            tail = env.drain()
            score.finish(tail)
            if not hooks:
                drained = tail["physical_sha"]
            else:
                assert drained == tail["physical_sha"]
    b.close()
    assert len(evidence)==len(checks)==20
    return dict(sha=sha, weights=weights, seed=20, controls=design, relative_difference=diff,
                shared_initialization=True, tests_1_to_4=True, ledger=evidence,
                zero_u=True, native_representation_for_exact_zero=True,
                composition={k:max(r[k] for r in checks) for k in checks[0]},
                hook=dict(v16=[48,4096],h28=[4096],dtype="bf16",finite=True,identical_logits=20,
                          logits_size=logits.numel(),identical_fsq=20,identical_physics=20),
                initial=initial,drain=drained,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)


if __name__ == "__main__":
    sha, tag = sys.argv[1:]
    folder = owned(P/tag)
    folder.mkdir()
    start = time.time()
    try:
        data = run(sha,folder)
        write(folder/"precheck.json",dict(**data,elapsed=time.time()-start))
        print("GATE_1_TO_4_OK", data["composition"], flush=True)
    except BaseException:
        write(folder/"gate0.json",dict(sha=sha,pass_all=False,step="precheck",error=traceback.format_exc()))
        raise
