"""Three simultaneous cameras versus three independent single-view aggregations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ora_features import P, REPO, TASKS, VIEWS, finish, guard, pool, room, sha256, store_row

VG = P / "models/vggt-1b"
PIN = "860abec7937da0a4c03c41d3c269c366e82abdf9"
SOURCE = "a288dd0f14786c93483e45524328726ab7b1b4ce"
DIGEST = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
GRID = (28, 37)


def load():
    from safetensors import safe_open
    path = VG / "model.safetensors"
    assert path.resolve(strict=True) == path and path.stat().st_size == 5026367224
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == DIGEST
    tree = {x["path"]:x["sha"] for x in json.loads((VG/"tree.json").read_text())["tree"]}
    for p in (VG/"repo").rglob("*.py"):
        b = p.read_bytes()
        assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest() == tree[str(p.relative_to(VG/"repo"))]
    sys.path[:0] = [str(VG/"repo"),str(REPO)]
    from vggt.models.aggregator import Aggregator
    assert Path(sys.modules[Aggregator.__module__].__file__).resolve() == VG/"repo/vggt/models/aggregator.py"
    model = Aggregator()
    with safe_open(path, framework="pt", device="cpu") as f:
        weights = {k[11:]:f.get_tensor(k) for k in f.keys() if k.startswith("aggregator.")}
        model.load_state_dict(weights, strict=True, assign=True)
    model.eval().requires_grad_(False)
    print("VGGT_VERIFIED",len(weights),sum(p.numel() for p in model.parameters()),flush=True)
    return model.cuda()


def pixels(row, original):
    import torch
    import numpy as np
    from ora.robot.protocol import decode_jpeg_rgb
    assert (row["seed"],row["chunk"]) == (original["seed"],original["chunk"])
    frames = [Path(p).read_bytes() for p in row["images"]]
    assert [sha256(b) for b in frames] == row["rgb_sha256"]
    rgb = np.stack([decode_jpeg_rgb(b,(450,600,3)) for b in frames])
    assert rgb.shape == (3,450,600,3) and rgb.dtype == np.uint8
    check = [sha256(cam.tobytes()) for cam in rgb]
    assert check == original["decoded_sha256"]
    x = torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255
    x = torch.nn.functional.interpolate(x, size=tuple(i*14 for i in GRID), mode="bicubic",
                                         antialias=True,align_corners=False).clamp_(0,1).contiguous()
    return x,dict(seed=row["seed"],chunk=row["chunk"],decoded_sha256=check)


def features(result):
    outs, prefix = result
    assert len(outs)==24 and prefix == 5
    tokens = outs[-1][:,:,prefix:,:]
    assert tokens.shape[-2:] == (GRID[0]*GRID[1],2048)
    return pool(tokens.reshape(-1,2048), [GRID]*3)


def latency(model, x):
    import torch
    import numpy as np
    inp = x[None]
    for _ in range(8):
        features(model(inp))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    free,capacity = torch.cuda.mem_get_info()
    stats = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                 device_gib=capacity/2**30,free_warm_gib=free/2**30,
                 allocated_warm_gib=torch.cuda.memory_allocated()/2**30,
                 warmup=8,n=40,scope="GPU input ready, aggregator only, B=1 S=3; CUDA events and synchronized wall")
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    gpu, wall = [], []
    for _ in range(stats["n"]):
        room()
        start = time.perf_counter()
        events[0].record()
        z = model(inp)
        events[1].record()
        events[1].synchronize()
        wall.append((time.perf_counter()-start)*1000)
        gpu.append(events[0].elapsed_time(events[1]))
        del z
    stats.update(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    for k,v in [("gpu_ms",gpu),("wall_ms",wall)]:
        stats[k]=dict(mean=float(np.mean(v)),sd=float(np.std(v,ddof=1)),
                      median=float(np.median(v)),p95=float(np.percentile(v,95)),raw=v)
    print("VGGT_BENCH",stats["gpu_ms"]["mean"],stats["peak_allocated_gib"],flush=True)
    return stats


def run(args, model):
    bench = None
    for task in args.tasks:
        room()
        dest = P/"features"/task
        manifest = (P/"data"/(task+".jsonl")).read_bytes()
        ora = json.loads((dest/"ora.json").read_text())
        assert ora["input_sha256"] == sha256(manifest) and list(VIEWS) == ora["views"]
        if (dest/"vggt.json").exists():
            prev = json.loads((dest/"vggt.json").read_text())
            assert prev["input_sha256"] == ora["input_sha256"] and prev["digest"] == DIGEST
            assert all((dest/(key+".npy")).is_file() for key in ("vggt1","vggt3"))
            continue
        records = [json.loads(b) for b in manifest.splitlines()]
        tmp = dest/f"vggt-partial-{time.time_ns()}"
        tmp.mkdir()
        arrays = {}
        info = dict(sha=args.sha,revision=PIN,source=SOURCE,digest=DIGEST,task=task,views=VIEWS,
                    input_sha256=sha256(manifest),samples=[],cache_dtype="float16",grid=GRID,
                    pooling=ora["pooling"],resize="bicubic antialias 392x518 from full decoded 450x600",
                    model="fp32 eval, inference_mode, bf16 autocast, aggregator layer 24 incl local/global")
        start = time.monotonic()
        for j,(row,ref) in enumerate(zip(records,ora["samples"],strict=True)):
            room()
            x,sample = pixels(row,ref)
            if bench is None:
                bench = latency(model,x)
            a = features(model(x[None]))
            b = features(model(x[:,None]))
            store_row(arrays,{"vggt3":a,"vggt1":b},j,len(records),tmp)
            info["samples"].append(sample)
            if j == 0 or (j+1)%40 == 0:
                print("VGGT_FRAME",task,j+1,len(records),round(time.monotonic()-start,2),flush=True)
        info.update(bench=bench,elapsed=time.monotonic()-start)
        finish(tmp,arrays,dest,info,"vggt.json")
        print("VGGT_DONE",task,info["elapsed"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    parser.add_argument("tasks",nargs="+",choices=TASKS)
    args = parser.parse_args()
    guard(args.sha)
    os.chdir(P)
    import torch
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,0)
    model = load()
    with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
        run(args,model)
