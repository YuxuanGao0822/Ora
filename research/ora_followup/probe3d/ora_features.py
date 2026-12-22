"""One fresh prefill per observation. No decoding, simulator, optimization or policy actions.

Launch with run_card.py 1, venv-native/bin/python -IBu, this file, Git SHA, task keys.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P = RT / "followup-06-3d-probe"
DEEP = RT / "followup-03-deep-audit"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LAYERS = (8, 16, 28)
TASKS = ("bar", "cube", "tray", "mug")
VIEWS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
REVISION = "88b958391af7f29bcbbd166727d104d45391b713"


def room():
    if shutil.disk_usage(P).free < 200 << 30:
        raise RuntimeError("Disk reserve below 200 GiB")
    if os.getenv("PROBE_DEADLINE") and time.time() >= float(os.environ["PROBE_DEADLINE"]):
        raise TimeoutError("Probe deadline")


def guard(sha):
    os.umask(0o077)
    assert __debug__ and sys.flags.isolated and os.geteuid() and Path.cwd() == RT
    assert P.resolve(strict=True) == P and REPO == P / "src"
    assert Path(sys.prefix).resolve() == RT / "followup-05-rl-native/venv-native"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    room()
    lock = RT / "followup-01/job-1.lock"
    fd, = (int(p.name) for p in Path("/proc/self/fd").iterdir() if p.is_symlink() and p.readlink() == lock)
    assert os.get_inheritable(fd)
    with lock.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError("Expected exclusive run_card lock")
    git = ["git", "--no-optional-locks", "-C", REPO]
    assert subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == sha
    assert not subprocess.check_output([*git, "status", "--porcelain"])
    for env in ("HOME", "XDG_CACHE_HOME", "TMPDIR", "HF_HOME", "TORCH_HOME", "CUDA_CACHE_PATH",
                "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR",
                "MPLCONFIGDIR", "NUMBA_CACHE_DIR"):
        directory = P / "cache" / env.lower()
        directory.mkdir(parents=True, exist_ok=True)
        assert directory.resolve() == directory
        os.environ[env] = str(directory)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(HERE.parent / "rl_native"))


def load():
    from adapters import load_model
    model, policy, cfg = load_model(None)
    from serving.sglang.serve import CAMERAS
    assert tuple(CAMERAS) == VIEWS and not model.training and not any(p.requires_grad for p in model.parameters())
    layers = model.config.text_config.layer_types
    assert len(layers) == 32 and all(layers[i - 1] == "full_attention" for i in LAYERS)
    return model, policy, cfg


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def observation(row, seq=0):
    import numpy as np
    from ora.inference.streaming.backend import StreamingObservation
    from ora.robot.protocol import decode_jpeg_rgb
    frames = [Path(x) for x in row["images"]]
    assert len(frames) == 3 and all(x.resolve(strict=True) == x and
                                   (x.is_relative_to(DEEP) or x.is_relative_to(P)) for x in frames)
    payloads = [x.read_bytes() for x in frames]
    if row.get("rgb_sha256"):
        assert [sha256(x) for x in payloads] == row["rgb_sha256"]
    state = np.asarray(row["state"], dtype=np.float32)
    assert state.shape == (20,) and np.isfinite(state).all()
    components = tuple(decode_jpeg_rgb(x, (450, 600, 3)) for x in payloads)
    obs = StreamingObservation(observation_seq=seq, capture_time_ns=0, deadline_budget_ms=2000.,
                               images=components, state=state)
    return obs, [sha256(im.tobytes()) for im in components]


def grid_layout(turn, policy):
    """Verify three camera runs and their exact row-major merged patch order via M-RoPE."""
    import torch
    ids = turn.input_ids.reshape(-1)
    positions = turn.position_ids.reshape(3, -1)
    assert positions.shape[1] == len(ids) and turn.image_grid_thw.shape == (3, 3)
    assert ids.device.type == positions.device.type == "cpu"
    merge = policy.adapter._hf_config.vision_config.spatial_merge_size
    index = (ids == policy.image_token_id).nonzero().flatten()
    offset, layout = 0, []
    for t, h, w in turn.image_grid_thw.tolist():
        assert t == 1 and h % merge == w % merge == 0
        h, w = h // merge, w // merge
        ix = index[offset:offset+h*w]
        assert len(ix) == h*w and int(ix[-1]-ix[0]) == len(ix)-1 and min(h,w) >= 4
        pos = positions[:, ix]
        assert torch.equal(pos[1]-pos[1,0], torch.arange(h).repeat_interleave(w))
        assert torch.equal(pos[2]-pos[2,0], torch.arange(w).repeat(h))
        layout.append((h, w))
        offset += len(ix)
    assert offset == len(index) and int(index[-1]) < len(ids)-1
    return index, layout


def pool(tokens, layout):
    """Output camera, y-bin, x-bin, channel. Average in FP32 before disk conversion."""
    import torch
    from torch.nn.functional import adaptive_avg_pool2d
    parts = tokens.split([h*w for h,w in layout], dim=0)
    pieces = []
    for p, (h,w) in zip(parts, layout, strict=True):
        raster = p.float().reshape(h,w,-1).permute(2,0,1)
        pieces.append(adaptive_avg_pool2d(raster, (4,4)).permute(1,2,0))
    return torch.stack(pieces).reshape(-1)


def prefill(model, policy, turn, cache, offset=0, *, last_only=False):
    """Capture post-residual layers and the merged projector output. Never invoke the LM head."""
    import torch
    body = model.model
    ix, layout = grid_layout(turn, policy)
    device = model.get_input_embeddings().weight.device
    ids = turn.input_ids.reshape(1, -1).to(device)
    pos = turn.position_ids.reshape(3, 1, -1).to(device) + offset
    ix = ix.to(device)
    records = {}

    def hook(i):
        def capture(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            assert hidden.shape == (1, ids.shape[1], policy.hidden_size)
            records[f"l{i}_last"] = hidden[0,-1].clone()
            if not last_only:
                records[f"l{i}_grid"] = pool(hidden[0].index_select(0, ix), layout)
        return capture

    original = body.get_image_features

    def vision(*args, **kw):
        result = original(*args, **kw)
        if not last_only:
            v = result.pooler_output
            v = v if torch.is_tensor(v) else torch.cat(tuple(v), dim=0)
            assert v.shape == (ix.numel(), policy.hidden_size) and v.dtype == torch.bfloat16
            records["vit"] = pool(v, layout)
            records["vit_global"] = v.float().mean(0)
        return result

    handles = [body.language_model.layers[i-1].register_forward_hook(hook(i)) for i in LAYERS]
    try:
        with patch.object(body, "get_image_features", vision):
            output = body(input_ids=ids, position_ids=pos, pixel_values=turn.pixel_values.to(device),
                          image_grid_thw=turn.image_grid_thw.to(device), past_key_values=cache,
                          return_dict=True, use_cache=True)
            assert output.past_key_values is cache
    finally:
        for handle in handles:
            handle.remove()
    assert len(records) == (3 if last_only else 8)
    return records, layout


def store_row(arrays, records, index, count, tmp):
    import numpy as np
    import torch
    names = sorted(records)
    values = torch.cat([records[k].half().view(-1) for k in names]).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError(f"Non-finite feature at row {index}")
    offset = 0
    for k in names:
        width = records[k].numel()
        if k not in arrays:
            arrays[k] = np.lib.format.open_memmap(tmp/f"{k}.npy", mode="w+", dtype=np.float16,
                                                  shape=(count,width))
        arrays[k][index] = values[offset:offset+width]
        offset += width
    assert offset == len(values)


def finish(tmp, arrays, dest, info, filename="ora.json"):
    info["shapes"] = {k:list(v.shape) for k,v in arrays.items()}
    for k, v in arrays.items():
        room()
        v.flush()
        os.link(tmp/f"{k}.npy", dest/f"{k}.npy")
        (tmp/f"{k}.npy").unlink()
    with (tmp/filename).open("x") as f:
        print(json.dumps(info, allow_nan=False), file=f)
    os.link(tmp/filename, dest/filename)
    (tmp/filename).unlink()
    tmp.rmdir()


def isolated(task, sha, model, policy):
    import torch
    from transformers.cache_utils import DynamicCache
    from serving.sglang.serve import canonical_groundings

    room()
    path = P/"data"/f"{task}.jsonl"
    raw = path.read_bytes()
    rows = [json.loads(s) for s in raw.splitlines()]
    assert rows and len(rows) == len({(r["seed"],r["chunk"]) for r in rows})
    dest = P/"features"/task
    dest.mkdir(exist_ok=True, parents=True)
    assert dest.resolve() == dest
    if (dest/"ora.json").exists():
        old = json.loads((dest/"ora.json").read_text())
        assert old["input_sha256"] == sha256(raw) and old["revision"] == REVISION
        assert len(old["shapes"]) == 8 and all((dest/f"{k}.npy").is_file() for k in old["shapes"])
        print("ORA_REUSED",task,old["sha"],flush=True)
        return
    tmp = dest/f"ora-partial-{time.time_ns()}"
    tmp.mkdir()
    arrays = {}
    start = time.monotonic()
    info = dict(sha=sha, input_sha256=sha256(raw), revision=REVISION, task=task, views=VIEWS,
                frame_mode="isolated", samples=[], pooling="adaptive_avg_pool2d_4x4_view_y_x_channel",
                global_pooling="single_mean_of_all_merged_patches", cache_dtype="float16",
                model_dtype="bfloat16", attention="sdpa", layers=LAYERS)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for j, row in enumerate(rows):
            room()
            obs, rgb = observation(row)
            prompt = canonical_groundings(row["prompt"])
            turn = policy.prepare_gpu(obs, prompt)
            cache = DynamicCache(config=model.config.get_text_config(decoder=True))
            records, layout = prefill(model, policy, turn, cache)
            store_row(arrays, records, j, len(rows), tmp)
            info["samples"].append(dict(seed=row["seed"], chunk=row["chunk"], decoded_sha256=rgb,
                                        layout=layout, n=turn.input_ids.numel()))
            del cache, records, turn, obs
            if j == 0 or (j+1) % 40 == 0:
                print("ORA_FRAME",task,j+1,len(rows),layout,round(time.monotonic()-start,2),flush=True)
    info.update(elapsed=time.monotonic()-start, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    finish(tmp, arrays, dest, info)
    print("ORA_DONE",task,len(rows),info["elapsed"],info["peak_reserved_gib"],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    parser.add_argument("tasks", nargs="+", choices=TASKS)
    args = parser.parse_args()
    guard(args.sha)
    model, policy, _ = load()
    try:
        os.chdir(P)
        for task in args.tasks:
            isolated(task, args.sha, model, policy)
    finally:
        policy.encoder.close()


if __name__ == "__main__":
    main()
