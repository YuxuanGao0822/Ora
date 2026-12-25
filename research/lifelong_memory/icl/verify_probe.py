"""Amax-only 540 independent image verifications; no simulator imported or started."""
from __future__ import annotations
import asyncio
from collections import deque
import fcntl
import hashlib
import json
from multiprocessing.connection import Connection, Pipe, wait
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, perf_counter, sleep
from .verify_probe_spec import ARMS, MEMORIES, SEEDS, TASKS, parse, request

R = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
ROOT = R / "lifelong-icl-verify-probe"
REPO = Path(__file__).resolve().parents[3]
MODEL = R / "models/bf16-88b95839"
NATIVE = R / "followup-05-rl-native/venv-native/bin/python"
GPUS = (1, 3, 4, 5, 6)
MODULE = "research.lifelong_memory.icl.verify_probe"
TIMEOUT = 3600
MAX_TOKENS = 1024


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def snapshot():
    roots = [MODEL, R / "sim-v1/abc-rigor", *(R / x for x in
             ("lifelong-icl-v1", "lifelong-icl-probe", "lifelong-icl-ceiling")),
             R / "followup-01/run_card.py", R / "followup-01/reserve_v2.py"]
    rows = {}
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(root)
        for p in sorted(root.rglob("*") if root.is_dir() else [root]):
            if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts:
                rows[str(p)] = dict(bytes=p.stat().st_size, sha256=sha256(p))
    return rows


def gpu_status():
    raw = subprocess.check_output(["nvidia-smi", "-i", ",".join(map(str, GPUS)),
                                  "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
    return {int(g): int(m) for g, m in (s.split(",") for s in raw.strip().splitlines())}


def inputs():
    rows = []
    for task in TASKS:
        for seed in SEEDS:
            source = R / "lifelong-icl-v1/support" / task / f"B0-{seed}.json"
            record = read(source)
            if (record["task_id"], record["seed"], record["arm"]) != (task, seed, "B0"):
                raise ValueError(f"Wrong source: {source}")
            if type(record["final_success"]) is not bool:
                raise ValueError("Nonboolean ground truth")
            frames = [R / "lifelong-icl-v1/frames/support" / task / f"B0-{seed}" / f"final-{i}.jpg" for i in range(3)]
            rows.append(dict(task_id=task, seed=seed, prompt=record["prompt"],
                             final_success=record["final_success"], source=str(source), source_sha256=sha256(source),
                             frames=list(map(str, frames)), image_sha256=[sha256(p) for p in frames]))
    return rows


async def verify(ora, job):
    # Label and source record never cross the controller/worker boundary.
    from ora.inference.streaming.backend import StreamingChat, StreamingObservation
    from ora.robot.protocol import decode_jpeg_rgb
    native, tok = ora.native, ora.backend.policy.tokenizer
    images = tuple(decode_jpeg_rgb(b, shape) for b, shape in zip(job["images"], native.SHAPES, strict=True))
    obs = StreamingObservation(0, 0, 2000., images, native.np.empty(0, native.np.float32),
                               proprioception_enabled=False, text_temperature=0., text_top_k=1)
    thinking = job["arm"] != "V0"
    text = request(job["task_id"], job["arm"], job["prompt"])
    chat = StreamingChat(text, obs, enable_thinking=thinking)
    t0 = perf_counter()
    opened = await ora.start("", 0)
    try:
        hf = ora.stream.session
        hf.cfg = hf.cfg.model_copy(update={"max_text_tokens": MAX_TOKENS})
        async for _ in ora.stream.infer_chat(chat):
            pass
        trace = hf.trace
        if len(trace) != 1 or not trace[0]["chat"] or trace[0]["prefill"]:
            raise RuntimeError("Expected exactly one chat generation")
        turn = trace[0]
        ids = turn["ids"]
        expected = hf.protocol.think_token_id if thinking else ora.backend.policy.reply_start_id
        if ids[0] != expected:
            raise RuntimeError("Thinking route differs from assigned arm")
        body = ids[1:-1] if ids[-1] == hf.protocol.stop_token_id else ids[1:]
        raw = tok.decode(body, skip_special_tokens=False).strip()
        verdict, error, final = parse(raw, thinking, turn["kind"])
        inference_ms = (perf_counter() - t0) * 1000
    finally:
        closed = await ora.close_episode()
    return dict(task_id=job["task_id"], seed=job["seed"], arm=job["arm"], request=text,
                enable_thinking=thinking, raw=raw, final_text=final, verdict=verdict, parse_error=error,
                trace=trace, reset_open=opened, reset_close=closed,
                reset=opened["fresh"] and closed["released"], inference_ms=inference_ms,
                elapsed_ms=(perf_counter()-t0)*1000, output_tokens=len(body), prefill_ms=hf.prefill_ms,
                image_sha256=[hashlib.sha256(b).hexdigest() for b in job["images"]])


async def worker(fd):
    from .cot_injector import FrozenOra
    ora = FrozenOra(MODEL)
    try:
        with Connection(fd) as wire:
            tok = ora.backend.policy.tokenizer
            wire.send({k: len(tok.encode(v, add_special_tokens=False)) for k, v in MEMORIES.items()})
            while wire.poll(TIMEOUT):
                job = wire.recv()
                if job is None:
                    break
                wire.send(await verify(ora, job))
    finally:
        ora.shutdown()


def card(fds):
    jobs = []
    try:
        for fd in fds:
            jobs.append(subprocess.Popen([NATIVE, "-Bu", "-m", MODULE, "worker", str(fd)], pass_fds=(fd,)))
            os.close(fd)
        codes = [p.wait() for p in jobs]
        if any(codes):
            raise RuntimeError(f"Worker exits: {codes}")
    finally:
        for p in jobs:
            if p.poll() is None:
                p.terminate()
        for p in jobs:
            p.wait()


def execute(sha):
    if sys.platform != "linux" or REPO != ROOT / "src":
        raise RuntimeError("Designated Amax checkout only")
    if subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip() != sha:
        raise RuntimeError("Server SHA mismatch")
    if subprocess.check_output(["git", "-C", REPO, "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Dirty execution checkout")
    if (ROOT / "manifest.json").exists():
        raise RuntimeError("Existing run: no implicit overwrites or retries")
    ROOT.mkdir(parents=True, exist_ok=True)
    records = inputs()
    write(ROOT / "inputs.json", records)
    write(ROOT / "manifest.json", dict(sha=sha, model=str(MODEL), gpus=GPUS, lanes=15,
          arms=ARMS, max_text_tokens=MAX_TOKENS, temperature=0., top_k=1, proprioception_enabled=False,
          policy_seed=0, n=540, forward_definition="540 autoregressive single-turn generations, not 540 token forwards",
          decision_gate="focus: parsed=80/80, Recall_fail>=0.5, FPR_win<=0.05; exploratory feasibility, not a safety guarantee"))
    before = snapshot()
    write(ROOT / "frozen_before.json", before)
    write(ROOT / "gpu_before.json", gpu_status())
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    queue = deque()
    for record in records:
        order = ARMS[record["seed"] % 3:] + ARMS[:record["seed"] % 3]
        queue.extend(dict(record, arm=arm) for arm in order)
    wires, jobs, busy = [], [], {}
    start = monotonic()
    (ROOT / "logs").mkdir(exist_ok=True)
    try:
        for gpu in GPUS:
            parents, children = zip(*(Pipe() for _ in range(3)))
            wires.extend(parents)
            fds = tuple(c.fileno() for c in children)
            with (ROOT / "logs" / f"gpu{gpu}.log").open("wb") as log:
                jobs.append(subprocess.Popen(["python3", "followup-01/run_card.py", str(gpu), NATIVE,
                            "-Bu", "-m", MODULE, "card", *map(str, fds)], cwd=R, env=env,
                            pass_fds=fds, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
            for c in children:
                c.close()
        tokens = []
        for w in wires:
            if not w.poll(300):
                raise TimeoutError("Worker load timeout")
            tokens.append(w.recv())
        if any(t != tokens[0] for t in tokens):
            raise RuntimeError("Tokenizer disagreement")
        write(ROOT / "token_audit.json", tokens[0])
        free, completed = list(wires), 0
        while queue or busy:
            if monotonic()-start > TIMEOUT:
                raise TimeoutError("One-hour hard timeout")
            if any(p.poll() is not None for p in jobs):
                raise RuntimeError("Card exited early")
            while free and queue:
                w, record = free.pop(), queue.popleft()
                busy[w] = record
                # Explicit allowlist: never send labels, prior thoughts or simulator state.
                w.send(dict(task_id=record["task_id"], seed=record["seed"], arm=record["arm"],
                            prompt=record["prompt"], images=[Path(p).read_bytes() for p in record["frames"]]))
            for w in wait(busy, timeout=2):
                row, record = w.recv(), busy.pop(w)
                if not row["reset"] or row["image_sha256"] != record["image_sha256"] or any(
                    row[k] != record[k] for k in ("task_id", "seed", "arm")):
                    raise RuntimeError("Reset/input/identity mismatch")
                row.update(sha=sha, final_success=record["final_success"], source=record["source"], prompt=record["prompt"])
                write(ROOT / "episodes" / row["task_id"] / f"{row['arm']}-{row['seed']}.json", row)
                free.append(w)
                completed += 1
                print(completed, "/540", row["task_id"], row["arm"], row["seed"], row["verdict"], flush=True)
    finally:
        for w in wires:
            try:
                w.send(None)
            except (BrokenPipeError, OSError):
                pass
            w.close()
        for p in jobs:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
        write(ROOT / "card_exits.json", [p.returncode for p in jobs])
        after = snapshot()
        write(ROOT / "frozen_after.json", after)
        diff = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
        write(ROOT / "freeze_check.json", dict(files=len(before), unchanged=not diff, differences=diff))
        for _ in range(90):
            status = gpu_status()
            if all(status[g] == 79872 for g in GPUS):
                break
            sleep(1)
        restored = all(status[g] == 79872 for g in GPUS)
        write(ROOT / "gpu_after.json", dict(memory_mib=status, restored=restored))
        print("FINISH", dict(elapsed_s=monotonic()-start, restored=restored, frozen_unchanged=not diff), flush=True)
    if diff or not restored or any(p.returncode for p in jobs):
        raise RuntimeError("Final audit failed")


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "worker":
        asyncio.run(worker(int(args[0])))
    elif mode == "card":
        card(list(map(int, args)))
    elif mode == "run":
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(args[0])
    else:
        raise ValueError(mode)
