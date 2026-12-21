"""Phase 0N.2. Frozen, teacher-forced timing on the recorded start of a real ABC task.

Run only through run_card.py 1 with venv-native/bin/python -IBu timing.py <sha>.
No new sim trial, optimizer or replay update. Inputs are built just once per seed.
"""
from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
ROOT = RT / "followup-05-rl-native"
REPO = Path(__file__).resolve().parents[3]
TASK = "reasoning_pnp_d_knapsack"
WEIGHTS = RT / "models/bf16-88b95839"
MODES = ("baseline_eager", "native_accelerated")
TEXT_STEPS = 12
SEEDS = (0, 1, 2, 3)


def prepare_run(sha):
    assert __debug__ and os.geteuid() != 0 and Path.cwd() == RT
    assert REPO.is_relative_to(ROOT) and ROOT.resolve() == ROOT
    assert Path(sys.prefix).resolve() == ROOT / "venv-native"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"
    lock = RT / "followup-01/job-1.lock"
    assert any(p.is_symlink() and p.readlink() == lock for p in Path("/proc/self/fd").iterdir())
    with lock.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError("run_card lock absent")
    assert shutil.disk_usage(ROOT).free >= 200 << 30
    assert subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip() == sha
    subprocess.run(["git", "-C", REPO, "diff", "--quiet", "HEAD", "--", "ora", "serving",
                    "research/ora_sim", str(Path(__file__).resolve())], check=True)
    out = ROOT / f"timing-{time.time_ns()}"
    out.mkdir()
    print("TIMING_DIR", out, flush=True)
    for env, part in dict(HOME="home", XDG_CACHE_HOME="xdg", HF_HOME="hf", TORCH_HOME="torch",
                          TMPDIR="tmp", CUDA_CACHE_PATH="cuda", TRITON_CACHE_DIR="triton",
                          TORCHINDUCTOR_CACHE_DIR="inductor", TORCH_EXTENSIONS_DIR="ext",
                          MPLCONFIGDIR="mpl", NUMBA_CACHE_DIR="numba").items():
        path = ROOT / "cache" / part
        path.mkdir(exist_ok=True, parents=True)
        os.environ[env] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    sys.path[:0] = [str(REPO), str(REPO / "research/ora_sim"), str(REPO / "research/ora_baseline")]
    return out


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tensor_digest(t):
    return sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def dump(path, data):
    with path.open("x") as f:
        print(json.dumps(data, allow_nan=False, indent=2), file=f)


def summarize(values):
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                p95=statistics.quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0],
                maximum=max(values))


def device_inputs(turn):
    ids = turn.input_ids.reshape(-1)
    pos = turn.position_ids.reshape(3, -1)
    assert turn.image_grid_thw.shape == (3, 3) and ids.numel() == pos.shape[1]
    return ids.cuda(), pos.cuda(), dict(pixel_values=turn.pixel_values.cuda(),
                                        image_grid_thw=turn.image_grid_thw.cuda())


def fixture(policy, seed):
    import numpy as np
    from ora.inference.streaming.backend import StreamingObservation
    from ora.robot.protocol import decode_jpeg_rgb
    from serving.sglang.serve import canonical_groundings

    root = RT / "followup-02-probes"
    path = root / "base/v1" / TASK / f"seed-{seed:03d}"
    check = read(root / "control" / f"base-{TASK}-{seed}.json")
    assert digest(path / "episode_trace.jsonl") == check["trace_sha256"]
    assert digest(path / "summary.json") == check["summary_sha256"]
    summary = read(path / "summary.json")
    assert summary["task"] == TASK and summary["seed"] == seed and summary["arm"] == "base"
    assert summary["base_revision"] == "88b958391af7f29bcbbd166727d104d45391b713"
    with (path / "episode_trace.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    first = next(row for row in rows if row["turn_type"] == "capture" and row["phase"] == "initial")
    jpeg = [(path / "frames" / f"0000-initial-{cam}.jpg").read_bytes() for cam in ("top", "left", "right")]
    assert [sha256(im).hexdigest() for im in jpeg] == first["rgb_sha256"]
    obs = StreamingObservation(observation_seq=0, capture_time_ns=0, deadline_budget_ms=2000,
                               images=tuple(decode_jpeg_rgb(im, (450, 600, 3)) for im in jpeg),
                               state=np.array(first["state20"], dtype=np.float32))
    opening = device_inputs(policy.prepare_gpu(obs, canonical_groundings(summary["prompt"])))
    repeated = device_inputs(policy.prepare_gpu(obs, None))
    p = policy.protocol
    act = next(row for row in rows if row["turn_type"] == "action")
    assert act["frame_id"] == first["frame_id"] and act["chunk_idx"] == 1
    a = act["action_tokens"]
    assert len(a) == 5 and all(token in slot for token, slot in zip(a, p.action_schedule, strict=True))
    # The stock client receives only visible text. Restore its forced opening
    # token, account for normal stop + newline vs a truncated final prediction.
    visible = [v for row in rows if row["turn_type"] == "text_delta" and row["turn_id"] == 0
               for v in row["token_ids"]]
    assert len(visible) > TEXT_STEPS
    assert visible == read(path / "text_turns.json")[0]["token_ids"]
    assert act["turn_id"] == 1 and all(s not in visible for s in (p.think_token_id, p.stop_token_id))
    debug = next(row for row in rows if row["turn_type"] == "debug")
    consumed = debug["context_tokens"] - opening[0].numel()
    if len(visible) == 2049 and consumed == len(visible):
        text = [p.think_token_id, *visible[:-1]]
        closure = "truncated_last_token_not_consumed"
    elif consumed == len(visible) + 3:
        text = [p.think_token_id, *visible, p.stop_token_id, policy.newline_token_id]
        closure = "stop_newline"
    else:
        raise ValueError(f"Ambiguous opening seed={seed}, shown={len(visible)}, consumed={consumed}")
    text_ids = torch.tensor(text, dtype=torch.long, device="cuda")
    act_ids = torch.tensor(a + [p.stop_token_id, policy.newline_token_id], dtype=torch.long, device="cuda")
    # M-RoPE at media positions is relative to the previous *retained* turn.
    text_pos = torch.arange(consumed, device="cuda") + int(opening[1].max()) + 1
    repeated = repeated[0], repeated[1] + int(text_pos[-1]) + 1, repeated[2]
    act_pos = torch.arange(7, device="cuda") + int(repeated[1].max()) + 1
    text_pos = text_pos.expand(3, -1).contiguous()
    act_pos = act_pos.expand(3, -1).contiguous()
    tensors = [*opening[:2], *opening[2].values(), text_ids, text_pos, *repeated[:2],
               *repeated[2].values(), act_ids, act_pos]
    meta = dict(seed=seed, trace_sha256=check["trace_sha256"], jpeg_sha256=first["rgb_sha256"],
                visible_tokens=len(visible), closure=closure, consumed=consumed,
                opening_tokens=opening[0].numel(), action_prefill_tokens=repeated[0].numel(),
                retained=debug["context_tokens"], input_hashes=[tensor_digest(v) for v in tensors])
    return meta, opening, text_ids, text_pos, repeated, act_ids, act_pos, tensors


def resolve(fn):
    # 5.19 selects a locally installed package even with Hub kernels disabled.
    # Locate the actual closure, check the reference came from this model file.
    ref, chosen = None, None
    current = fn
    while inspect.isfunction(current):
        free = inspect.getclosurevars(current).nonlocals
        if all(key in free for key in ("implementation", "torch_function", "applicable_params")):
            ref, chosen = free["torch_function"], free["implementation"]
            break
        current = getattr(current, "__wrapped__", None)
    if ref is None:
        raise RuntimeError(f"Unrecognized 5.19 dispatch for {fn}")
    assert ref.__module__.endswith("modeling_qwen3_5")
    return ref, chosen


def name(fn):
    return f"{fn.__module__}.{getattr(fn, '__qualname__', type(fn).__name__)}"


@contextmanager
def kernels(mode, collect):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    functions = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
                 "causal_conv1d_fn", "causal_conv1d_update")
    saved = {key: getattr(qwen, key) for key in functions}
    calls, dispatch = Counter(), {}

    def wrap(key, fn):
        ref, chosen = resolve(fn)
        actual = ref if mode == MODES[0] else chosen
        dispatch[key] = dict(target=name(actual), accelerated=(actual is not ref), reference=name(ref))
        # Match hub_kernels.py keyword filtering while bypassing its local
        # package choice only in the reference arm.
        params = tuple(inspect.signature(ref).parameters)
        def reference(*args, **kwargs):
            return ref(*args, **{k: v for k, v in kwargs.items() if k in params})
        call = reference if mode == MODES[0] else fn
        if not collect:
            return call
        def counted(*args, **kwargs):
            y = call(*args, **kwargs)
            calls[key] += 1
            return y
        return counted

    try:
        for key, fn in saved.items():
            setattr(qwen, key, wrap(key, fn))
        yield dispatch, calls
    finally:
        for key, fn in saved.items():
            setattr(qwen, key, fn)


def stamp():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


class Profile:
    """Layer timings are a separate pass to avoid hook overhead in chunk times."""
    def __init__(self, engine, active):
        self.group = None
        self.hooks = []
        self.events = defaultdict(list)
        if active:
            language = engine.model.language_model.layers
            modules = dict(vit=[engine.model.visual],
                           gdn24=[m.linear_attn for m in language if hasattr(m, "linear_attn")],
                           full8=[m.self_attn for m in language if hasattr(m, "self_attn")])
            assert list(map(len, modules.values())) == [1, 24, 8]
            for label, layers in modules.items():
                for m in layers:
                    self.hooks.append(m.register_forward_pre_hook(self.enter))
                    def leave(module, args, output, label=label):
                        if self.group is not None:
                            self.events[self.group, label].append((self.start, stamp()))
                    self.hooks.append(m.register_forward_hook(leave))

    def enter(self, module, args):
        if self.group is not None:
            self.start = stamp()

    def remove(self):
        for hook in self.hooks:
            hook.remove()

    def values(self):
        result = {}
        for group in ("opening", "action_prefill", "text_decode", "action_decode"):
            count = dict(text_decode=TEXT_STEPS, action_decode=5).get(group, 1)
            for label, layers in (("vit", 1), ("gdn24", 24), ("full8", 8)):
                if label == "vit" and group.endswith("decode"):
                    continue
                events = self.events[group, label]
                assert len(events) == layers * count, (group, label, len(events))
                result[f"{group}_{label}_ms"] = sum(a.elapsed_time(b) for a,b in events) / count
        return result


async def measure(model, p, cfg, fixed, mode, profile=False):
    from hf_session import HFSession

    meta, opening, text_ids, text_pos, repeated, act_ids, act_pos, tensors = fixed
    assert shutil.disk_usage(ROOT).free >= 200 << 30
    s = HFSession(model, cfg, p.protocol, None, (p.terminal_id, p.terminal_b_id),
                  "timing", 10000 + meta["seed"])
    await s.open()
    pro = Profile(model, profile)
    try:
        with kernels(mode, profile) as (dispatch, calls):
            torch.cuda.synchronize()
            pro.group = "opening"
            start = stamp()
            s._forward(opening[0], opening[1], **opening[2])
            steps = [stamp()]
            pro.group = "text_decode"
            text = []
            for i in range(TEXT_STEPS):
                text.append(s._forward(text_ids[i:i+1], text_pos[:, i:i+1]))
                steps.append(stamp())
            # Restore the rest of the real first reasoning in one untimed prefill.
            # This is NOT a claim of parity with autoregressive trajectory replay.
            pro.group = None
            s._forward(text_ids[TEXT_STEPS:], text_pos[:, TEXT_STEPS:])
            s._commit(opening[0].numel() + text_ids.numel(), int(text_pos[0, -1]) + 1, False)
            assert s.resident_tokens == meta["retained"]
            s.turn += 1
            torch.cuda.synchronize()
            pro.group = "action_prefill"
            a = stamp()
            action = [s._forward(repeated[0], repeated[1], **repeated[2])]
            boundaries = [stamp()]
            pro.group = "action_decode"
            for i in range(7):
                if i == 5:
                    pro.group = None
                logits = s._forward(act_ids[i:i+1], act_pos[:, i:i+1])
                if i < 4:
                    action.append(logits)
                boundaries.append(stamp())
            s._commit(repeated[0].numel() + 7, int(act_pos[0, -1]) + 1, True)
            assert s.resident_tokens == meta["retained"]
            end = stamp()
            torch.cuda.synchronize()
        assert meta["input_hashes"] == [tensor_digest(t) for t in tensors]
        row = dict(seed=meta["seed"], mode=mode)
        if profile:
            row.update(dispatch=dispatch, calls=dict(calls), ms=pro.values())
            assert all(calls[k] > 0 for k in dispatch), calls
        else:
            row.update(ms=dict(
                opening_ms=start.elapsed_time(steps[0]),
                text_decode_ms=[u.elapsed_time(v) for u, v in zip(steps, steps[1:])],
                action_prefill_ms=a.elapsed_time(boundaries[0]),
                action_five_logits_ms=a.elapsed_time(boundaries[4]),
                action_five_consumed_ms=a.elapsed_time(boundaries[5]),
                action_with_suffix_and_crop_ms=a.elapsed_time(end)))
        return row, torch.stack(text + action).float().cpu()
    finally:
        pro.remove()
        await s.close()


def differences(p, seed, ref, candidate):
    """Unmasked float32 comparisons, plus legal argmaxes using the HFSession rules."""
    protocol = p.protocol
    assert ref.shape == candidate.shape and ref.shape[0] == TEXT_STEPS + 5
    assert torch.isfinite(ref).all() and torch.isfinite(candidate).all()
    text = torch.arange(protocol.text_vocabulary_size)
    text = text[text != p.terminal_b_id]
    done = protocol.done_token_id
    if done is not None and done >= protocol.text_vocabulary_size:
        text = torch.cat((text, torch.tensor([done])))
    support = [text] * TEXT_STEPS + [torch.tensor(sorted(protocol.route.allowed_token_ids))]
    support.extend(torch.tensor(sorted(slot)) for slot in protocol.action_schedule[1:])
    records = []
    for i, (x, y, allowed) in enumerate(zip(ref, candidate, support, strict=True)):
        delta = (x - y).abs()
        xa, ya = x[allowed], y[allowed]
        top = xa.topk(2).values
        records.append(dict(
            seed=seed, group="text" if i < TEXT_STEPS else "action",
            slot=i if i < TEXT_STEPS else i-TEXT_STEPS, n_logits=x.numel(),
            mean_abs_diff=delta.mean().item(), max_abs_diff=delta.max().item(),
            argmax=[x.argmax().item(), y.argmax().item()],
            legal_argmax=[allowed[xa.argmax()].item(), allowed[ya.argmax()].item()],
            reference_legal_margin=(top[0] - top[1]).item()))
    return records


def numeric(rows):
    def group(items):
        assert len(set(r["n_logits"] for r in items)) == 1
        return dict(positions=len(items), vocab=items[0]["n_logits"],
                    mean_abs_diff=statistics.mean(r["mean_abs_diff"] for r in items),
                    max_abs_diff=max(r["max_abs_diff"] for r in items),
                    argmax_agreement=statistics.mean(r["argmax"][0] == r["argmax"][1] for r in items),
                    legal_argmax_agreement=statistics.mean(
                        r["legal_argmax"][0] == r["legal_argmax"][1] for r in items))
    return {g: group([r for r in rows if g == "all" or r["group"] == g]) for g in ("text", "action", "all")}


def timing_stats(rows, mode):
    values = defaultdict(list)
    for row in rows:
        if row["mode"] == mode:
            for key, v in row["ms"].items():
                values[key].extend(v if isinstance(v, list) else [v])
    return {k: summarize(v) for k, v in values.items()}


async def bench(out, model, p, cfg, run):
    warm, clean, layers, paired = [], [], [], []
    fixture_meta = []
    repeat = {mode: [] for mode in MODES}
    for seed in SEEDS:
        fixed = fixture(p, seed)
        fixture_meta.append(fixed[0])
        print("PREFIX", {k: v for k, v in fixed[0].items() if k != "input_hashes"}, flush=True)
        order = MODES if seed % 2 == 0 else MODES[::-1]
        for mode in order:
            start = time.monotonic()
            await measure(model, p, cfg, fixed, mode)
            warm.append(dict(seed=seed, mode=mode, wall_s=time.monotonic()-start))
            print("WARM", warm[-1], flush=True)
        first = {}
        for rep, sequence in enumerate((order, order[::-1])):
            for mode in sequence:
                row, logits = await measure(model, p, cfg, fixed, mode)
                row["rep"] = rep
                clean.append(row)
                if rep == 0:
                    first[mode] = logits
                else:
                    repeat[mode].extend(differences(p, seed, first[mode], logits))
        paired.extend(differences(p, seed, first[MODES[0]], first[MODES[1]]))
        for mode in order:
            row, _ = await measure(model, p, cfg, fixed, mode, profile=True)
            layers.append(row)
        print("ALIGNED", seed, numeric(paired), flush=True)
        dump(out / f"seed-{seed}.json", dict(
            fixture=fixed[0], warm=warm[-2:], clean=clean[-4:], layer_profile=layers[-2:],
            paired=[r for r in paired if r["seed"] == seed],
            repeat={m: [r for r in rs if r["seed"] == seed] for m, rs in repeat.items()}))

    dispatch = {m: next(r["dispatch"] for r in layers if r["mode"] == m) for m in MODES}
    assert all(r["dispatch"] == dispatch[r["mode"]] for r in layers)
    summary = dict(
        **run, seeds=list(SEEDS), task=TASK, measurements_per_mode_per_seed=2, text_steps=TEXT_STEPS,
        notes=[
            "Fixed, recorded first text and first action. Same turns, pixels, positions, teacher-forced tokens.",
            "No acting, sampling, policy update, or parity claim for closed-loop behavior.",
            "Remaining text batched and excluded from timing after initial 12 incremental forwards.",
            "Each mode warms per seed. CUDA event intervals in ms. Hooks only in separate layer profile.",
            "Layer sums exclude MLP. Decode module sums normalized per consumed token. Timers are not additive.",
            "Action prefill predicts FSQ 0. Four more forwards predict the remaining 4. Five consume all FSQ.",
            "Full action adds im_end, newline and KV crop. No image preparation, socket, FSQ decoding or sim.",
            "Numeric comparisons use first clean pair only, raw vocabulary and legal-support argmax.",
            "Legal support for FSQ 0 is the full route. Forced opening and action suffix are not scored."],
        dispatch=dispatch, native_hits=[
            k for k, v in dispatch[MODES[1]].items() if v["accelerated"] and
            all(r["calls"][k] > 0 for r in layers if r["mode"] == MODES[1])],
        fixtures=fixture_meta, clean={m: timing_stats(clean, m) for m in MODES},
        layer_profile={m: timing_stats(layers, m) for m in MODES},
        numeric=numeric(paired), repeat={m: numeric(rows) for m, rows in repeat.items()},
        peak_allocated_gib=torch.cuda.max_memory_allocated() / (1 << 30),
        peak_reserved_gib=torch.cuda.max_memory_reserved() / (1 << 30),
        detail_sha256={x.name: digest(x) for x in sorted(out.glob("seed-*.json"))})
    dump(out / "summary.json", summary)
    print("TIMING", out / "summary.json", "hits", summary["native_hits"], flush=True)
    for mode in MODES:
        print(mode, {k: round(v["mean"], 3) for k, v in summary["clean"][mode].items()}, flush=True)


def main(sha):
    global torch
    out = prepare_run(sha)
    from verify import verify
    verify()
    os.chdir(out)
    from importlib import metadata
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    from ora.playground.presets import PRESETS
    from ora.rl.rollout.sglang_session import Qwen35SglangSessionCfg
    from serving.sglang.serve import Policy

    versions = {}
    for key in ("torch", "transformers", "torchvision", "triton", "peft", "flash-linear-attention",
                "fla-core", "causal-conv1d", "flash-attn"):
        try:
            versions[key] = metadata.version(key)
        except metadata.PackageNotFoundError:
            versions[key] = None
    print("VERSIONS", versions)
    assert torch.__version__ == "2.14.1+cu126" and versions["transformers"] == "5.19.0"
    assert versions["torchvision"] == "0.29.1+cu126" and versions["triton"] == "3.8.0"
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 0)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    run = dict(commit=sha, versions=versions, gpu=torch.cuda.get_device_name(), weights=str(WEIGHTS),
               device=1, attention="sdpa", dtype="bfloat16", use_hub_kernels=False)
    for mode in MODES:
        with kernels(mode, False) as (dispatch, _):
            print("DISPATCH", mode, dispatch, flush=True)
    preset = PRESETS["abc-sim"]["serving"]
    p = Policy(WEIGHTS, max_input_tokens=preset["context"])
    try:
        cfg = Qwen35SglangSessionCfg(
            protocol=p.protocol, temperature=1.0, max_context_tokens=preset["context"],
            max_text_tokens=preset["max_text_tokens"], newline_token_id=p.newline_token_id,
            image_token_id=p.image_token_id, hidden_size=p.hidden_size, capture_visual_features=False)
        model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(WEIGHTS), local_files_only=True, token=False, trust_remote_code=False,
            use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa",
            use_kernels=False, output_loading_info=True)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors"):
            if info.get(k):
                raise RuntimeError(f"Loading {k}: {str(info[k])[:240]}")
        model.eval().to("cuda")
        assert model.config.text_config.vocab_size >= p.protocol.vocabulary_size
        with torch.inference_mode():
            asyncio.run(bench(out, model, p, cfg, run))
    finally:
        p.encoder.close()


if __name__ == "__main__":
    main(sys.argv[1])
