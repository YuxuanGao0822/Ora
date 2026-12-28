"""One deterministic Arena A Dev retry with a fixed, norm-matched Train prefix.

Run as a module with --model w411_latent_fail --check-only for the CPU audit.
After authorization, use --model w411_latent_fail --seed 2210 2211 --gpu 1
instead. The launcher obtains exactly one run_card lease for the entire list.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, contextmanager
from difflib import SequenceMatcher
import fcntl
import hashlib
import json
from multiprocessing.connection import Connection, Pipe
import os
from pathlib import Path
import subprocess
import sys

from . import audit_phase_a as audit
from . import eval_arena_a as arena

MODULE = "research.lifelong_memory.wave4_mem.mean_prefix_probe"
MODELS = tuple(name for name, cfg in arena.ARENA_MODELS.items()
               if cfg["rep"] == "latent" and cfg.get("k_lat") == 32 and cfg["ckpt"])
TAG = "attempt2_mean_prefix"
BASELINES = (audit.FIRST, audit.EMPTY, audit.FAIL, audit.RAND)
PREFIX_INFO = dict(l_mem=49, k_lat=32)
ROOT = arena.ROOT / "mean_prefix_probe"


class UndefinedSlotError(ValueError):
    """A slot has zero norm or no numerically well-defined mean direction."""


def matched_mean(z):
    """N x K x H encoder outputs -> one 1 x K x H prefix, before BF16 prefill."""
    import torch

    z = z.detach().to(device="cpu", dtype=torch.float64)
    if z.ndim != 3 or not all(z.shape) or not torch.isfinite(z).all():
        raise ValueError("Expected finite, nonempty N x K x H encodings")
    norms = z.norm(dim=-1)
    mean = z.mean(dim=0, keepdim=True)
    raw = mean.norm(dim=-1)
    target = norms.mean(dim=0, keepdim=True)
    if (norms <= 0).any() or (raw <= 1e-12 * target).any():
        raise UndefinedSlotError("Cannot match a zero or cancelling latent slot")
    prefix = mean * (target / raw).unsqueeze(-1)
    matched = prefix.norm(dim=-1)
    if not torch.isfinite(prefix).all() or not torch.allclose(matched, target, rtol=1e-12, atol=0):
        raise ArithmeticError("Slot norm matching failed")
    stored = prefix.bfloat16()
    stored_norm = stored.double().norm(dim=-1)
    cosine = torch.nn.functional.cosine_similarity
    diagnostics = dict(
        n_train=len(z), shape=list(prefix.shape), raw_mean_norms=raw[0].tolist(),
        target_norms=target[0].tolist(), matched_norms=matched[0].tolist(),
        max_abs_norm_error=float((matched - target).abs().max()),
        bf16_norms=stored_norm[0].tolist(),
        bf16_max_abs_norm_error=float((stored_norm - target).abs().max()),
        bf16_sha256=hashlib.sha256(stored.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
        cosine_to_mean=cosine(z.flatten(1), prefix.flatten(1), dim=1).tolist(),
        slot_cosine_to_mean=cosine(z, prefix, dim=-1).tolist(),
    )
    return prefix, diagnostics


def build_prefix(model):
    """Identical CPU computation for check-only and policy. Never build missing caches."""
    import torch
    from . import wave4_1_1 as w

    if model not in MODELS:
        raise ValueError(f"Expected a registered K=32 latent checkpoint: {model}")
    cfg = arena.ARENA_MODELS[model]
    path = arena.checkpoint_dir(cfg) / "rich_encoder.pt"
    encoder = w.RichLatentMemoryFormer(k_lat=cfg["k_lat"]).eval().requires_grad_(False)
    encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    z, sources, _ = encode_train_failures(encoder)
    prefix, diag = matched_mean(z)
    diag.update(model=model, checkpoint=str(path), sources=sources)
    return prefix, diag


def encode_train_failures(encoder):
    """Encode the paired Train failures and measure the frozen FSQ tokens they contain."""
    import torch
    from safetensors import safe_open
    from . import cf_dpo as cf

    if encoder.training or any(p.device.type != "cpu" for p in encoder.parameters()):
        raise ValueError("Train diagnostics require a CPU encoder in eval mode")
    pairs = cf.training_pairs(arena.native.read(arena.ROOT / "bank_index.json"))
    failures, sources = [], []
    for pair in pairs:
        e = pair.fail
        expected = Path("trajs") / arena.TASK / f"seed-{pair.seed}-p{e['policy_seed']}"
        if (e["task_id"] != arena.TASK or e["role"] != "train" or Path(e["traj_dir"]) != expected):
            raise ValueError(f"Invalid Train failure: {e['traj_dir']}")
        rich = torch.load(arena.ROOT / expected / "rich_exp_v3.pt", map_location="cpu",
                          weights_only=True, mmap=True)
        if rich["is_win"] or rich["prompt"] != e["prompt"] or rich["act_slots"].shape != (16, 5):
            raise ValueError(f"Invalid failure cache: {expected}")
        failures.append(rich)
        sources.append(dict(seed=pair.seed, policy_seed=e["policy_seed"], traj_dir=e["traj_dir"]))

    # The frozen embedding is shared by all checkpoints. Slice only the FSQ rows.
    ids = torch.stack([x["act_slots"] for x in failures])
    lo, hi = int(ids.min()), int(ids.max()) + 1
    with safe_open(arena.native.MODEL / "model.safetensors", framework="pt", device="cpu") as f:
        table = f.get_slice("model.language_model.embed_tokens.weight")
        if lo < 0 or hi > table.get_shape()[0]:
            raise ValueError("Out-of-vocabulary failure action")
        weight = table[lo:hi]

        def embed(tokens):
            return torch.nn.functional.embedding(tokens - lo, weight)

        with torch.inference_mode():
            z = torch.cat([encoder(rich, embed) for rich in failures])
            tokens, counts = ids.long().unique(return_counts=True)
            # Average over all 25 x 16 x 5 occurrences, including repeated tokens.
            fsq_l2 = float((embed(tokens).double().norm(dim=-1) * counts).sum() / ids.numel())
    if z.shape != (25, 32, 4096):
        raise ValueError(f"Unexpected Train encoding shape {tuple(z.shape)}")
    return z, sources, fsq_l2


def _check_reset(attempt, first):
    if not attempt["reset"] or any(attempt[k] != first[k] for k in ("initial_image_sha256", "initial_state")):
        raise ValueError("Failed reset or mismatched Arena scene")


def source_row(model, seed):
    """Read only completed deterministic Dev failures, with all original controls."""
    if seed not in arena.DEV_SEEDS:
        raise ValueError(f"Not an Arena Dev seed: {seed}")
    path = arena.result_path(model, "dev", seed)
    row = arena.native.read(path)
    if (row["model_name"], row["seed"], row["task_id"], row["split"], row["decoding"]) != (
            model, seed, arena.TASK, "dev", "deterministic"):
        raise ValueError(f"Mismatched Arena source: {path}")
    if not row["reset"] or not all(row.get(k) for k in BASELINES) or row[audit.FIRST]["final_success"]:
        raise ValueError(f"Expected a completed Arena first failure: {path}")
    for key in BASELINES:
        attempt = row[key]
        tag = "attempt1_empty" if key == audit.FIRST else key
        if attempt.get("attempt_tag") != tag or not isinstance(attempt.get("final_success"), bool):
            raise ValueError(f"Incomplete or mislabeled Arena attempt: {path} {key}")
        _check_reset(attempt, row[audit.FIRST])
        if key in (audit.FAIL, audit.RAND) and attempt["mem_info"] != PREFIX_INFO:
            raise ValueError(f"Missing or unequal original prefix: {path} {key}")
    return row


def compare(retry, reference):
    """One-based FSQ overlap and exact saved opening comparisons on this seed."""
    slots, other = retry.get("first_action_tokens"), reference.get("first_action_tokens")
    overlap = None
    if slots and other:
        if len(slots) != 5 or len(other) != 5:
            raise ValueError("Expected five FSQ slots")
        overlap = [i for i, (a, b) in enumerate(zip(slots, other, strict=True), 1) if a == b]
    text, prior = retry.get("opening_think"), reference.get("opening_think")
    similarity = None
    if text is not None and prior is not None:
        similarity = SequenceMatcher(None, text, prior, autojunk=False).ratio()
    return dict(**audit.telemetry(retry, reference), matching_slots=overlap,
                fsq_overlap=len(overlap) / 5 if overlap is not None else None,
                opening_similarity=similarity, reference_success=reference["final_success"],
                mean_success=retry["final_success"],
                recovery_delta=int(retry["final_success"]) - int(reference["final_success"]))


class MeanPrefixPolicy:
    """Delegate the whole episode to FrozenOra, adding only the pre-step prefill."""

    def __init__(self, ora, prefix):
        self.ora, self.prefix = ora, prefix
        self.info = None

    def __getattr__(self, key):
        return getattr(self.ora, key)

    async def start(self, prompt, seed):
        from .wave4_1_1 import prefill_latent_memory

        opened = await self.ora.start(prompt, seed)
        hf = self.ora.stream.session
        if not opened["fresh"] or self.info is not None:
            raise RuntimeError("Expected one fresh session per mean-prefix retry")
        self.info = prefill_latent_memory(self.backend.engine, self.backend.policy, hf,
                                          self.prefix, with_grad=False)
        if self.info != PREFIX_INFO or (hf.turn, hf.resident_tokens, hf.next_position) != (0, 49, 49):
            raise RuntimeError("Mean prefix changed the Arena wrapper or turn schedule")
        return opened


async def run_retry(ora, prefix, wire, message):
    if message["attempt_tag"] != TAG or message["spec"]["decoding"] != "deterministic":
        raise ValueError("Expected a deterministic mean-prefix retry")
    policy = MeanPrefixPolicy(ora, prefix)
    try:
        # The distinct tag bypasses both Arena's failure extraction and its
        # first-attempt writer. Arena still runs every step and closes the cache.
        cfg = arena.ARENA_MODELS[message["spec"]["model_name"]]
        await arena.interact_arena(policy, None, cfg, [], wire, message)
        if policy.info is None:
            raise RuntimeError("Arena did not apply the mean prefix")
        return policy.info
    finally:
        if ora.stream is not None:
            await ora.close_episode()


async def _policy(fd, model):
    from peft import PeftModel
    from ..icl.cot_injector import FrozenOra

    with Connection(fd) as wire:
        prefix, diagnostics = build_prefix(model)
        ora = FrozenOra(arena.native.MODEL)
        try:
            # Load the adapter from the exact directory used to construct the prefix.
            folder = Path(diagnostics["checkpoint"]).parent
            ora.backend.engine = PeftModel.from_pretrained(ora.backend.engine, str(folder), is_trainable=False).eval()
            prefix = prefix.bfloat16().to(ora.backend.engine.get_input_embeddings().weight.device)
            wire.send(diagnostics)
            while message := arena.infra.receive(wire, arena.HARD_TIMEOUT):
                wire.send(await run_retry(ora, prefix, wire, message))
        finally:
            ora.shutdown()


def _jobs(args, sha):
    for seed in args.seed:
        out = ROOT / sha / args.model / f"seed-{seed}.json"
        if out.exists():
            raise FileExistsError(f"Mean retry already recorded: {out}")
        yield seed, source_row(args.model, seed), out


@contextmanager
def _claim_jobs(args, sha):
    """Reject overlapping launches before run_card. Locks expire on process exit."""
    with ExitStack() as stack:
        for _, _, out in _jobs(args, sha):
            out.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(out.with_suffix(".lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if out.exists():
                raise FileExistsError(f"Mean retry already recorded: {out}")
        yield


def _retry_one(world, wire, row, diagnostics, sha):
    spec = dict(task_id=arena.TASK, seed=row["seed"], model_name=row["model_name"],
                split="dev", sha=sha, decoding="deterministic")
    first = row[audit.FIRST]
    # Supply only the reset evidence to Arena. No Dev failure pack enters the policy.
    reset = dict(initial_image_sha256=first["initial_image_sha256"],
                 initial_state=first["initial_state"], fail_pack_path=None)
    retry = world._run_one_attempt(wire, spec, TAG, reset)
    info = arena.infra.receive(wire, arena.EPISODE_TIMEOUT)
    if retry["mem_info"] is not None or info != PREFIX_INFO:
        raise RuntimeError("Missing or duplicate mean prefix")
    retry["mem_info"] = info
    _check_reset(retry, first)
    return dict(**spec, source_sha=row["sha"], source=str(arena.result_path(row["model_name"], "dev", row["seed"])),
                prefix=diagnostics, retry=retry, recovered=retry["final_success"],
                comparisons={k: compare(retry, row[k]) for k in BASELINES})


def _station(args, sha):
    jobs = list(_jobs(args, sha))
    parent, child = Pipe()
    proc = subprocess.Popen([str(arena.native.NATIVE), "-Bu", "-m", MODULE, "_policy",
                             str(child.fileno()), args.model], pass_fds=(child.fileno(),))
    child.close()
    try:
        diagnostics = arena.infra.receive(parent, 1800)
        world = arena.ArenaStation()
        try:
            for seed, row, out in jobs:
                arena.native.log("start mean retry", args.model, seed, diagnostics["bf16_sha256"])
                result = _retry_one(world, parent, row, diagnostics, sha)
                arena.native.write(out, result)
                arena.native.log(out, "recovered", result["recovered"])
        finally:
            world.station.close()
        parent.send(None)
    finally:
        parent.close()
        proc.wait()
    if proc.returncode:
        raise RuntimeError(f"Mean prefix worker exited with {proc.returncode}")


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--seed", type=int, nargs="+")
    p.add_argument("--gpu", type=int, choices=arena.native.GPUS)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args(argv)
    if not args.check_only and (not args.seed or args.gpu is None):
        p.error("Arena retries require --seed and --gpu")
    if args.seed and len(set(args.seed)) != len(args.seed):
        p.error("Duplicate seeds would repeat an Arena retry")
    return args


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parse(argv)
    if args.check_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        _, diag = build_prefix(args.model)
        for seed in args.seed or ():
            source_row(args.model, seed)
        print(json.dumps(dict(**diag, checked_seeds=args.seed or []), allow_nan=False))
        return
    native = arena.native
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=native.REPO, text=True).strip()
    env = dict(os.environ, ORA_RUNTIME=str(native.R), ORA_REPO=str(native.REPO),
               PYTHONPATH=f"{native.SIM}/layout:{native.SIM}/abc-rigor:{native.REPO}",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", ABC_PREFETCH="0", ABC_MJB_CACHE="0",
               ABC_SIM_CACHE_DIR=str(ROOT / "cache" / args.model), OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    with _claim_jobs(args, sha):
        Path(env["ABC_SIM_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
        subprocess.run(["python3", "followup-01/run_card.py", str(args.gpu), str(native.STATION),
                        "-Bu", "-m", MODULE, "_station", sha, *argv], cwd=native.R, env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_policy"]:
        asyncio.run(_policy(int(sys.argv[2]), sys.argv[3]))
    elif sys.argv[1:2] == ["_station"]:
        _station(_parse(sys.argv[3:]), sys.argv[2])
    else:
        main()
