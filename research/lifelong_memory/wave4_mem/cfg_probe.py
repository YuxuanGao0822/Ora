"""Dev-only, zero-training CFG on completed Arena A failures.

After authorization, from the station environment:
  python -m research.lifelong_memory.wave4_mem.cfg_probe \
      --model w411_latent_fail --seed 2201 2202 --alpha 0 1 --gpu 1

Only the prefix differs. The shadow has no memory (--contrast empty) or
Arena A's mismatched train failure (--contrast rand). Both branches consume
every selected token, including reasoning and native guard replacements.
Shadow logits are conditional on the *guided* history. Compare closed-loop
outcomes with the original paired Arena A runs.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, contextmanager
from functools import cache
import math
from multiprocessing.connection import Connection, Pipe
import os
from pathlib import Path
import random
import subprocess
import sys


MODULE = "research.lifelong_memory.wave4_mem.cfg_probe"
MODELS = ("w411_latent_fail", "w411_raw_fail")
CONTRASTS = ("empty", "rand")


def guided_logits(memory_logits, shadow_logits, legal_ids, alpha):
    """Use FP32 for the contrast, leaving all off-support logits unchanged."""
    if alpha == 0:
        return memory_logits
    m = memory_logits.index_select(0, legal_ids).float()
    s = shadow_logits.index_select(0, legal_ids).float()
    return memory_logits.float().clone().index_copy_(0, legal_ids, m + alpha * (m - s))


class PairedDecode:
    """Drive two HFSession caches from the native, single sampling loop.

    Only instance methods are bound for one episode. The second session is
    private to this loop. No concurrent forwards on the shared frozen engine.
    """

    def __init__(self, memory, shadow, alpha, *, contrast="empty", rand_source=None):
        if memory.cache is None or shadow.cache is None or memory.cache is shadow.cache:
            raise ValueError("CFG requires two independently opened HFSession caches")
        if contrast not in CONTRASTS or shadow.turn or memory.turn:
            raise ValueError("Attach a valid CFG contrast at the episode boundary")
        if contrast == "empty" and (shadow.resident_tokens or shadow.next_position or rand_source is not None):
            raise ValueError("Empty CFG requires a fresh shadow without a prefix")
        if contrast == "rand" and (shadow.resident_tokens <= 0 or shadow.next_position <= 0):
            raise ValueError("Rand CFG requires a prefilled shadow")
        self.mem, self.shadow, self.alpha = memory, shadow, alpha
        self.contrast, self.rand_source = contrast, rand_source
        self.forward, self.sample, self.commit = memory._forward, memory._sample, memory._commit
        self.rows, self.metrics = [], []
        self.offset = None
        self.shadow_logits = None

    @contextmanager
    def attached(self):
        self.mem._forward, self.mem._sample, self.mem._commit = self._forward, self._sample, self._commit
        try:
            yield self
        finally:
            self.mem._forward, self.mem._sample, self.mem._commit = self.forward, self.sample, self.commit
            self.shadow_logits = None

    def _check_alignment(self):
        if (self.mem.next_position - self.shadow.next_position != self.offset or
                self.mem.resident_tokens - self.shadow.resident_tokens != self.prefix_diff):
            raise RuntimeError("CFG branches lost M-RoPE or KV alignment")

    def _forward(self, ids, positions, **media):
        if self.offset is None:
            # Arena prefills FailMem directly *after* start_pair. Capture both
            # spans here. Raw video can give two different signed differences.
            self.prefix, self.shift = self.mem.resident_tokens, self.mem.next_position
            self.shadow_prefix, self.shadow_shift = self.shadow.resident_tokens, self.shadow.next_position
            if self.prefix <= 0 or self.shift <= 0:
                raise ValueError("Arena skipped the failure prefix, cannot run a CFG contrast")
            self.offset = self.shift - self.shadow_shift
            self.prefix_diff = self.prefix - self.shadow_prefix
        self._check_alignment()
        # The shadow bypasses HFSession._generate's context budget check.
        if self.shadow._kv[0].get_seq_length() + ids.numel() > self.shadow.cfg.max_context_tokens:
            raise RuntimeError("CFG shadow exceeds the context budget")
        logits = self.forward(ids, positions, **media)
        self.shadow_logits = self.shadow._forward(ids, positions - self.offset, **media)
        return logits

    def _commit(self, consumed, next_position, evict):
        self.commit(consumed, next_position, evict)
        self.shadow._commit(consumed, next_position - self.offset, evict)
        self.shadow.turn += 1
        self._check_alignment()

    def _sample(self, logits, ids, rule, *, chat, guard):
        import torch

        slot = len(ids)
        if chat or slot >= self.mem.n_slots or (slot and ids[0] not in self.mem.protocol.action_schedule[0]):
            return self.sample(logits, ids, rule, chat=chat, guard=guard)
        legal = self.mem._route if slot == 0 else self.mem._slots[slot]
        guided = guided_logits(logits, self.shadow_logits, legal, self.alpha)
        token, fired = self.sample(guided, ids, rule, chat=chat, guard=guard)
        # Top-1s below are prior to the native repeat guard. KL uses T=1.
        m, s, g = [x.index_select(0, legal).float() for x in (logits, self.shadow_logits, guided)]
        delta = m - s
        kl = (m.softmax(0) * (m.log_softmax(0) - s.log_softmax(0))).sum()
        self.rows.append(dict(turn=self.mem.turn, slot=slot, kind="route" if slot == 0 else "fsq",
                              chosen=token, guard_fired=fired))
        # Defer the diagnostic device-to-host copy until the rollout is over.
        self.metrics.append(torch.stack((legal[m.argmax()], legal[s.argmax()], legal[g.argmax()],
                                         kl, delta.std(unbiased=False))))
        return token, fired

    def diagnostics(self):
        import torch

        if self.offset is None:
            raise RuntimeError("CFG never decoded a prefixed turn")
        if self.mem.turn != self.shadow.turn:
            raise RuntimeError("CFG branches ended on different turns")
        self._check_alignment()
        top = f"top_{self.contrast}"
        if self.metrics:
            for row, (m, s, g, kl, rms) in zip(self.rows, torch.stack(self.metrics).tolist(), strict=True):
                row.update(top_mem=int(m), top_cfg=int(g), centered_delta_rms=rms)
                row[top] = int(s)
                row[f"kl_mem_{self.contrast}_nats"] = kl
        source = self.rand_source
        trace = dict(
            alpha=self.alpha, contrast=self.contrast, turns=self.mem.turn,
            prefix_tokens=self.prefix, position_shift=self.shift,
            shadow_prefix_tokens=self.shadow_prefix, shadow_position_shift=self.shadow_shift,
            offset=self.offset, prefix_diff=self.prefix_diff,
            rand_source_traj=source["traj_dir"] if source else None,
            rand_seed=int(source["seed"]) if source else None,
            rand_policy_seed=int(source["policy_seed"]) if source else None,
            n_slots=len(self.rows),
            cfg_mem_flips=sum(r["top_mem"] != r["top_cfg"] for r in self.rows), slots=self.rows,
        )
        trace[f"mem_{self.contrast}_flips"] = sum(r["top_mem"] != r[top] for r in self.rows)
        return trace


def _load(model_name):
    import torch
    from peft import PeftModel
    from ..icl.cot_injector import FrozenOra
    from . import eval_arena_a as arena
    from .wave4_1_1 import DEFAULT_D_MEM, RichLatentMemoryFormer

    cfg = arena.ARENA_MODELS[model_name]
    folder = arena.ROOT / "checkpoints" / cfg["ckpt"] / "final"
    ora = FrozenOra(arena.native.MODEL)
    ora.backend.engine = PeftModel.from_pretrained(ora.backend.engine, str(folder), is_trainable=False).eval()
    encoder = None
    if cfg["rep"] == "latent":
        encoder = RichLatentMemoryFormer(hidden_size=ora.backend.policy.hidden_size,
                                        d_mem=DEFAULT_D_MEM, k_lat=cfg["k_lat"]).to("cuda:0")
        encoder.load_state_dict(torch.load(folder / "rich_encoder.pt", map_location="cuda:0", weights_only=True))
        encoder.eval()
    return ora, encoder, cfg


@cache
def _rand_fail_pool():
    """Match arena_policy's ordered train bank once per worker, only for rand."""
    from . import eval_arena_a as arena
    from .wave4_1_1 import FIXED_TRAIN_ENV_SEEDS

    index = arena.native.read(arena.ROOT / "bank_index.json")
    pool = [x for x in index["tasks"].get(arena.TASK, [])
            if not x["final_success"] and int(x["seed"]) in FIXED_TRAIN_ENV_SEEDS and x["saved_turns"] >= 2]
    if not pool:
        raise ValueError("Arena A has no eligible RandFail trajectories")
    return pool


def _prefill_rand(backend, encoder, cfg, shadow, seed):
    """Mirror interact_arena's attempt2_randfail without starting another rollout."""
    import torch
    from . import wave4_1_1 as w

    pick = random.Random(int(seed) * 97 + 13).choice(_rand_fail_pool())
    engine, policy = backend.engine, backend.policy
    rich = w.load_or_build_rich_experience(engine, policy, pick)
    with torch.no_grad():
        if cfg["rep"] == "latent":
            base = engine.get_base_model() if hasattr(engine, "get_base_model") else engine
            z = encoder(rich, base.get_input_embeddings())
            w.prefill_latent_memory(engine, policy, shadow, z, with_grad=False)
        elif cfg["rep"] == "raw_full":
            prep = w.prepare_raw_experience_prefix(policy, rich, video_budget=int(cfg.get("video_budget", 512)))
            w.prefill_raw_experience(engine, shadow, prep, with_grad=False)
        else:
            raise ValueError(f"Unsupported CFG memory representation: {cfg['rep']}")
    return pick


async def run_retry(ora, encoder, cfg, wire, message):
    """Reuse Arena's exact prefix construction, observations, decoding and FSQ."""
    from . import eval_arena_a as arena

    if message["attempt_tag"] != "attempt2_failmem":
        raise ValueError("CFG requires a same-scene Arena A failure retry")
    spec = message["spec"]
    contrast = spec.get("contrast", "empty")
    start = ora.start
    shadow = pair = None

    async def start_pair(prompt, seed):
        nonlocal shadow, pair
        state = await start(prompt, seed)
        shadow = await ora.backend.open_session(ora.stream.context)
        await shadow._open()
        # Arena passes 0 as the policy seed. Selection uses the environment seed.
        source = _prefill_rand(ora.backend, encoder, cfg, shadow.session, spec["seed"]) if contrast == "rand" else None
        pair = PairedDecode(ora.stream.session, shadow.session, spec["alpha"],
                            contrast=contrast, rand_source=source)
        hooks.enter_context(pair.attached())
        return state

    try:
        with ExitStack() as hooks:
            ora.start = start_pair
            await arena.interact_arena(ora, encoder, cfg, [], wire, message)
            return pair.diagnostics()
    finally:
        ora.start = start
        try:
            if ora.stream is not None:
                await ora.close_episode()
        finally:
            if shadow is not None and shadow.opened:
                # Run the same weak-reference release checks for the shadow GDN/KV.
                ora.stream = shadow
                await ora.close_episode()


async def _policy(fd, model_name):
    with Connection(fd) as wire:
        ora, encoder, cfg = _load(model_name)
        try:
            wire.send("ready")
            while message := wire.recv():
                wire.send(await run_retry(ora, encoder, cfg, wire, message))
        finally:
            ora.shutdown()


def _failure(arena, model, seed):
    if seed not in arena.DEV_SEEDS:
        raise ValueError(f"Not an Arena Dev seed: {seed}")
    src = arena.result_path(model, "dev", seed)
    row = arena.native.read(src)
    if (row["model_name"], row["seed"], row["task_id"], row["split"], row["decoding"]) != (
            model, seed, arena.TASK, "dev", "deterministic"):
        raise ValueError(f"Mismatched Arena source: {src}")
    if not row["reset"] or row["attempt1"]["final_success"] or not row["attempt2_failmem"]:
        raise ValueError(f"Expected a completed failure retry: {src}")
    pack = Path(row["attempt1"]["fail_pack_path"])
    if pack != src.parent / "attempt1_fails" / f"seed-{seed}.pt" or not pack.is_file():
        raise FileNotFoundError(f"Missing paired failure trajectory for {src}")
    return row


def _station(args, sha):
    from . import eval_arena_a as arena
    arena.configure()
    native = arena.native
    parent, child = Pipe()
    proc = subprocess.Popen([str(native.NATIVE), "-Bu", "-m", MODULE, "_policy", str(child.fileno()), args.model],
                            pass_fds=(child.fileno(),))
    child.close()
    try:
        if parent.recv() != "ready":
            raise RuntimeError("CFG worker failed to initialize")
        world = arena.ArenaStation()
        try:
            for seed in args.seed:
                row = _failure(arena, args.model, seed)
                for alpha in args.alpha:
                    spec = dict(task_id=arena.TASK, seed=seed, model_name=args.model, split="dev",
                                sha=sha, decoding="deterministic", alpha=alpha, contrast=args.contrast)
                    retry = world._run_one_attempt(parent, spec, "attempt2_failmem", row["attempt1"])
                    trace = parent.recv()
                    if not retry["reset"]:
                        raise RuntimeError("CFG memory-session reset failed")
                    out = (arena.ROOT / "cfg_probe" / sha / args.model / args.contrast /
                           f"alpha-{alpha}" / f"seed-{seed}.json")
                    native.write(out, dict(**spec, source_sha=row["sha"],
                                           source=str(arena.result_path(args.model, "dev", seed)),
                                           retry=retry, cfg=trace))
                    native.log(out, "success", retry["final_success"], "flips", trace["cfg_mem_flips"])
        finally:
            world.station.close()
        parent.send(None)
    finally:
        parent.close()
        proc.wait()
    if proc.returncode:
        raise RuntimeError(f"CFG worker exited with {proc.returncode}")


def _parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, nargs="+", required=True)
    parser.add_argument("--alpha", type=float, nargs="+", required=True)
    parser.add_argument("--contrast", choices=CONTRASTS, default="empty")
    parser.add_argument("--gpu", type=int, choices=[1, 3, 4, 5, 6], required=True)
    args = parser.parse_args(argv)
    if any(not math.isfinite(a) or a < 0 for a in args.alpha):
        parser.error("alpha must be finite and nonnegative")
    return args


def main(argv=None):
    from . import eval_arena_a as arena
    native = arena.native
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parse(argv)
    for seed in args.seed:
        _failure(arena, args.model, seed)
    env = dict(os.environ, ORA_RUNTIME=str(native.R), ORA_REPO=str(native.REPO),
               PYTHONPATH=f"{native.SIM}/layout:{native.SIM}/abc-rigor:{native.REPO}",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", ABC_PREFETCH="0", ABC_MJB_CACHE="0",
               ABC_SIM_CACHE_DIR=str(arena.ROOT / "cfg_probe" / "cache"), OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    subprocess.run(["python3", "followup-01/run_card.py", str(args.gpu), str(native.STATION),
                    "-Bu", "-m", MODULE, "_station", *argv], cwd=native.R, env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_policy"]:
        asyncio.run(_policy(int(sys.argv[2]), sys.argv[3]))
    elif sys.argv[1:2] == ["_station"]:
        root = Path(__file__).resolve().parents[3]
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        _station(_parse(sys.argv[2:]), revision)
    else:
        main()
