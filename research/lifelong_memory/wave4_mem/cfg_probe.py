"""Dev-only, zero-training CFG on completed Arena A failures.

After authorization, from the station environment:
  python -m research.lifelong_memory.wave4_mem.cfg_probe \
      --model w411_latent_fail --seed 2201 2202 --alpha 0 1 --gpu 1

Only the failed prefix differs. Both branches consume every selected token,
including reasoning and native guard replacements. Thus the empty logits are
conditional on the *guided* history. They do not estimate an empty rollout's
success. Compare closed-loop outcomes with the original paired Arena A runs.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, contextmanager
import math
from multiprocessing.connection import Connection, Pipe
import os
from pathlib import Path
import subprocess
import sys


MODULE = "research.lifelong_memory.wave4_mem.cfg_probe"
MODELS = ("w411_latent_fail", "w411_raw_fail")


def guided_logits(memory_logits, empty_logits, legal_ids, alpha):
    """Use FP32 for the contrast, leaving all off-support logits unchanged."""
    if alpha == 0:
        return memory_logits
    m = memory_logits.index_select(0, legal_ids).float()
    e = empty_logits.index_select(0, legal_ids).float()
    return memory_logits.float().clone().index_copy_(0, legal_ids, m + alpha * (m - e))


class PairedDecode:
    """Drive two HFSession caches from the native, single sampling loop.

    Only instance methods are bound for one episode. The second session is
    private to this loop. No concurrent forwards on the shared frozen engine.
    """

    def __init__(self, memory, empty, alpha):
        if memory.cache is None or empty.cache is None or memory.cache is empty.cache:
            raise ValueError("CFG requires two independently opened HFSession caches")
        if empty.resident_tokens or empty.next_position or empty.turn or memory.turn:
            raise ValueError("Attach CFG at the episode boundary with a fresh empty branch")
        self.mem, self.empty, self.alpha = memory, empty, alpha
        self.forward, self.sample, self.commit = memory._forward, memory._sample, memory._commit
        self.rows, self.metrics = [], []
        self.offset = None
        self.empty_logits = None

    @contextmanager
    def attached(self):
        self.mem._forward, self.mem._sample, self.mem._commit = self._forward, self._sample, self._commit
        try:
            yield self
        finally:
            self.mem._forward, self.mem._sample, self.mem._commit = self.forward, self.sample, self.commit
            self.empty_logits = None

    def _forward(self, ids, positions, **media):
        if self.offset is None:
            # Arena's prefill writes the memory cache directly, before step().
            # For raw video, M-RoPE span differs from the number of KV tokens.
            self.offset = self.mem.next_position
            self.prefix = self.mem.resident_tokens
            if not self.prefix:
                raise ValueError("Arena skipped the failure prefix, cannot run a CFG contrast")
        logits = self.forward(ids, positions, **media)
        self.empty_logits = self.empty._forward(ids, positions - self.offset, **media)
        return logits

    def _commit(self, consumed, next_position, evict):
        self.commit(consumed, next_position, evict)
        self.empty._commit(consumed, next_position - self.offset, evict)
        self.empty.turn += 1
        if (self.mem.next_position - self.empty.next_position != self.offset or
                self.mem.resident_tokens - self.empty.resident_tokens != self.prefix):
            raise RuntimeError("CFG branches lost M-RoPE or KV alignment")

    def _sample(self, logits, ids, rule, *, chat, guard):
        import torch

        slot = len(ids)
        if chat or slot >= self.mem.n_slots or (slot and ids[0] not in self.mem.protocol.action_schedule[0]):
            return self.sample(logits, ids, rule, chat=chat, guard=guard)
        legal = self.mem._route if slot == 0 else self.mem._slots[slot]
        guided = guided_logits(logits, self.empty_logits, legal, self.alpha)
        token, fired = self.sample(guided, ids, rule, chat=chat, guard=guard)
        # Top-1s below are prior to the native repeat guard. KL uses T=1.
        m, e, g = [x.index_select(0, legal).float() for x in (logits, self.empty_logits, guided)]
        delta = m - e
        kl = (m.softmax(0) * (m.log_softmax(0) - e.log_softmax(0))).sum()
        self.rows.append(dict(turn=self.mem.turn, slot=slot, kind="route" if slot == 0 else "fsq",
                              chosen=token, guard_fired=fired))
        # Defer the diagnostic device-to-host copy until the rollout is over.
        self.metrics.append(torch.stack((legal[m.argmax()], legal[e.argmax()], legal[g.argmax()],
                                         kl, delta.std(unbiased=False))))
        return token, fired

    def diagnostics(self):
        import torch

        if self.mem.turn != self.empty.turn:
            raise RuntimeError("CFG branches ended on different turns")
        if self.metrics:
            for row, (m, e, g, kl, rms) in zip(self.rows, torch.stack(self.metrics).tolist(), strict=True):
                row.update(top_mem=int(m), top_empty=int(e), top_cfg=int(g),
                           kl_mem_empty_nats=kl, centered_delta_rms=rms)
        return dict(
            alpha=self.alpha, turns=self.mem.turn, prefix_tokens=self.prefix, position_shift=self.offset,
            n_slots=len(self.rows), mem_empty_flips=sum(r["top_mem"] != r["top_empty"] for r in self.rows),
            cfg_mem_flips=sum(r["top_mem"] != r["top_cfg"] for r in self.rows), slots=self.rows,
        )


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


async def run_retry(ora, encoder, cfg, wire, message):
    """Reuse Arena's exact prefix construction, observations, decoding and FSQ."""
    from . import eval_arena_a as arena

    if message["attempt_tag"] != "attempt2_failmem":
        raise ValueError("CFG requires a same-scene Arena A failure retry")
    start = ora.start
    shadow = pair = None

    async def start_pair(prompt, seed):
        nonlocal shadow, pair
        state = await start(prompt, seed)
        shadow = await ora.backend.open_session(ora.stream.context)
        await shadow._open()
        pair = PairedDecode(ora.stream.session, shadow.session, message["spec"]["alpha"])
        hooks.enter_context(pair.attached())
        return state

    try:
        with ExitStack() as hooks:
            ora.start = start_pair
            await arena.interact_arena(ora, encoder, cfg, [], wire, message)
            return pair.diagnostics()
    finally:
        ora.start = start
        if ora.stream is not None:
            await ora.close_episode()
        if shadow is not None and shadow.opened:
            # Run the same weak-reference release checks for the empty GDN/KV.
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
                                sha=sha, decoding="deterministic", alpha=alpha)
                    retry = world._run_one_attempt(parent, spec, "attempt2_failmem", row["attempt1"])
                    trace = parent.recv()
                    if not retry["reset"]:
                        raise RuntimeError("CFG memory-session reset failed")
                    out = arena.ROOT / "cfg_probe" / sha / args.model / f"alpha-{alpha}" / f"seed-{seed}.json"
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
    parser.add_argument("--gpu", type=int, choices=[1], required=True)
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
