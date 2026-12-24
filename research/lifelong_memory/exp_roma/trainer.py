"""Online RFT and experience-conditioned consolidation for native Ora.

Each sample replays the observation stream in order with separate reference and
policy caches. Two-turn truncated BPTT preserves the longer forward history.
The reference sees exactly the same conditioning, without LoRA. Full legal
supports at T=1 define KL and likelihood, independent of exploration top-k.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
from time import monotonic, sleep

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from research.ora_followup.rl_native import adapters, replay, windows
from research.ora_followup.rl_native.distribution import Kernel
from research.ora_sim.hf_session import HFSession
from ora.inference.streaming.backend import StreamingObservation
from ora.playground.presets import PRESETS
from ora.rl.rollout.sglang_session import Qwen35SglangSessionCfg
from ora.robot.protocol import decode_jpeg_rgb
from serving.sglang.serve import Policy, canonical_groundings

PRESET = PRESETS["abc-sim"]
SHAPES = tuple((*map(int, s.split("x")), 3) for s in PRESET["camera_shapes"])
WEIGHTS = dict(think=1., done=1.5, action=.5)
ANCHORS = dict(think=.01, done=.03, action=.05)
LEARNING_RATE = 1e-5
EPOCHS = 3
ACTION_KL_LIMIT = .08
DPO_BETA = .1
CONTRAST = .1
DROPOUT = .15


def load_model():
    """Load the same BF16 checkpoint for both residents and the trainer."""
    from transformers import Qwen3_5ForConditionalGeneration

    torch.manual_seed(42)
    serving = PRESET["serving"]
    policy = Policy(adapters.BASE, max_input_tokens=serving["context"])
    cfg = Qwen35SglangSessionCfg(
        protocol=policy.protocol, temperature=1., max_context_tokens=serving["context"],
        max_text_tokens=serving["max_text_tokens"], newline_token_id=policy.newline_token_id,
        image_token_id=policy.image_token_id, hidden_size=policy.hidden_size, capture_visual_features=False)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(adapters.BASE), local_files_only=True, token=False, trust_remote_code=False,
        use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False)
    return model.requires_grad_(False).eval().to("cuda:0"), policy, cfg


def _lora(model):
    return {k: p for k, p in model.named_parameters() if ".lora_" in k}


@torch.no_grad()
def _restore(model, path):
    target = _lora(model)
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.keys() != target.keys():
        raise ValueError(f"Unexpected adapter keys in {path}")
    for key, param in target.items():
        param.copy_(data[key])


@torch.inference_mode(False)
def hotload(model, path):
    """Switch a resident between adapter snapshots and fresh Ora, without merging."""
    from peft import PeftModel

    if path is not None:
        if not isinstance(model, PeftModel):
            model = adapters.attach(model, "all_lm")
        _restore(model, path)
        model.base_model.enable_adapter_layers()
    elif isinstance(model, PeftModel):
        model.base_model.disable_adapter_layers()
    return model.requires_grad_(False).eval()


@contextmanager
def _session(model, policy, cfg):
    s = HFSession(model, cfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id),
                  "exp-roma-replay", 0)
    asyncio.run(s.open())
    try:
        yield s
    finally:
        asyncio.run(s.close())
        policy.encoder._observation_layouts.clear()
        policy.encoder._positions.clear()


def _labels(turn, opening, protocol):
    """Each sampled decision occurs once. Route includes FSQ slot 0 and done."""
    for i, token in enumerate(turn["ids"]):
        if opening and i == 0:
            continue
        if i and turn["ids"][i-1] == protocol.stop_token_id:
            break
        if i == 0:
            yield i, token, "route", 0, "done"
        elif turn["kind"] == "action":
            yield i, token, "action", i, "action"
        else:
            channel = "done" if token == protocol.done_token_id else "think"
            yield i, token, "text", None, channel


def _packet(policy, session, prepared, visual, turn, check):
    """Restore synthetic closure tokens. The final prediction is never consumed."""
    tokens = list(turn["ids"])
    if turn["kind"] == "action":
        tokens.append(policy.protocol.stop_token_id)
    if turn["kind"] in ("text", "action"):
        tokens += [policy.newline_token_id, policy.terminal_id]
    ids = prepared.input_ids.reshape(-1)
    n = ids.numel()
    pos = prepared.position_ids.reshape(3, n) + session.next_position
    start = int(pos.max()) + 1
    end = start + len(tokens) - 1
    ids = torch.cat((ids, ids.new_tensor(tokens[:-1])))
    pos = torch.cat((pos, torch.arange(start, end).expand(3, -1)), 1)
    evict = turn["kind"] == "action"
    resident = session.resident_tokens + (0 if evict else ids.numel())
    if check:
        assert n == turn.get("n_input", n) and resident == turn.get("resident_after", resident)
    return dict(steps=tokens, ids=ids, positions=pos, n_input=n, evicted=evict,
                resident_after=resident, next_position_after=session.next_position if evict else end,
                visual_features=visual, image_token_id=policy.image_token_id), end


def _forward(model, source, packet, end):
    """Recompute against a private cache branch, including convolution tails."""
    def step(_):
        branch = windows._fork(source)
        with windows._private_writes(branch):
            h = replay.forward_turn(model, branch, packet, end)
        return h.clone(), branch

    return checkpoint(step, packet["visual_features"], use_reentrant=False, preserve_rng_state=False)


@dataclass
class Terms:
    loss: torch.Tensor
    plan: torch.Tensor
    continuation: torch.Tensor | None


class Replay:
    def __init__(self, model, policy, cfg):
        self.model, self.policy, self.cfg = model, policy, cfg
        self.base = model.get_base_model()
        self.kernel = Kernel(policy.protocol, policy.terminal_b_id, policy.newline_token_id, policy.terminal_id)

    @torch.no_grad()
    def observation(self, frame, turn, prompt):
        rgb = tuple(decode_jpeg_rgb(b, shape) for b, shape in zip(frame["images"], SHAPES, strict=True))
        obs = StreamingObservation(turn, 0, 2000., rgb, np.asarray(frame["state"], dtype=np.float32))
        prepared = self.policy.prepare_gpu(obs, canonical_groundings(prompt) if turn == 0 else None)
        output = self.base.model.get_image_features(
            pixel_values=prepared.pixel_values, image_grid_thw=prepared.image_grid_thw.to("cuda"), return_dict=True)
        visual = output.pooler_output
        if not torch.is_tensor(visual):
            visual = torch.cat(tuple(visual), dim=0)
        return obs, prepared, visual.to(dtype=torch.bfloat16)

    def projection(self, current, reference, legal, targets):
        # Blocked output projections bound the working set for long think turns.
        def logp(h):
            return self.base.lm_head(h).index_select(1, legal).float().log_softmax(-1)

        logits, ref = logp(current), logp(reference)
        col = torch.searchsorted(legal, targets)[:, None]
        lp = logits.gather(1, col).flatten()
        ratio = lp - ref.gather(1, col).flatten()
        kl = (logits.exp() * (logits - ref)).sum(-1)
        return -lp.sum(), kl.sum(), ratio.sum()

    def score(self, h, ref, labels, counts, stats):
        groups = defaultdict(list)
        for i, token, kind, slot, channel in labels:
            groups[kind, slot, channel].append((i, token))
        loss = plan = h.new_zeros((), dtype=torch.float32)
        continuation = None
        for (kind, slot, c), rows in groups.items():
            legal = self.kernel._indices(kind, slot, h.device)
            for j in range(0, len(rows), 64):
                block = rows[j:j+64]
                indices, targets = (torch.tensor(v, device=h.device) for v in zip(*block))
                live = h.index_select(0, indices)
                frozen = ref.index_select(0, indices)
                nll, kl, ratio = checkpoint(self.projection, live, frozen, legal, targets,
                                            use_reentrant=False, preserve_rng_state=False)
                if c == "think":
                    plan = plan + ratio
                if counts:
                    loss = loss + (WEIGHTS[c]*nll + ANCHORS[c]*kl) / counts[c]
                    stats["nll_"+c] += nll.detach()
                    stats["kl_"+c] += kl.detach()
                    stats["tokens_"+c] += len(block)
            if not counts and rows[-1][1] == self.policy.protocol.done_token_id:
                # Binary DPO on premature stops. The alternative is the total
                # probability of all legal continuations at this exact state.
                def odds(row):
                    z = self.base.lm_head(row).index_select(0, legal).float()
                    done = legal == self.policy.protocol.done_token_id
                    return z.masked_fill(done, -torch.inf).logsumexp(0) - z[done].sum()
                continuation = odds(h[rows[-1][0]]) - odds(ref[rows[-1][0]])
        return Terms(loss, plan, continuation)

    def sequence(self, frames, prompt, stats, *, failed=False, check=False):
        """Unroll every observed transition, skipping gradients on failed motor spans."""
        p = self.policy.protocol
        turns = [t for frame in frames for t in frame["turns"]]
        labels = [list(_labels(t, i == 0, p)) for i, t in enumerate(turns)]
        counts = Counter(c for row in labels for *_, c in row) if not failed else None
        with _session(self.model, self.policy, self.cfg) as template, \
             _session(self.model, self.policy, self.cfg) as base:
            # An opening preference graph may outlive the negative session.
            # Its checkpoint recomputation owns the initial cursor.
            cursor = windows._fork(template)
            for frame in frames:
                obs, prepared, visual = self.observation(frame, cursor.turn, prompt)
                for j, turn in enumerate(frame["turns"]):
                    i = cursor.turn
                    if j:
                        prepared = self.policy.prepare_gpu(obs, None)
                    packet, end = _packet(self.policy, cursor, prepared, visual, turn, check)
                    with self.model.disable_adapter(), torch.no_grad():
                        ref = replay.forward_turn(self.model, base, packet, end)
                    if failed and i and turn["kind"] != "done":
                        with torch.no_grad():
                            replay.forward_turn(self.model, cursor, packet, end)
                        continue
                    h, cursor = _forward(self.model, cursor, packet, end)
                    decisions = labels[i][-1:] if failed and i else labels[i]
                    terms = self.score(h, ref, decisions, counts, stats)
                    boundary = failed or cursor.turn % 2 == 0 or cursor.turn == len(turns)
                    if boundary:
                        cursor = windows._fork(cursor, detach=True)
                    yield terms, boundary

    def train_sample(self, pair, check=False):
        """One positive NLL + KL, optionally a task-matched failure preference."""
        positive, negative, prefix = pair
        stats = Counter()
        frames = positive.frames()
        if negative is not None:
            bad = self.synthetic_negative(frames) if check else negative.frames()
            if not bad[-1]["turns"] or bad[-1]["turns"][-1]["kind"] != "done":
                bad = [dict(bad[0], turns=bad[0]["turns"][:1])]
            terms = [loss for loss, _ in self.sequence(bad, prefix+negative.prompt, stats, failed=True)]
            rejected = terms[0].plan
            continuation = terms[-1].continuation
            del bad, terms

        objective = 0.
        for i, (loss, boundary) in enumerate(self.sequence(frames, prefix+positive.prompt, stats, check=check)):
            objective = objective + loss.loss
            if i == 0 and negative is not None:
                plan = F.softplus(-DPO_BETA * (loss.plan - rejected))
                objective = objective + CONTRAST * plan
                stats["dpo_sum"] += plan.detach()
                stats["n_pairs"] += 1
                if continuation is not None:
                    stop = F.softplus(-DPO_BETA * continuation)
                    objective = objective + CONTRAST * stop
                    stats["stop_sum"] += stop.detach()
                    stats["n_stops"] += 1
                del rejected, continuation
            if boundary:
                objective.backward()
                objective = 0.
        return {k: v.item() if torch.is_tensor(v) else v for k, v in stats.items()}

    def synthetic_negative(self, frames):
        """Numerics only. Never put this constructed alternative into a stream."""
        p = self.policy.protocol
        text = self.policy.tokenizer.encode("Wait.", add_special_tokens=False)
        opening = dict(kind="text", ids=[p.think_token_id, *text, p.stop_token_id])
        return [dict(frames[0], turns=[opening, dict(kind="done", ids=[p.done_token_id])])]

    @torch.no_grad()
    def signature(self, positive):
        frame = positive.frames()[0]
        with _session(self.model, self.policy, self.cfg) as s:
            _, prepared, visual = self.observation(frame, 0, positive.prompt)
            packet, end = _packet(self.policy, s, prepared, visual, frame["turns"][0], True)
            h = replay.forward_turn(self.model, s, packet, end)
            return self.base.lm_head(h[:16]).float().cpu()


@dataclass
class Episode:
    path: Path
    seed: int
    prompt: str
    prefix: str
    history_size: int
    success: bool

    @classmethod
    def read(cls, path):
        row = json.loads(path.read_text())
        if not 1000 <= row["seed"] < 2000:
            raise ValueError(f"Training split violation in {path}")
        return cls(path.parent, row["seed"], row["prompt"], row["prefix"], row["history_size"], row["success"])

    def frames(self):
        return torch.load(self.path / "episode.pt", map_location="cpu", weights_only=True)


def schedule(folder, stage, arm, check):
    """Reshuffle successes and refresh replay, preferences and dropout each epoch."""
    def samples(i):
        return [Episode.read(path) for path in sorted((folder / f"T{i}/train").glob("*/episode.json"))]

    current = samples(stage)
    if check:
        job = (current[0], current[0], "")
        return [(1, [job]), (1, [job])], 0
    positives = [e for e in current if e.success]
    negatives = [e for e in current if not e.success]
    history = [[e for e in samples(i) if e.success] for i in range(1, stage)]
    history = [pool for pool in history if pool]
    rng = random.Random(5100 + stage)
    n, width = len(positives), 3 if history else 4

    def sample(pos, replayed=False):
        neg = None
        if arm == "A4" and negatives and not replayed:
            matched = [e for e in negatives if e.seed == pos.seed]
            later = [e for e in negatives if e.history_size >= pos.history_size]
            neg = rng.choice(matched or later or negatives)
        # The positive query is valid for both branches if the negative
        # started at the same or a later snapshot. Otherwise use the earlier
        # snapshot so neither outcome can be in the shared prefix.
        source = neg if neg and neg.history_size < pos.history_size else pos
        prefix = "" if arm == "A2" or rng.random() < DROPOUT else source.prefix
        return pos, neg, prefix

    batches = []
    for epoch in range(1, EPOCHS + 1):
        rng.shuffle(positives)
        padded = positives + rng.choices(positives, k=-n % width)
        for i in range(0, n, width):
            batch = [sample(pos) for pos in padded[i:i+width]]
            if history:
                batch.append(sample(rng.choice(rng.choice(history)), replayed=True))
            batches.append((epoch, batch))
    return batches, n


def write(path, data):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(data, tmp)
    else:
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def wait_for(path):
    while not path.exists():
        if (path.parent / "failed").exists():
            raise RuntimeError("Another training rank failed")
        sleep(.25)


def checkpoint_weights(path, model):
    write(path, {k: p.detach().cpu() for k, p in _lora(model).items()})


def normalized(stats):
    def mean(key, count):
        return stats[key] / stats[count] if stats[count] else None

    return {
        **{name+"_"+c: mean(name+"_"+c, "tokens_"+c) for name in ("kl", "nll") for c in WEIGHTS},
        **{"tokens_"+c: stats["tokens_"+c] for c in WEIGHTS},
        "dpo": mean("dpo_sum", "n_pairs"), "n_pairs": stats["n_pairs"],
        "dpo_stop": mean("stop_sum", "n_stops"), "n_stops": stats["n_stops"],
    }


def diagnostics(steps, epoch_totals):
    """Report pre-update means and endpoints separately. This never stops training."""
    fields = [f"{metric}_{c}" for metric in ("kl", "nll") for c in WEIGHTS]

    def endpoint(rows):
        action = [row["kl_action"] for row in rows if row["kl_action"] is not None]
        peak = max(action, default=None)
        healthy = peak < ACTION_KL_LIMIT if rows and len(action) == len(rows) else None
        last = {"last_"+k: rows[-1][k] if rows else None for k in fields}
        return dict(**last, max_kl_action=peak, action_kl_healthy=healthy)

    metrics = []
    for epoch, totals in epoch_totals.items():
        rows = [r for r in steps if r["epoch"] == epoch]
        metrics.append(dict(epoch=epoch, n_steps=len(rows), **normalized(totals), **endpoint(rows)))
    changes = {}
    for k in fields:
        available = len(metrics) == EPOCHS and metrics[0][k] is not None and metrics[-1][k] is not None
        changes["delta_"+k] = metrics[-1][k] - metrics[0][k] if available else None
    return dict(epochs=len(metrics), epoch_metrics=metrics, action_kl_limit=ACTION_KL_LIMIT,
                **endpoint(steps), **changes)


def selfcheck(obj, sample, adapter, before, log):
    """Exercise the same hot-switch path as each inference resident."""
    trained = obj.signature(sample)
    hotload(obj.model, None)
    disabled = obj.signature(sample)
    with torch.no_grad():
        for p in _lora(obj.model).values():
            p.zero_()
    hotload(obj.model, adapter)
    reloaded = obj.signature(sample)
    measurements = dict(
        disabled_max_error=(disabled-before).abs().max().item(),
        reload_max_error=(reloaded-trained).abs().max().item(),
        update_max_delta=(trained-before).abs().max().item())
    if not (torch.equal(before, disabled) and torch.equal(trained, reloaded)
            and measurements["update_max_delta"] > 0 and sum(log["tokens_"+c] for c in WEIGHTS) > 0):
        raise RuntimeError(f"Hot-load mismatch: {measurements}")
    return measurements


def optimize(args, output, attempt):
    """Synchronous data parallelism on one host, independent run_card locks.

    Each rank publishes a local summed gradient. Rank 0 applies AdamW once to
    the global mean and publishes the next immutable adapter for all ranks.
    """
    start = monotonic()
    batches, n_success = schedule(output.parent, args.stage, args.arm, args.check)
    base, policy, cfg = load_model()
    model = adapters.attach(base, "all_lm")
    if args.stage > 1:
        _restore(model, output.parent / f"T{args.stage-1}/adapter.pt")
    obj = Replay(model, policy, cfg)
    params = list(_lora(model).values())
    if args.rank == 0:
        optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=.01)
        if args.check:
            check_sample = batches[0][1][0][0]
            before = obj.signature(check_sample)
    totals = Counter()
    epoch_totals = defaultdict(Counter)
    steps = []
    peak = 0.
    for step, (epoch, batch) in enumerate(batches, 1):
        t = monotonic()
        torch.cuda.reset_peak_memory_stats()
        model.zero_grad(set_to_none=True)
        local = Counter()
        for pair in batch[args.rank::args.ranks]:
            local.update(obj.train_sample(pair, args.check))
        gradient = torch.nn.utils.parameters_to_vector([p.grad for p in params])
        files = [attempt / f"grad-{step}-{rank}.pt" for rank in range(args.ranks)]
        weights = attempt / f"adapter-{step:03d}.pt"
        write(files[args.rank], dict(grad=gradient.cpu(), stats=dict(local),
                                     peak=torch.cuda.max_memory_allocated()/2**30))
        if args.rank:
            wait_for(weights)
            _restore(model, weights)
            continue
        total = Counter()
        gradient.zero_()
        for path in files:
            wait_for(path)
            record = torch.load(path, weights_only=True, map_location="cpu")
            gradient.add_(record["grad"].to(gradient))
            total.update(record["stats"])
            peak = max(peak, record["peak"])
            path.unlink()
        gradient.div_(len(batch))
        cursor = 0
        for p in params:
            p.grad.copy_(gradient[cursor:cursor+p.numel()].view_as(p))
            cursor += p.numel()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        if not torch.stack([torch.isfinite(p).all() for p in params]).all():
            raise FloatingPointError("Non-finite adapter after step")
        checkpoint_weights(weights, model)
        totals.update(total)
        epoch_totals[epoch].update(total)
        ids = [dict(positive=str(pos.path), negative=str(neg.path) if neg else None,
                    history=pos.path.parents[1] != output, conditioned=bool(prefix),
                    prefix_history_size=min(pos.history_size, neg.history_size) if neg else pos.history_size)
               for pos, neg, prefix in batch]
        row = dict(step=step, epoch=epoch, grad_norm=float(grad_norm), seconds=monotonic()-t, peak_gib=peak,
                   **normalized(total), samples=ids)
        steps.append(row)
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (attempt / "steps.jsonl").open("a") as stream:
            print(line, file=stream)
    if args.rank == 0:
        samples = [job for step in steps for job in step["samples"]]
        n_history = sum(job["history"] for job in samples)
        result = dict(arm=args.arm, stage=args.stage, check=args.check, n_steps=len(steps),
                      n_success=n_success, n_train=len(samples)-n_history, n_history=n_history,
                      n_conditioned=sum(s["conditioned"] for s in samples), lr=LEARNING_RATE,
                      weights=WEIGHTS, kl_weights=ANCHORS, dropout=DROPOUT, dpo_beta=DPO_BETA,
                      contrast=CONTRAST if args.arm == "A4" else 0., ranks=args.ranks,
                      steps=str(attempt / "steps.jsonl") if steps else None, peak_gib=peak,
                      **normalized(totals), **diagnostics(steps, epoch_totals))
        adapter = output / "adapter.pt"
        checkpoint_weights(adapter, model)
        if args.check:
            result.update(selfcheck(obj, check_sample, adapter, before, result))
        if not steps:
            result["skipped"] = "no current successes, adapter unchanged"
        result["seconds"] = monotonic()-start
        write(output / "train.json", result)
        print("TRAIN", json.dumps(result, allow_nan=False), flush=True)
    policy.encoder.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=["A2", "A3", "A4"], required=True)
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--ranks", type=int, choices=[1, 4], default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    output = args.root / args.arm / f"T{args.stage}"
    run = os.environ["EXP_ROMA_ATTEMPT"] if args.ranks > 1 else str(os.getpid())
    attempt = output / f"updates-{run}"
    attempt.mkdir(parents=True, exist_ok=True)
    try:
        optimize(args, output, attempt)
    except BaseException:
        (attempt / "failed").touch()
        raise


if __name__ == "__main__":
    main()
