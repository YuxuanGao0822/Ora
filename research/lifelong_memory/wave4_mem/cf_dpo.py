"""Phase A.2. Offline preference learning on W411 pairs and a separate CFG probe.

check-data is CPU-only. verify replays a real pair with gradients and no step.
train starts from a completed W411 checkpoint. Run both via run_card.py.
cfg delegates to the isolated, two-session inference controller.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import random
import sys

from .cfg_probe import PairedDecode, guided_logits, run_retry

__all__ = ["PairedDecode", "guided_logits", "run_retry", "Objective", "verify", "train"]


@dataclass(frozen=True)
class Pair:
    win: dict
    fail: dict

    @property
    def seed(self):
        return int(self.win["seed"])


def training_pairs(index) -> list[Pair]:
    from . import wave4_1_1 as w

    pairs = []
    for task in w.PILOT_TASKS:
        scenes = {}
        for e in index["tasks"][task]:
            if int(e["seed"]) in w.FIXED_TRAIN_ENV_SEEDS and e["saved_turns"] >= 2:
                scenes.setdefault(int(e["seed"]), []).append(e)
        for _, rows in sorted(scenes.items()):
            rows.sort(key=lambda x: int(x["policy_seed"]))
            for win in (x for x in rows if x["final_success"]):
                fail = next((x for x in rows if not x["final_success"]
                             and int(x["policy_seed"]) != int(win["policy_seed"])), None)
                if fail:
                    pairs.append(Pair(win, fail))
    if len(pairs) != 25 or len({p.seed for p in pairs}) != 25:
        raise ValueError("Expected the 25 distinct Phase A training scenes")
    return pairs


def epoch_plan(pairs, rng, dropout=0.2):
    """Shuffle within Train. Draw exactly five empty BC contexts at the default rate."""
    order = rng.sample(pairs, len(pairs))
    drop = set(rng.sample(range(len(order)), round(len(order) * dropout)))
    return [(p, rng.choice([q.fail for q in pairs if q.seed != p.seed
                           and q.fail["task_id"] == p.win["task_id"]]), i in drop)
            for i, p in enumerate(order)]


def load_record(entry, filename="turns.pt"):
    import torch
    from .collect import ROOT

    return torch.load(ROOT / entry["traj_dir"] / filename, map_location="cpu", weights_only=False)


def check_alignment(pair, win, fail, memory):
    """Check the actual bytes/state of o0 and the 16 one-chunk failure transitions."""
    for entry, pack in ((pair.win, win), (pair.fail, fail)):
        if any(pack[k] != entry[k] for k in ("task_id", "seed", "policy_seed", "final_success")):
            raise ValueError(f"Manifest/trajectory mismatch at {pair.seed}")
    if (not win["final_success"] or fail["final_success"] or memory["is_win"]
            or win["policy_seed"] == fail["policy_seed"]
            or any(win[k] != fail[k] for k in ("task_id", "seed", "prompt"))
            or win["obs_by_chunk"][1] != fail["obs_by_chunk"][1]):
        raise ValueError(f"Invalid counterfactual pair at {pair.seed}")
    observations = fail["obs_by_chunk"]
    actions = {t["chunk_idx"]: t["generated"][:5] for t in fail["turns"] if t["kind"] == "action"}
    chunks = memory["transition_chunks"]
    if len(chunks) != 16 or memory["prompt"] != fail["prompt"]:
        raise ValueError(f"Invalid failure record at {pair.seed}")
    for c, act in zip(chunks, memory["act_slots"].tolist(), strict=True):
        if c not in observations or c + 1 not in observations or actions.get(c) != act:
            raise ValueError(f"Misaligned failure action at {pair.seed}/{c}")


def checked_pair(pair):
    win, fail = load_record(pair.win), load_record(pair.fail)
    check_alignment(pair, win, fail, load_record(pair.fail, "rich_exp_v3.pt"))
    return win, fail


@dataclass(frozen=True)
class Objective:
    # |preference| <= .05 gives |logit| <= 1. At the reference, DPO's
    # coefficient is .4. Its upper bound plus an active hinge is .8 + .2.
    beta: float = 20.0
    lambda_dpo: float = 0.04
    lambda_ct: float = 0.2
    gamma: float = 0.015  # nats per W411 action/route token in motor_mean
    w_motor: float = 1.0
    w_think: float = 0.25
    score_mode: str = "motor_mean"


def logp(stats, obj=Objective()):
    """Score scalar or batched W411 channel means. Counts are audit data only."""
    if obj.score_mode == "motor_mean":
        return -stats["act_nll"]
    if obj.score_mode == "weighted_mean":
        return -(obj.w_motor * stats["act_nll"] + obj.w_think * stats["text_nll"])
    raise ValueError(f"Unknown score mode: {obj.score_mode}")


def reference_record(stats, obj):
    """Freeze both scores and the underlying means/counts before any update."""
    record = dict(score_mode=obj.score_mode, w_motor=obj.w_motor, w_think=obj.w_think)
    for branch in ("chosen", "rejected"):
        s = stats[branch]
        record[branch] = dict(score=logp(s, obj), act_nll=s["act_nll"], text_nll=s["text_nll"],
                              n_act=s["n_act"], n_text=s["n_text"])
    return record


def score_gradients(stats, reference, obj):
    """Differentiate the objective w.r.t. W411's two channel means per branch.

    Empty dropout replaces only BC's context. Gradients include each term's
    loss coefficient, before batch scaling. The fixed reference supplies
    per-token scores for the chosen and rejected trajectories, as a frozen
    record or an ordered pair of scalar scores.
    """
    import torch
    from torch.nn import functional as F

    means = torch.tensor([[s["act_nll"], s["text_nll"]] for s in stats.values()],
                         dtype=torch.float64, requires_grad=True)
    counts = [[s["n_act"], s["n_text"]] for s in stats.values()]
    if any(n_act <= 0 or n_text < 0 for n_act, n_text in counts):
        raise ValueError(f"Invalid W411 token counts: {counts}")
    scores = logp(dict(act_nll=means[:, 0], text_nll=means[:, 1]), obj)
    ll = dict(zip(stats, scores, strict=True))
    if isinstance(reference, dict):
        if (reference["score_mode"] != obj.score_mode or
                (obj.score_mode == "weighted_mean" and
                 (reference["w_motor"], reference["w_think"]) != (obj.w_motor, obj.w_think))):
            raise ValueError("Reference and policy score definitions differ")
        reference = (reference["chosen"]["score"], reference["rejected"]["score"])
    bc = means[list(stats).index("empty" if "empty" in stats else "chosen")]
    fbc = obj.w_motor * bc[0] + obj.w_think * bc[1]
    ratio = (ll["chosen"] - reference[0]) - (ll["rejected"] - reference[1])
    dpo = F.softplus(-obj.beta * ratio)
    gap = ll["chosen"] - ll["random"]
    ct = F.relu(obj.gamma - gap)
    terms = dict(fbc=fbc, dpo=obj.lambda_dpo * dpo, ct=obj.lambda_ct * ct)
    loss = sum(terms.values())
    grads = {name: torch.autograd.grad(term, means, retain_graph=True)[0]
             for name, term in terms.items()}
    weights = sum(grads.values())
    by_term = {name: dict(zip(stats, grad.tolist(), strict=True))
               for name, grad in grads.items()}
    metrics = dict(loss=loss.item(), fbc=fbc.item(), dpo=dpo.item(), ct=ct.item(),
                   preference=ratio.item(), memory_gap=gap.item(),
                   score_mode=obj.score_mode, logp={k: x.item() for k, x in ll.items()}, counts=counts,
                   grad_channels=["act_nll", "text_nll"], grad_weights=by_term)
    if (not math.isfinite(metrics["loss"]) or not torch.isfinite(means).all()
            or not torch.isfinite(weights).all()):
        raise FloatingPointError(metrics)
    return dict(zip(stats, weights.tolist(), strict=True)), metrics


def backward_pair(replay, reference, obj, *, drop=False, scale=1.0):
    """Two passes, one window graph at a time. No optimizer step between branches."""
    branches = ["chosen", "rejected", "random"] + (["empty"] if drop else [])
    stats = {k: replay(k, backward=False) for k in branches}
    if reference is None:  # verification at the unmodified reference
        reference = reference_record(stats, obj)
    weights, metrics = score_gradients(stats, reference, obj)
    for k, (motor, think) in weights.items():
        if motor == think == 0:
            continue
        again = replay(k, backward=True, w_motor=motor, w_think=think, loss_scale=scale)
        # Check each channel even if its score coefficient is zero or the
        # changes cancel in weighted_mean. A sum can hide either discrepancy.
        if (any(stats[k][n] != again[n] for n in ("n_act", "n_text"))
                or any(not math.isclose(stats[k][n], again[n], abs_tol=1e-8, rel_tol=1e-7)
                       for n in ("act_nll", "text_nll"))):
            raise RuntimeError(f"Non-reproducible {k} replay: {stats[k]} vs {again}")
    return metrics


class W411Replay:
    """One resident model. Freeze the reference by scoring all pairs before any update."""

    def __init__(self, name):
        import torch
        from peft import set_peft_model_state_dict, get_peft_model_state_dict
        from safetensors.torch import load_file
        from . import wave4_1_1 as w

        self.cfg = w.W411_RUNS[name]
        self.model, self.policy, self.session = w.load_trainable_ora(self.cfg["arm"], dropout=0.0)
        folder = w.ROOT / "checkpoints" / name / "final"
        state = load_file(str(folder / "adapter_model.safetensors"))
        if state.keys() != get_peft_model_state_dict(self.model, save_embedding_layers=False).keys():
            raise ValueError(f"LoRA projection mismatch for {folder}")
        set_peft_model_state_dict(self.model, state)
        self.model.eval()
        self.encoder = None
        if self.cfg["rep"] == "latent":
            self.encoder = w.RichLatentMemoryFormer(hidden_size=self.policy.hidden_size, k_lat=self.cfg["k_lat"])
            self.encoder.load_state_dict(torch.load(folder / "rich_encoder.pt", map_location="cpu", weights_only=True))
            # MHA training mode avoids a no_grad-only fast path. W411 encoder dropout is zero.
            self.encoder.to(self.model.get_input_embeddings().weight.device).train()

    def groups(self):
        yield dict(params=[p for p in self.model.parameters() if p.requires_grad], lr=self.cfg["lr"])
        if self.encoder is not None:
            yield dict(params=list(self.encoder.parameters()), lr=self.cfg["enc_lr"])

    def prepare(self, pair, random_failure=None):
        from . import wave4_1_1 as w

        win, fail = checked_pair(pair)
        chosen, rejected = (w.precompute_episode_inputs(self.model, self.policy, p) for p in (win, fail))

        def memory(entry):
            rich = load_record(entry, "rich_exp_v3.pt")
            if self.encoder is not None:
                return dict(encoder=self.encoder, rich_exp=rich)
            return dict(prep_raw=w.prepare_raw_experience_prefix(self.policy, rich, video_budget=self.cfg["video_budget"]))

        actual = memory(pair.fail)
        context = dict(chosen=actual, rejected=actual, empty={})
        if random_failure is not None:
            context["random"] = memory(random_failure)

        def run(branch, **kw):
            turns = rejected if branch == "rejected" else chosen
            return w.run_w411_episode_bptt(self.model, self.policy, self.session, turns,
                                           window_turns=self.cfg["window_turns"], **context[branch], **kw)
        return run

    def reference(self, pair, obj):
        run = self.prepare(pair)
        stats = {k: run(k, backward=False) for k in ("chosen", "rejected")}
        return reference_record(stats, obj)

    def save(self, path):
        import torch

        self.model.save_pretrained(str(path), save_embedding_layers=False)
        if self.encoder is not None:
            torch.save(self.encoder.state_dict(), path / "rich_encoder.pt")


def verify(engine, pairs, obj):
    """Real model gate. No optimizer step, no reference drift, no new episodes."""
    import torch

    pair = pairs[0]
    groups = list(engine.groups())
    try:
        run = engine.prepare(pair, pairs[1].fail)
        metrics = backward_pair(run, None, obj)
        norms = {}
        for key, group in zip(("lora", "encoder"), groups):
            norms[key] = float(torch.nn.utils.clip_grad_norm_(group["params"], math.inf, error_if_nonfinite=True))
            if norms[key] <= 0:
                raise RuntimeError(f"No gradient in {key}")
        return dict(seed=pair.seed, random_seed=pairs[1].seed, norms=norms, **metrics)
    finally:
        for group in groups:
            for p in group["params"]:
                p.grad = None


def train(engine, pairs, obj, args, gate):
    import subprocess
    import torch
    from . import wave4_1_1 as w

    out = w.ROOT / "checkpoints" / f"cf_dpo_{args.model}_{args.run_id}"
    out.mkdir(parents=True, exist_ok=False)
    cfg = engine.cfg
    manifest = dict(source=args.model, args=vars(args), objective=asdict(obj), gate=gate,
                    sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=w.native.REPO, text=True).strip(),
                    train_config=cfg, train_seeds=[p.seed for p in pairs],
                    spans="saved W411 action/route and text channel means", dropout_target="MC-FBC only")
    w.native.write(out / "manifest.json", manifest)
    rng = random.Random(args.seed)
    refs = {p.seed: engine.reference(p, obj) for p in pairs}
    w.native.write(out / "reference.json", refs)
    groups = list(engine.groups())
    parameters = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    size = cfg["grad_accum"]
    steps = args.epochs * math.ceil(len(pairs) / size)
    warmup = max(2, int(steps * 0.1))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.55 + 0.45 * math.cos(math.pi * (step - warmup) / max(1, steps - warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    step = 0
    with (out / "updates.jsonl").open("w") as log:
        for epoch in range(1, args.epochs + 1):
            plan = epoch_plan(pairs, rng, args.dropout)
            for start in range(0, len(plan), size):
                batch = plan[start:start + size]
                opt.zero_grad(set_to_none=True)
                detail = []
                for pair, other, drop in batch:
                    report = backward_pair(engine.prepare(pair, other), refs[pair.seed], obj,
                                           drop=drop, scale=1 / len(batch))
                    detail.append(dict(win=pair.win["traj_dir"], fail=pair.fail["traj_dir"],
                                       random=other["traj_dir"], empty_bc=drop, **report))
                norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
                lr = sched.get_last_lr()
                opt.step()
                sched.step()
                step += 1
                row = dict(epoch=epoch, step=step, grad_norm=norm, lr=lr, pairs=detail)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                w.native.log(f"[{out.name}] epoch={epoch} step={step}/{steps} gnorm={norm:.4f}")
            engine.save(out / f"epoch_{epoch}")
    engine.save(out / "final")
    w.native.write(out / "train_summary.json", dict(**manifest, opt_steps=step, n_train=len(pairs)))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["cfg"]:
        from . import cfg_probe
        return cfg_probe.main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check-data", "verify", "train", "cfg"])
    parser.add_argument("--model", choices=["w411_latent_fail", "w411_raw_fail"], default="w411_latent_fail")
    parser.add_argument("--run-id", default="v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    for k, default in asdict(Objective()).items():
        if k == "score_mode":
            parser.add_argument("--score-mode", choices=("motor_mean", "weighted_mean"), default=default,
                                help="DPO/CT use negative action/route mean NLL (default) or negative "
                                     "weighted sum of action/route and text mean NLLs")
        else:
            parser.add_argument("--" + k.replace("_", "-"), type=float, default=default)
    args = parser.parse_args(argv)
    from . import wave4_1_1 as w

    pairs = training_pairs(w.native.read(w.ROOT / "bank_index.json"))
    if args.mode == "check-data":
        for pair in pairs:
            checked_pair(pair)
        print(json.dumps(dict(aligned_pairs=len(pairs), seeds=[p.seed for p in pairs],
                              failure_transitions=len(pairs) * w.NUM_EXP_STEPS)))
        return
    w.torch.manual_seed(args.seed)
    obj = Objective(**{k: getattr(args, k) for k in asdict(Objective())})
    engine = W411Replay(args.model)
    gate = verify(engine, pairs, obj)
    print(json.dumps(gate, allow_nan=False), flush=True)
    if args.mode == "train":
        train(engine, pairs, obj, args, gate)


if __name__ == "__main__":
    main()
