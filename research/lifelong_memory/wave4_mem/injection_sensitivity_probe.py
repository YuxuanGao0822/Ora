"""Offline injection dose response, no simulator or training.

Run --check-only under CPU Python. Under one run_card lease use --part all.
Part A uses native single-episode BF16 generation plus two controlled readouts.
Part B batches equal-length prefixes over the SAME complete positive trajectory.
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
from time import monotonic

import torch

from . import cf_dpo as cf
from . import eval_arena_a as arena
from . import mean_prefix_probe as mp
from . import wave4_1_1 as w
from .train import _turn_embeds

MODELS = ("cf_dpo_v1_ep1", "cf_dpo_a0_ep1", "cf_dpo_a1_ep1")
MEANS = dict(zip(MODELS, (
    "a68fe91872ac8e4ca2a88a39a661d074672d315dbcf079bf522d0edf0cf46928",
    "6509f9fe721885b28e6e94d355d00b9b227bca2e6d89aa0ff6bc32f466613f5a",
    "3987ac4ad04591ca09429b4d7ae4725fee0705028821233af1066af44b1da20f",
), strict=True))
ARMS = ("Empty", "Relevant", "Random", "Mean")
OTHER = ("Empty", "Random", "Mean")
ALPHAS = (0., .5, 1., 2.)
READOUTS = ("natural", "anchored_greedy", "common_history")
ROOT = arena.ROOT


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save(path, obj):
    require(not path.exists(), f"Refusing to overwrite {path}")
    w.native.write(path, obj)


def folder(name):
    return arena.checkpoint_dir(arena.ARENA_MODELS[name])


def donors(index, seed):
    pool = [x for x in index["tasks"][arena.TASK] if not x["final_success"]
            and int(x["seed"]) in w.FIXED_TRAIN_ENV_SEEDS and x["saved_turns"] >= 2
            and int(x["seed"]) != seed]
    return random.Random(seed * 97 + 13).choice(pool)


def pack_path(model, seed):
    return arena.result_path(model, "dev", seed).parent / "attempt1_fails" / f"seed-{seed}.pt"


def pack(model, seed):
    first = mp.source_row(model, seed)["attempt1"]
    f = pack_path(model, seed)
    require(Path(first["fail_pack_path"]) == f, f"Pack path {seed}")
    x = torch.load(f, map_location="cpu", weights_only=False)
    frame = x["obs_by_chunk"][1]
    require((x["seed"], x["task_id"], x["final_success"]) == (seed, arena.TASK, False)
            and set(x["obs_by_chunk"]) == set(range(1, 161))
            and frame["state"] == first["initial_state"]
            and [hashlib.sha256(j).hexdigest() for j in frame["images"]] == first["initial_image_sha256"],
            f"Reset or pack mismatch at {model}/{seed}")
    return x


def manifest(n_train):
    index = w.native.read(ROOT / "bank_index.json")
    train = cf.training_pairs(index)[:n_train]
    dev, inputs, checkpoints = {}, {}, {}
    for model, expected in zip(MODELS, (9, 8, 11), strict=True):
        d = arena.result_path(model, "dev", 2200).parent
        require(set(d.glob("seed-*.json")) == {d / f"seed-{s}.json" for s in arena.DEV_SEEDS}, model)
        dev[model] = []
        checkpoints[model] = {f: digest(folder(model) / f) for f in (
            "adapter_config.json", "adapter_model.safetensors", "rich_encoder.pt")}
        for s in arena.DEV_SEEDS:
            row = w.native.read(d / f"seed-{s}.json")
            require(row["reset"] and row["seed"] == s and row["split"] == "dev"
                    and row["model_name"] == model, "Dev ledger mismatch")
            if row["attempt1"]["final_success"]:
                continue
            x = pack(model, s)
            dev[model].append(s)
            a = row["attempt1"]
            item = inputs.setdefault(str(s), dict(anchor=model, packs={}, initial=sha(
                [a["initial_image_sha256"], a["initial_state"], x["prompt"]])))
            require(item["initial"] == sha([a["initial_image_sha256"], a["initial_state"], x["prompt"]]),
                    "Inconsistent cross-model reset")
            item["packs"][model] = digest(pack_path(model, s))
        require(len(dev[model]) == expected, "Changed Dev cohort")
    rows = []
    for p in train:
        rows.append(dict(seed=p.seed, win=p.win["traj_dir"], fail=p.fail["traj_dir"],
                         win_sha256=digest(ROOT / p.win["traj_dir"] / "turns.pt"),
                         failure_sha256=digest(ROOT / p.fail["traj_dir"] / "rich_exp_v3.pt")))
    seeds = [*map(int, inputs), *(p.seed for p in train)]
    random_sources = {}
    for seed in seeds:
        r = donors(index, seed)
        path = ROOT / r["traj_dir"] / "rich_exp_v3.pt"
        if not path.exists():
            path = path.with_name("turns.pt")
        random_sources[str(seed)] = dict(seed=r["seed"], policy_seed=r["policy_seed"], traj_dir=r["traj_dir"],
                                         file=path.name, sha256=digest(path))
    return dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                                cwd=Path(__file__).parent).strip(),
                dev=dev, train=rows, random_sources=random_sources, means=MEANS,
                inputs=inputs, checkpoints=checkpoints, alphas=list(ALPHAS), arms=list(ARMS),
                units="FSQ conditional nats/token. U(Rel-control) = control NLL minus Relevant NLL.")


def prefix_bytes(z):
    return z.to(torch.bfloat16).contiguous().view(torch.uint8).cpu().numpy().tobytes()


def variants(zs):
    # Empty has no wrapper. At alpha zero the same 49-token wrapper and 32
    # zero vectors remain. Canonicalize signed zero before byte deduplication.
    tensors, keys = {"Empty": None}, {}
    for a in ALPHAS:
        row = {"Empty": "Empty"}
        for name in ARMS[1:]:
            z = zs[name]
            value = (a * z if a else torch.zeros_like(z)).bfloat16()
            key = hashlib.sha256(prefix_bytes(value)).hexdigest()
            tensors.setdefault(key, value)
            row[name] = key
        keys[str(a)] = row
    return keys, tensors


def slots(logits, supports):
    # Compare exactly the legal FSQ logits (condition on Act at the route).
    rows = []
    for v, ids in zip(logits, supports, strict=True):
        v = v.detach().float().cpu()
        require(v.ndim == 1 and v.numel() == len(ids) and torch.isfinite(v).all(), "Invalid FSQ scores")
        i = int(v.argmax())  # first index breaks a tie like HFSession._draw
        best, runner = v.topk(2).values.tolist()
        ulp = math.ldexp(1., max(-133, math.frexp(abs(best))[1] - 8)) if best else 2.**-133
        rows.append(dict(token=int(ids[i]), index=i, top1=best, top2=runner, margin=best-runner,
                         ulp=ulp, margin_ulp=(best-runner)/ulp))
    require(len(rows) == 5, "Expected five action slots")
    return rows


def contrast(left, right, logged_l, logged_r):
    result = []
    for x, y, a, b in zip(left, right, logged_l, logged_r, strict=True):
        d = x.cpu().double() - y.cpu().double()
        # ULP unit is local to the Relevant top-1 in this slot, not always .125.
        metrics = dict(l2=float(d.norm()), linf=float(d.abs().max()),
                       rel_top1_delta=float(d[a["index"]]), max_delta=a["top1"] - b["top1"])
        result.append(dict(flip=a["token"] != b["token"], **metrics,
                           **{k + "_ulp": v / a["ulp"] for k, v in metrics.items()}))
    return result


def mean_prefix(model):
    z, diag = mp.build_prefix(model)
    require(diag["bf16_sha256"] == MEANS[model], f"Mean mismatch {model}")
    return z.bfloat16()


def model_inputs(model, ora):
    from peft import PeftModel
    engine = PeftModel.from_pretrained(ora.backend.engine, str(folder(model)), is_trainable=False)
    ora.backend.engine = engine.requires_grad_(False).eval()
    enc = w.RichLatentMemoryFormer(k_lat=32)
    enc.load_state_dict(torch.load(folder(model) / "rich_encoder.pt", weights_only=True, map_location="cpu"))
    return enc.requires_grad_(False).eval().to("cuda:0"), mean_prefix(model).to("cuda:0")


@torch.no_grad()
def encoded(ora, encoder, avg, rel, source):
    net, p = ora.backend.engine, ora.backend.policy
    path = ROOT / source["traj_dir"] / source["file"]
    require(digest(path) == source["sha256"], "Changed random donor")
    rnd = torch.load(path, map_location="cpu", weights_only=False)
    if source["file"] == "turns.pt":
        rnd = w.extract_rich_experience(net, p, rnd)  # never populate a missing cache
    require(not rnd["is_win"] and not rel["is_win"], "Expected two failure memories")
    emb = net.get_base_model().get_input_embeddings()
    return variants(dict(Relevant=encoder(rel, emb), Random=encoder(rnd, emb), Mean=avg))


def prefill(ora, hf, z):
    if z is not None:
        info = w.prefill_latent_memory(ora.backend.engine, ora.backend.policy, hf, z, with_grad=False)
        require(info == mp.PREFIX_INFO and hf.turn == 0, "Latent prefill mismatch")


async def natural(ora, data, z):
    ora.native.SIM = (0., 1, 0., 1)
    await ora.start(data["prompt"], 0)
    ora.backend.adaptive_action_temperature = False
    hf, values = ora.stream.session, []
    sample = hf._sample

    def observe(logits, ids, *args, **kw):
        token, hit = sample(logits, ids, *args, **kw)
        i = len(ids)
        if i < 5 and (ids[0] if ids else token) in hf.protocol.action_schedule[0]:
            require(not hit and i == len(values), "Unexpected first-action guard or slot")
            values.append(logits.index_select(0, hf._slots[i]))
        return token, hit

    try:
        prefill(ora, hf, z)
        hf._sample = observe
        out = await ora.step(**data["obs_by_chunk"][1])
        require(len(values) == 5 and len(out["token_ids"]) == 5, "No complete natural first action")
        text = [x["ids"] for x in hf.trace if x["kind"] != "action"]
        return values, dict(tokens=out["token_ids"], opening_sha256=sha(text), n_opening=sum(map(len, text)))
    finally:
        del hf._sample
        await ora.close_episode()


def fresh(model, p, cfg):
    from research.ora_sim.hf_session import HFSession
    return HFSession(model, cfg, p.protocol, None, (p.terminal_id, p.terminal_b_id), "dose", 0)


@torch.no_grad()
def anchored(ora, turns, z, teacher):
    """Recorded opening as a single teacher-forced prefill per text turn.

    Then score the action one slot at a time, either consuming the common
    previous action tokens or feeding back the greedy choices under this arm.
    """
    net, p = ora.backend.engine, ora.backend.policy
    hf = fresh(net, p, ora.backend.session_cfg)
    asyncio.run(hf.open())
    try:
        prefill(ora, hf, z)
        for pt in turns[:-1]:
            w._forward_turn(net, hf, pt)
        pt = turns[-1]
        n, dev = pt["n_input"], hf.device
        pos = pt["obs_pos"].to(dev) + hf.next_position
        emb = _turn_embeds(net.get_base_model(), pt, dev)[:, :n]
        gen_pos = int(pos.max()) + 1
        scores = []
        for i, ids in enumerate(hf._slots):
            h = net.get_base_model().model.language_model(
                inputs_embeds=emb, position_ids=pos.reshape(3, 1, -1),
                past_key_values=hf.cache, use_cache=True, return_dict=True).last_hidden_state[:, -1:]
            l = net.get_base_model().lm_head(h)[0, 0].index_select(0, ids)
            scores.append(l)
            tok = pt["targets"][i] if teacher else int(ids[l.argmax()])
            emb = net.get_input_embeddings()(torch.tensor([[tok]], device=dev))
            pos = torch.full((3, 1), gen_pos+i, device=dev, dtype=torch.long)
        return scores, hf._slots
    finally:
        asyncio.run(hf.close())


def part_a(model, plan, seed, ora, encoder, avg):
    data = pack(model, seed)
    anchor = plan["inputs"][str(seed)]["anchor"]
    tape = pack(anchor, seed) if anchor != model else data
    opening = [t for t in tape["turns"] if t["chunk_idx"] == 1]
    require(opening[-1]["kind"] == "action" and all(t["kind"] != "action" for t in opening[:-1]),
            "Expected a single first action")
    p, net = ora.backend.policy, ora.backend.engine
    turns = w.precompute_episode_inputs(net, p, dict(tape, turns=opening))
    rel = w.extract_rich_experience(net, p, data)
    keys, tensors = encoded(ora, encoder, avg, rel, plan["random_sources"][str(seed)])
    logged, raw = {}, {}
    for i, (key, z) in enumerate(tensors.items(), 1):
        t0 = monotonic()
        values, info = asyncio.run(natural(ora, data, z))
        common, supports = anchored(ora, turns, z, True)
        greedy, _ = anchored(ora, turns, z, False)
        raw[key] = dict(natural=values, anchored_greedy=greedy, common_history=common)
        logged[key] = {r: slots(values, supports) for r, values in raw[key].items()}
        require(info["tokens"] == [s["token"] for s in logged[key]["natural"]], "Native logits disagree")
        logged[key]["native_info"] = info
        w.native.log(model, "A", seed, f"{i}/{len(tensors)}", info["tokens"], round(monotonic()-t0, 2))
    diff = {}
    for a, mapping in keys.items():
        rel = mapping["Relevant"]
        diff[a] = {r: {c: contrast(raw[rel][r], raw[mapping[c]][r], logged[rel][r], logged[mapping[c]][r])
                       for c in OTHER} for r in READOUTS}
    prior = mp.source_row(model, seed)
    match = {arm: logged[keys["1.0"][arm]]["native_info"]["tokens"] == prior[k]["first_action_tokens"]
             for arm, k in zip(ARMS[:3], ("attempt1", "attempt2_failmem", "attempt2_randfail"), strict=True)}
    return dict(keys=keys, scores=logged, diffs=diff, historical_fsq_equal=match,
                common_opening_sha256=sha(opening[:-1]), common_fsq=turns[-1]["targets"][:5])



def batch_prefill(model, p, hf, z):
    """W411 text wrapper and positions. Every lane has exactly 32 latent vectors."""
    base = model.get_base_model()
    emb = base.get_input_embeddings()
    n = z.shape[0]

    def text(s):
        ids = p.tokenizer.encode(s, add_special_tokens=False)
        return emb(torch.tensor(ids, device=hf.device)).unsqueeze(0).expand(n, -1, -1)

    inputs = torch.cat((text(w.MEM_HDR_TEXT), z.to(emb.weight), text(w.MEM_FTR_TEXT)), dim=1)
    require(inputs.shape[1] == 49 and z.shape[1] == 32, "Bad prefix")
    positions = torch.arange(49, device=hf.device).expand(3, n, 49).contiguous()
    out = base.model.language_model(position_ids=positions, inputs_embeds=inputs,
                                    past_key_values=hf.cache, use_cache=True, return_dict=True)
    require(out.past_key_values is hf.cache, "Lost batched cache")
    hf._commit(49, 49, False)


def replay_batch(model, p, hf, turns, z=None, *, progress=None):
    """Full CF-DPO teacher forcing. Batch only the prefix axis.

    Each turn retains every token, including the action suffix and all CoT.
    After an action only its full-attention KV is evicted. Unlike the original
    train loss, skip all unused non-FSQ LM-head projections.
    """
    b = 1 if z is None else len(z)
    if z is not None:
        batch_prefill(model, p, hf, z)
    base = model.get_base_model()
    labels = [pt["targets"][:5] for pt in turns if pt["kind"] == "action"]
    target = torch.tensor(labels, device=hf.device)
    # HFSession sorts every legal support. Resolve target offsets once.
    offsets = []
    for i, ids in enumerate(hf._slots):
        indices = torch.searchsorted(ids, target[:, i].contiguous())
        require(torch.equal(ids[indices], target[:, i]), "Invalid FSQ label")
        offsets.append(indices)
    losses = []
    for index, pt in enumerate(turns):
        length = pt["full_ids"].numel()
        pos = pt["obs_pos"] + hf.next_position
        start = int(pos.max()) + 1
        used = length - pt["n_input"]
        gen_pos = torch.arange(used).expand(3, -1) + start
        pos = torch.cat([pos, gen_pos], dim=1).to(hf.device)
        x = _turn_embeds(base, pt, hf.device)
        output = base.model.language_model(position_ids=pos[:, None].expand(3, b, length).contiguous(),
                                           past_key_values=hf.cache, inputs_embeds=x.expand(b, -1, -1).contiguous(),
                                           use_cache=True, return_dict=True)
        require(output.past_key_values is hf.cache, "Lost trajectory cache")
        if pt["kind"] == "action":
            n = pt["n_input"] - 1
            logits = base.lm_head(output.last_hidden_state[:, n:n+5]).float()
            j = len(losses)
            ce = [torch.nn.functional.cross_entropy(logits[:, i].index_select(-1, ids),
                                                     offsets[i][j].expand(b), reduction="none")
                  for i, ids in enumerate(hf._slots)]
            losses.append(torch.stack(ce).mean(dim=0))
            del logits
        hf._commit(length, start+used, pt["evicted"])
        hf.turn += 1
        if progress and (index+1) % 100 == 0:
            w.native.log(progress, f"{index+1}/{len(turns)}", "batch", b)
    require(len(losses) == len(labels) > 0, "No FSQ targets")
    result = torch.stack(losses).double()
    require(torch.isfinite(result).all(), "Nonfinite NLL")
    return [dict(fsq_nll=x.mean().item(), fsq_init_nll=x[0].item(), n_fsq=len(x)*5) for x in result.T]


def utilities(keys, scores):
    return {a: {k: {m: scores[row[k]][m] - scores[row["Relevant"]][m] for m in ("fsq_nll", "fsq_init_nll")}
                for k in OTHER} for a, row in keys.items()}


@torch.no_grad()
def part_b(model, plan, record, ora, encoder, avg, turns):
    seed = record["seed"]
    rel = torch.load(ROOT / record["fail"] / "rich_exp_v3.pt", map_location="cpu", weights_only=False)
    keys, tensors = encoded(ora, encoder, avg, rel, plan["random_sources"][str(seed)])
    net, p = ora.backend.engine, ora.backend.policy

    def evaluate(names):
        hf = fresh(net, p, ora.backend.session_cfg)
        asyncio.run(hf.open())
        try:
            z = None if not names else torch.cat([tensors[k] for k in names])
            return replay_batch(net, p, hf, turns, z, progress=f"{model} B {seed}")
        finally:
            asyncio.run(hf.close())

    names = [k for k in tensors if k != "Empty"]
    scores = dict(zip(names, evaluate(names), strict=True))
    scores["Empty"], = evaluate([])
    parity = {}
    if seed == plan["train"][0]["seed"]:
        key = keys["1.0"]["Relevant"]
        single, = evaluate([key])
        parity = dict(single=single, batched=scores[key],
                      abs_delta={m: abs(single[m]-scores[key][m]) for m in ("fsq_nll", "fsq_init_nll")})
    return dict(keys=keys, scores=scores, utility=utilities(keys, scores),
                batch_width=len(names), numerical_control=parity)


def todo(out, plan, part, model, seed):
    path = out / part / model / f"seed-{seed}.json"
    if path.exists():
        row = w.native.read(path)
        require((row["model"], row["seed"], row["part"], row["plan_sha256"]) ==
                (model, seed, part, sha(plan)), "Resume mismatch")
        require(set(row["keys"]) == set(map(str, ALPHAS)) and all(
            set(arms) == set(ARMS) and set(arms.values()) <= set(row["scores"]) for arms in row["keys"].values()),
            "Incomplete record")
        return None
    return path


def emit(path, plan, part, model, seed, stats, start):
    data = dict(model=model, seed=seed, part=part, plan_sha256=sha(plan), **stats,
                seconds=monotonic()-start)
    save(path, data)
    w.native.log(part, model, seed, "done", round(data["seconds"], 2), "s")


def worker_a(rank, out, plan):
    from ..icl.cot_injector import FrozenOra
    model = MODELS[rank]
    ora = None
    try:
        for seed in plan["dev"][model]:
            path = todo(out, plan, "A", model, seed)
            if path is None:
                continue
            if ora is None:
                ora = FrozenOra(w.native.MODEL)
                encoder, avg = model_inputs(model, ora)
            start = monotonic()
            w.native.log(model, "A", seed, "start")
            emit(path, plan, "A", model, seed, part_a(model, plan, seed, ora, encoder, avg), start)
    finally:
        if ora is not None:
            ora.shutdown()


def worker_b(out, plan):
    """The frozen ViT and prompt embeddings are shared across all three adapters."""
    from ..icl.cot_injector import FrozenOra
    pairs = cf.training_pairs(w.native.read(ROOT / "bank_index.json"))
    ora = FrozenOra(w.native.MODEL)
    try:
        inputs = {MODELS[0]: model_inputs(MODELS[0], ora)}
        net = ora.backend.engine
        adapters = {MODELS[0]: "default"}
        for name in MODELS[1:]:
            adapters[name] = name
            net.load_adapter(str(folder(name)), adapter_name=name, is_trainable=False)
            enc = w.RichLatentMemoryFormer(k_lat=32)
            enc.load_state_dict(torch.load(folder(name) / "rich_encoder.pt", map_location="cpu", weights_only=True))
            inputs[name] = enc.eval().requires_grad_(False).to("cuda:0"), mean_prefix(name).to("cuda:0")
        for n, record in enumerate(plan["train"]):
            seed = record["seed"]
            if all(todo(out, plan, "B", m, seed) is None for m in MODELS):
                continue
            win, fail = cf.checked_pair(pairs[n])
            require(win["seed"] == fail["seed"] == seed and win["final_success"], "Train alignment")
            w.native.log("B", seed, "precompute full win", len(win["turns"]))
            turns = w.precompute_episode_inputs(net, ora.backend.policy, win)
            for model in MODELS:
                path = todo(out, plan, "B", model, seed)
                if path is None:
                    continue
                start = monotonic()
                net.set_adapter(adapters[model], inference_mode=True)
                net.eval().requires_grad_(False)
                require(net.active_adapters == [adapters[model]], "Wrong active LoRA")
                emit(path, plan, "B", model, seed, part_b(model, plan, record, ora, *inputs[model], turns), start)
            del turns
    finally:
        ora.shutdown()


def run(args):
    require(args.n_train in (10, 25), "Use 10 or 25 complete Train pairs")
    plan = manifest(args.n_train)
    if args.check_only:
        for model in MODELS:
            mean_prefix(model)
        require(not torch.cuda.is_initialized(), "CPU preflight required")
        print(json.dumps(dict(dev=plan["dev"], means=MEANS, train=[x["seed"] for x in plan["train"]],
                              plan_sha256=sha(plan))))
        return
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "5", "Run only under run_card.py 5")
    out = args.out
    require(out.resolve().is_relative_to((ROOT / "scratch").resolve()) and out.resolve() != (ROOT / "scratch").resolve(),
            "Expected an isolated scratch directory")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / "manifest.json"
        if path.exists():
            require(plan == w.native.read(path), "Inputs changed since pre-registration")
        else:
            save(path, plan)
        w.native.log("plan", sha(plan), "Part", args.part)
        if args.part in ("A", "all"):
            torch.multiprocessing.spawn(worker_a, args=(out, plan), nprocs=3, join=True)
        if args.part in ("B", "all"):
            worker_b(out, plan)
        for part in ("A", "B"):
            if args.part in (part, "all"):
                for model in MODELS:
                    seeds = plan["dev"][model] if part == "A" else [r["seed"] for r in plan["train"]]
                    require(all(todo(out, plan, part, model, s) is None for s in seeds), "Missing output")
        w.native.log("complete", args.part, sha(plan))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("A", "B", "all"), default="all")
    parser.add_argument("--n-train", type=int, choices=(10, 25), default=10)
    parser.add_argument("--out", type=Path, default=ROOT / "scratch/injection_sensitivity_20261229")
    parser.add_argument("--check-only", action="store_true")
    run(parser.parse_args())
