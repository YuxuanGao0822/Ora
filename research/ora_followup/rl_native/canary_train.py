"""Step C. Single resident trainer, strict sequential rounds, no simulator imports.

From ora-runtime, under run_card.py 1, invoke the private venv Python with
-IBu, the absolute script path, expected commit, and absolute run directory.
Only lightweight adapter tensors are serialized. STOP / STOP_TRAINER and the
shared absolute deadline remain active during reads, replay and optimization.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapters import check, load_model, P, REPO
if __name__ == "__main__":
    check(sys.argv[1])
    from canary_b import deterministic
    deterministic()

import torch
import replay
from canary_b import score
from distribution import audit_turn as _prior_audit
from windows import train_windows

CHANNELS = replay.CHANNELS
DECODE = dict(text_temperature=.6, text_top_k=20, action_temperature=.5, action_top_k=0)
ROUTE = dict(temperature=.5, top_k=0, sampled=True)
OPTIONS = dict(lr=1.e-6, weight_decay=.01, grad_clip=1., beta=.04,
               ppo_clip=.2, max_is_ratio=2., window_turns=2, head_block=1)


class _LegalSupport:
    """Present an uncapped category as k >= |legal| to the original auditor."""
    def __init__(self, kernel):
        self.kernel = kernel

    def __getattr__(self, name):
        return getattr(self.kernel, name)

    def _rule(self, kind):
        return (.6, 20) if kind == "text" else (.5, 10**9)


def audit_v2(kernel, records, n_input, force, kind):
    """Recompute masks and verify the complete legal support of each route/action."""
    view = []
    for r in records:
        if r["kind"] in ("route", "action"):
            assert r["top_k"] == 0 and r["temperature"] == .5
            view.append(dict(r, top_k=10**9))
        else:
            view.append(r)
    return _prior_audit(_LegalSupport(kernel), view, n_input, force, kind)


def atomic(path, data, tensor=False):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.writing")
    with tmp.open("xb") as f:
        if tensor:
            torch.save(data, f)
        else:
            f.write((json.dumps(data, allow_nan=False, indent=2) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    # Same-directory link publishes a complete file, refusing to overwrite.
    os.link(tmp, path)
    tmp.unlink()


class Stop(RuntimeError):
    pass


def training_split():
    raw = replay.checked(P/"evidence/split.json")
    split = json.loads(raw)
    source = REPO/"ora/sim/abc/tasks/reasoning_pnp/group_d/task_061_knapsack.py"
    assert digest(source) == split["source_sha256"]
    assert split["overlap"] == split["unordered_overlap"] == 0
    rows, ordered, bags = {}, set(), {"train": set(), "eval": set()}
    assert len(split["entries"]) == 120
    for i, entry in enumerate(split["entries"]):
        name = "eval" if i < 20 else "train"
        assert entry["seed"] == i and entry["set"] == name
        weights, scores, capacity = tuple(entry["weights"]), tuple(entry["scores"]), int(entry["capacity"])
        ordered.add((weights, scores, capacity))
        row = tuple(sorted(zip(weights, scores, strict=True))), capacity
        bags[name].add(row)
        if name == "train":
            rows[i] = row
    assert len(ordered) == 120 and bags["train"].isdisjoint(bags["eval"])
    return rows, hashlib.sha256(raw).hexdigest()


class Run:
    def __init__(self, sha, path):
        assert path.is_absolute() and path.resolve(strict=True) == path and path.is_relative_to(P) and path != P
        self.sha, self.path = sha, path
        cfg = json.loads(replay.checked(path / "config.json"))
        self.mode, self.deadline = cfg["mode"], float(cfg["deadline"])
        assert self.mode in ("split", "whole") and math.isfinite(self.deadline)
        assert self.deadline - time.time() <= 12600
        self.current = dict(stage="prepare", iteration=0)
        self.updates = 0
        self.behavior = (None, None)
        self.consecutive = dict(kl_to_ref=0, repeated_chunk_rate=0, mean_reward=0)
        self.check()
        self.train, self.split_digest = training_split()
        self.seeds = cfg["train_seeds"]
        assert cfg["sha"] == sha and len(set(self.seeds)) == len(self.seeds) == 32
        assert set(self.seeds).issubset(self.train)

    def check(self):
        if shutil.disk_usage(P).free < 200 << 30:
            raise RuntimeError("Less than 200 GiB available")
        if (self.path / "STOP").exists() or (self.path / "STOP_TRAINER").exists():
            raise Stop("stop flag")
        if time.time() >= self.deadline - 30:
            raise Stop("deadline reserve")

    def track(self, **row):
        with (self.path / "trainer_progress.jsonl").open("a") as f:
            print(json.dumps({**self.current, **row, "time":time.time()},
                             allow_nan=False, separators=(",", ":")), file=f)

    def wait(self, it):
        self.current = dict(stage="waiting", iteration=it)
        request = self.path / f"train-{it:02d}.json"
        while True:
            self.check()
            if request.is_file():
                return json.loads(replay.checked(request))["groups"]
            time.sleep(.5)

    def episode_info(self, path):
        self.check()
        assert path.is_absolute() and path.resolve(strict=True) == path and path.is_relative_to(self.path)
        raw = replay.checked(path/"shas.json")
        hashes = json.loads(raw)
        s = json.loads(replay.checked(path/"summary.json", hashes["summary.json"]))
        assert s["sha"] == self.sha and s["revision"] == replay.REVISION and s["task"] == replay.TASK
        assert s["status"] == "complete" and 20 <= s["seed"] <= 119
        assert s["sampling"] == DECODE and s["route"] == ROUTE and not s["guard"] and not s["adaptive"]
        assert s["max_chunks"] == 300 and s["chunks"] <= 300 and s["turns"] > 0
        assert type(s["terminal_success"]) is bool and s["success"] == s["terminal_success"]
        result = json.loads(replay.checked(path/"result.json", hashes["result.json"]))
        assert all(result[k] == s[k] for k in ("task", "seed", "policy_seed", "success", "chunks"))
        loaded = result["adapter_load"]
        assert (loaded["adapter"], loaded["digest"]) == self.behavior
        assert loaded["enabled"] == (self.behavior[0] is not None)
        expected, capacity = self.train[s["seed"]]
        pairs = re.findall(r"weight (\d+), score (\d+)", result["prompt"])
        assert tuple(sorted((int(x), int(y)) for x, y in pairs)) == expected
        assert f"capacity is {capacity}." in result["prompt"]
        names = [f"turn-{i:04d}.pt" for i in range(1, s["turns"]+1)]
        assert set(names) == {p.name for p in path.glob("turn-*.pt")}
        assert set(names) == {k for k in hashes if k.startswith("turn-") and k.endswith(".pt")}
        return s, names, hashes, hashlib.sha256(raw).hexdigest()

    @contextlib.contextmanager
    def v2(self):
        # Process-local scope. No changes to the v1 rollout/audit law or its files.
        import distribution
        original = replay.load_turn

        def load(path, expected):
            self.check()
            t = original(path, expected)
            t["canary_mode"] = self.mode
            return t

        with patch.object(distribution, "audit_turn", audit_v2), \
                patch.object(replay, "load_turn", load), \
                patch.object(replay, "episode_info", self.episode_info):
            yield

    def groups(self, specs, it):
        assert len(specs) == 4 and all(len(x) == 4 for x in specs)
        seeds, paths, episodes = set(), set(), []
        for j, group in enumerate(specs):
            items = []
            for value in group:
                path = Path(value)
                assert path not in paths
                paths.add(path)
                s, _, _, digest = self.episode_info(path)
                assert s["seed"] == self.seeds[(it - 1)*4 + j]
                count = sum(s["channels"][c]["token_count"] for c in CHANNELS)
                assert count > 0
                items.append(dict(path=str(path), digest=digest, seed=s["seed"], policy_seed=s["policy_seed"],
                                  counts={c:s["channels"][c]["token_count"] for c in CHANNELS},
                                  n=count, repeated_chunk_rate=s["repeated_chunk_rate"],
                                  reward=int(s["terminal_success"]), turns=s["turns"]))
            assert len({e["seed"] for e in items}) == 1 and len({e["policy_seed"] for e in items}) == 4
            seeds.add(items[0]["seed"])
            rewards = [e["reward"] for e in items]
            avg, std = statistics.mean(rewards), statistics.pstdev(rewards)
            episodes.extend(dict(e, group=j, group_mean=avg, group_std=std,
                                 active=bool(std), advantage=(e["reward"]-avg)/std if std else 0.)
                            for e in items)
        assert len(seeds) == 4 and len(episodes) == 16
        return episodes


def zero_bins():
    return {c: dict(n=0, entropy=0., k3=0., ratio=0., clipped=0., tis=0., abs_diff=0.,
                    max_abs_diff=0., max_ref_diff=0.) for c in CHANNELS}


def summarize(bins, norms):
    out = {}
    for c, row in bins.items():
        n = row["n"]
        out[c] = dict(token_count=n, grad_norm=norms[c], mean_entropy=row["entropy"]/n if n else None,
                      kl_to_ref=row["k3"]/n if n else None, mean_is_ratio=row["ratio"]/n if n else None,
                      clip_frac=row["clipped"]/n if n else None, tis_frac=row["tis"]/n if n else None,
                      mean_abs_diff=row["abs_diff"]/n if n else None, max_abs_diff=row["max_abs_diff"] if n else None,
                      max_ref_diff=row["max_ref_diff"] if n else None)
    return out


def diagnostics(bins, c, n, entropy, kl, rho, delta, ref_diff):
    x = bins[c]
    x["n"] += n
    x["entropy"] += float(entropy.sum())
    x["k3"] += float(kl.sum())
    x["ratio"] += float(rho.sum())
    x["clipped"] += int(((rho < .8) | (rho > 1.2)).sum())
    x["tis"] += int((rho > 2.).sum())
    x["abs_diff"] += float(delta.abs().sum())
    x["max_abs_diff"] = max(x["max_abs_diff"], float(delta.abs().max()))
    x["max_ref_diff"] = max(x["max_ref_diff"], float(ref_diff.abs().max()))


def decision_scores(run, model, turn, hidden, kernel):
    entries = []
    run.current.update(turn=turn["turn"])
    for i, rec in enumerate(turn["steps"]):
        if i % 128 == 0:
            run.check()
        if rec["mask"]:
            lp, ent = score(model, kernel, hidden[i], rec)
            entries.append((i, rec, lp, ent.detach()))
    assert len(entries) == sum(turn["policy_token_mask"]) > 0
    lp = torch.stack([v[2] for v in entries])
    entropy = torch.stack([v[3] for v in entries])
    good = torch.isfinite(lp.detach()) & torch.isfinite(entropy)
    if not good.all():
        j = int((~good).nonzero()[0, 0])
        i, r = entries[j][:2]
        run.current.update(step=i, token=r["token"], channel=r["channel"], kind=r["kind"],
                           old_lp=r["lp"], invalid_count=int((~good).sum()))
        raise FloatingPointError("Replay token out of support or nonfinite score")
    return [e[1] for e in entries], lp, entropy


def reference(run, model, policy, cfg, ep):
    run.current.update(stage="reference")
    ref = []
    with model.disable_adapter(), torch.no_grad():
        for t, hidden, kernel, _ in replay.iter_replay(model, policy, cfg, Path(ep["path"])):
            _, lp, _ = decision_scores(run, model, t, hidden, kernel)
            ref.append(lp)
    assert sum(p.requires_grad for p in model.parameters()) == 304
    assert len(ref) == ep["turns"] and sum(v.numel() for v in ref) == ep["n"]
    return ref


class Loss:
    def __init__(self, run, model, ep, ref, active_count):
        self.run, self.model, self.ep, self.ref = run, model, ep, ref
        self.local = zero_bins()
        self.weight = 1. / (ep["n"] * active_count) if ep["active"] else 0.
        self.pg_loss = self.total = 0.

    def __call__(self, turn, hidden, kernel):
        records, lp, entropy = decision_scores(self.run, self.model, turn, hidden, kernel)
        old = lp.new_tensor([r["lp"] for r in records])
        delta = lp - old
        ref_diff = self.ref[turn["turn"]-1] - lp
        assert ref_diff.shape == lp.shape == old.shape
        kl = torch.expm1(ref_diff) - ref_diff
        if self.run.updates == 0 and (kl.detach() != 0).any():
            self.run.current.update(max_initial_k3=float(kl.detach().max()),
                                    max_initial_ref_diff=float(ref_diff.detach().abs().max()))
            raise FloatingPointError("Nonzero initial k3 for the isomorphic reference")
        rho = delta.exp()
        tis = rho.clamp_max(OPTIONS["max_is_ratio"])
        adv = self.ep["advantage"]
        eps = OPTIONS["ppo_clip"]
        pg = -torch.minimum(tis * adv, tis.clamp(1-eps, 1+eps) * adv)
        combined = (pg + OPTIONS["beta"] * kl) * self.weight
        if not torch.isfinite(combined.detach() + rho.detach() + kl.detach()).all():
            raise FloatingPointError("Nonfinite PPO ratio, KL or loss")
        self.pg_loss += float(pg.detach().sum()) * self.weight
        self.total += float(combined.detach().sum())
        result = {}
        for c in CHANNELS:
            ids = [i for i,r in enumerate(records) if r["channel"] == c]
            if not ids:
                continue
            idx = torch.tensor(ids, device=lp.device)
            result[c] = combined.index_select(0, idx).sum()
            with torch.no_grad():
                vals = [v.index_select(0, idx) for v in (entropy, kl, rho, delta, ref_diff)]
                diagnostics(self.local, c, len(ids), *vals)
        return result


def add_gradients(run, window, parameters, accum):
    # At most one reverse traversal per observed channel. The directly summed
    # gradient is the one used for clipping and AdamW. No second full backward.
    losses = list(window.channels.items())
    assert 1 <= len(losses) <= 3
    for i, (ch, term) in enumerate(losses):
        run.check()
        run.current.update(channel=ch)
        grads = torch.autograd.grad(term, parameters, retain_graph=(i+1 < len(losses)))
        norms = torch.stack([torch.linalg.vector_norm(g) for g in grads])
        if not torch.isfinite(norms).all():
            raise FloatingPointError(f"Nonfinite gradient in {ch}")
        for target, g in zip(accum[ch], grads, strict=True):
            target.add_(g.detach())
        del grads
    del run.current["channel"]
    if window.first_turn == 1 or window.last_turn % 40 == 0:
        run.track(through_turn=window.last_turn, backward_channels=[ch for ch, _ in losses],
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def grad_norms(accum):
    norms = {c: float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(v) for v in arr])))
             for c, arr in accum.items()}
    assert all(math.isfinite(v) for v in norms.values())
    return norms


def iteration(run, it, groups, model, policy, cfg, named, optimizer):
    wall_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    run.current.update(stage="group_check")
    episodes = run.groups(groups, it)
    included = sum(ep["active"] for ep in episodes)
    parameters = list(named.values())
    optimizer.zero_grad(set_to_none=True)
    accum = {k: [torch.zeros_like(p) for p in parameters] for k in CHANNELS}
    bins = zero_bins()
    for seq, ep in enumerate(episodes, 1):
        run.check()
        run.current = dict(iteration=it, sequence=seq, seed=ep["seed"], policy_seed=ep["policy_seed"])
        start = time.monotonic()
        ref = reference(run, model, policy, cfg, ep)
        ep["reference_s"] = time.monotonic()-start
        obj = Loss(run, model, ep, ref, included)
        run.current.update(stage="policy")
        norms = dict.fromkeys(CHANNELS, 0.)
        if ep["active"]:
            local = {k: [torch.zeros_like(p) for p in parameters] for k in CHANNELS}
            with contextlib.closing(train_windows(model, policy, cfg, Path(ep["path"]), obj,
                                    window_turns=OPTIONS["window_turns"], checkpoint=True)) as stream:
                for window in stream:
                    run.current.update(stage="backward")
                    add_gradients(run, window, parameters, local)
                    run.current.update(stage="policy")
                    del window
            norms = grad_norms(local)
            for c in CHANNELS:
                for a, g in zip(accum[c], local[c], strict=True):
                    a.add_(g)
            del local
        else:
            with torch.no_grad():
                for t, hidden, kernel, _ in replay.iter_replay(model, policy, cfg, Path(ep["path"])):
                    obj(t, hidden, kernel)
                    del hidden
        assert all(obj.local[c]["n"] == ep["counts"][c] for c in CHANNELS)
        for c, row in obj.local.items():
            for field, val in row.items():
                prev = bins[c][field]
                bins[c][field] = max(prev, val) if field.startswith("max_") else prev+val
        ep["channels"] = summarize(obj.local, norms)
        ep.update(policy_loss=obj.pg_loss, total_loss=obj.total, wall_s=time.monotonic()-start,
                  mean_is_ratio=sum(r["ratio"] for r in obj.local.values()) / ep["n"],
                  clip_frac=sum(r["clipped"] for r in obj.local.values()) / ep["n"],
                  kl_to_ref=sum(r["k3"] for r in obj.local.values()) / ep["n"],
                  zero_var_group_frac=1.-included/16, mean_reward=statistics.mean(e["reward"] for e in episodes))
        run.track(episode=ep)
        print("EPISODE_DONE", it, seq, ep["seed"], ep["reward"], ep["active"], ep["wall_s"], flush=True)
        del obj, ref
    run.check()
    run.current = dict(stage="optimizer", iteration=it)
    norms = grad_norms(accum)
    n = sum(row["n"] for row in bins.values())
    assert n == sum(ep["n"] for ep in episodes)
    token_average = lambda field: sum(row[field] for row in bins.values()) / n
    repeats = [ep["repeated_chunk_rate"] for ep in episodes if ep["repeated_chunk_rate"] is not None]
    out = dict(iteration=it, sha=run.sha, updates_before=run.updates, active_episodes=included,
               behavior_adapter=run.behavior[0], behavior_sha256=run.behavior[1],
               mean_reward=statistics.mean(ep["reward"] for ep in episodes),
               repeated_chunk_rate=statistics.mean(repeats) if repeats else None,
               zero_var_group_frac=1.-included/16, policy_loss=sum(ep["policy_loss"] for ep in episodes),
               total_loss=sum(ep["total_loss"] for ep in episodes), token_count=n,
               channels=summarize(bins, norms), kl_to_ref=token_average("k3"),
               mean_is_ratio=token_average("ratio"), clip_frac=token_average("clipped"),
               tis_frac=token_average("tis"), mean_abs_diff=token_average("abs_diff"),
               sampled_missing=0, options=OPTIONS, episodes=episodes, mode=run.mode,
               normalization="population std, within-episode token mean, mean over nonflat groups",
               diagnostics="all 16 trajectories, token-weighted, pre-update. Episode loss and pre-clip "
                           "gradients are contributions to the batch objective, including normalization.",
               grad_norm=0., optimizer_step=False)
    if included:
        for i, p in enumerate(parameters):
            p.grad = sum(accum[c][i] for c in CHANNELS)
        norm = torch.nn.utils.clip_grad_norm_(parameters, OPTIONS["grad_clip"], error_if_nonfinite=True)
        out["grad_norm"] = float(norm)
        run.check()
        optimizer.step()
        if not torch.stack([p.isfinite().all() for p in parameters]).all():
            raise FloatingPointError("Nonfinite adapter after optimizer step")
        run.updates += 1
        out["optimizer_step"] = True
    optimizer.zero_grad(set_to_none=True)
    run.check()
    run.current.update(stage="save")
    path = run.path / f"adapter-{it:02d}.pt"
    atomic(path, {k:p.detach().cpu().contiguous() for k,p in named.items()}, tensor=True)
    for key, condition in (("kl_to_ref", out["kl_to_ref"] > .5), ("mean_reward", out["mean_reward"] == 0),
                           ("repeated_chunk_rate", (out["repeated_chunk_rate"] or 0.) > .5)):
        run.consecutive[key] = run.consecutive[key]+1 if condition else 0
    reasons = [k for k, count in run.consecutive.items() if count >= 2]
    out.update(should_stop=bool(reasons), stop_reasons=reasons, consecutive=dict(run.consecutive),
               updates=run.updates, adapter=str(path), adapter_sha256=digest(path),
               adapter_bytes=path.stat().st_size, elapsed_s=time.monotonic()-wall_start,
               peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
               peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    run.behavior = path.name, out["adapter_sha256"]
    atomic(run.path / f"trained-{it:02d}.json", out)
    print("TRAINED", it, included, out["kl_to_ref"], out["mean_reward"], reasons, flush=True)
    return out


def main(sha, directory):
    os.umask(0o077)
    run = Run(sha, Path(directory))
    status = "waiting"
    try:
        model, policy, cfg = load_model("all_lm")
        try:
            os.chdir(run.path)
            named = {k:p for k,p in model.named_parameters() if p.requires_grad}
            assert len(named) == 304 and all(p.dtype == torch.float32 and ".lora_" in pkey
                                             for pkey,p in named.items())
            optimizer = torch.optim.AdamW(list(named.values()), lr=OPTIONS["lr"],
                                          weight_decay=OPTIONS["weight_decay"])
            run.check()
            atomic(run.path/"trainer_ready.json", dict(sha=sha, pid=os.getpid(), mode=run.mode,
                   split_sha256=run.split_digest, trainable=sum(p.numel() for p in named.values()), options=OPTIONS))
            print("TRAINER_READY", run.path, flush=True)
            with run.v2():
                for it in range(1, 9):
                    out = iteration(run, it, run.wait(it), model, policy, cfg, named, optimizer)
                    if out["should_stop"]:
                        # Wait for the controller's orderly handoff. Never take a new batch.
                        while True:
                            run.check()
                            time.sleep(.5)
            status = "complete"
        finally:
            policy.encoder.close()
    except Stop as exc:
        status = str(exc)
    except Exception as exc:
        status = "error"
        atomic(run.path/"trainer_error.json", dict(**run.current, error_type=type(exc).__name__,
               error=str(exc)[:600], sha=sha, updates=run.updates, time=time.time()))
        raise
    finally:
        atomic(run.path/"trainer_exit.json", dict(status=status, updates=run.updates,
               time=time.time(), last=run.current))
        print("TRAINER_EXIT", status, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
