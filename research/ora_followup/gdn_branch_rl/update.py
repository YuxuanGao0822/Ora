"""GPU 1 branch-only replay. Invoke under run_card.py 1 with -IBu update.py SHA REQUEST.

Each request supplies stage (gate/train), arm, iteration, window_turns, groups
of four absolute branch directories, absolute out, deadline (epoch seconds)
and previous (the preceding output directory for this arm, or null). Gate
requests may use extra groups for alignment only after backward_groups.
There is no optimizer step or adapter export during a gate test.
"""
from __future__ import annotations

import asyncio
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P = RT / "followup-08-gdn-branch-rl"
TASK = "ball_tray_balancing"
GIB = 1 << 30
OPTIONS = dict(lr=5e-6, weight_decay=.01, grad_clip=1., eps=.2, tis=2., beta=.02,
               std_floor=1e-6, head_block=1, arm="gdn_only", rank=16, alpha=32)
CHANNELS = ("think", "action", "done")
REPEAT_LIMIT = .92


def safe(path, exists=True):
    path = Path(path)
    assert path.is_absolute() and path.is_relative_to(P) and path.resolve(strict=exists) == path
    return path


def guard(deadline):
    if time.time() >= deadline or (P / "STOP").exists() or (P / "STOP_TRAINER").exists():
        raise TimeoutError("End of branch trainer budget or explicit stop")
    if shutil.disk_usage(P).free < 200 * GIB:
        raise RuntimeError("Disk reserve below 200 GiB")


def setup(sha):
    assert __debug__ and sys.flags.isolated and os.geteuid() and Path.cwd() == RT
    safe(REPO)
    assert Path(sys.prefix).resolve() == RT / "followup-05-rl-native/venv-native"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    lock = RT / "followup-01/job-1.lock"
    fd, = (int(f.name) for f in Path("/proc/self/fd").iterdir() if f.is_symlink() and f.readlink() == lock)
    assert os.get_inheritable(fd)
    with lock.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError("Missing GPU 1 job lock")
    git = ["git", "--no-optional-locks", "-C", REPO]
    assert subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == sha
    assert not subprocess.check_output([*git, "status", "--porcelain"])
    guard(math.inf)
    sys.path[:0] = [str(HERE), str(HERE.parent / "rl_native")]
    import canary_pool
    canary_pool.prepare(P)
    from canary_b import deterministic
    deterministic()


def load_episode(directory, behavior):
    path = safe(directory)
    hashes = json.loads(replay.checked(path / "shas.json"))
    summary = json.loads(replay.checked(path / "summary.json", hashes["summary.json"]))
    assert summary["task"] == TASK and 20 <= summary["seed"] <= 59
    assert summary.get("revision", replay.REVISION) == replay.REVISION
    assert summary.get("status", "complete") == "complete"
    assert not summary.get("guard") and not summary.get("adaptive")
    assert summary["adapter_sha256"] == behavior
    assert 0 <= summary["chunks"] <= 140 and type(summary["terminal_success"]) is bool
    reward = float(summary["reward"])
    assert (reward == 1. if summary["terminal_success"] else 0. <= reward <= .5)
    names = sorted(n for n in hashes if n.startswith("turn-") and n.endswith(".pt"))
    assert len(names) == summary["turns"] > 0 and set(names) == {f.name for f in path.glob("turn-*.pt")}
    assert all(Path(name).name == name for name in names)
    return dict(path=str(path), files=[(name, hashes[name]) for name in names], reward=reward,
                **{k: summary[k] for k in ("seed", "policy_seed", "snapshot", "snapshot_sha256",
                   "terminal_success", "turns", "chunks", "repeated_chunk_rate")})


def grouped(groups, behavior, train):
    assert groups and (not train or len(groups) == 4)
    assert len({str(Path(p)) for g in groups for p in g}) == 4 * len(groups)
    result = []
    for paths in groups:
        episodes = [load_episode(p, behavior) for p in paths]
        assert len(episodes) == len({e["policy_seed"] for e in episodes}) == 4
        assert len({(e["seed"], e["snapshot_sha256"]) for e in episodes}) == 1
        rewards = [e["reward"] for e in episodes]
        avg, std = statistics.mean(rewards), statistics.pstdev(rewards)
        for e in episodes:
            active = std >= OPTIONS["std_floor"]
            e.update(active=active, group_mean=avg, group_std=std,
                     advantage=(e["reward"] - avg)/std if active else 0.)
        result.append(episodes)
    if train:
        assert len({g[0]["seed"] for g in result}) == 4
    return result


def score(model, kernel, turn, hidden, deadline):
    values, entropies, decisions = [], [], []
    for i, record in enumerate(turn["steps"]):
        if not i % 128:
            guard(deadline)
        if record["mask"]:
            lp, entropy = canary_b.score(model, kernel, hidden[i], record)
            values.append(lp)
            entropies.append(entropy.detach())
            decisions.append(record)
    assert len(values) == sum(turn["policy_token_mask"]) > 0
    return decisions, torch.stack(values), torch.stack(entropies)


def token_terms(bins, records, lp, entropy, ref, advantage, initial):
    old = lp.new_tensor([r["lp"] for r in records])
    assert ref.shape == lp.shape == old.shape
    if not torch.isfinite(entropy).all() or not torch.isfinite(old).all():
        raise FloatingPointError("Nonfinite entropy or archived log probability")
    # Report missing samples separately. Never substitute the archived top-k
    # support or silently fit only the tokens which remained in support.
    if not torch.isfinite(lp).all() or not torch.isfinite(ref).all():
        bad = [(r["channel"], r["token"], p, q)
               for r, p, q in zip(records, torch.isfinite(lp).tolist(), torch.isfinite(ref).tolist(), strict=True)
               if not (p and q)]
        raise SupportLoss(bad)
    delta = lp - old
    dref = ref - lp
    if initial and not torch.equal(lp.detach(), ref):
        raise FloatingPointError("Initial adapter and disabled reference disagree")
    kl = torch.expm1(dref) - dref
    ratio = delta.exp()
    capped = ratio.clamp_max(OPTIONS["tis"])
    eps = OPTIONS["eps"]
    pg = -torch.minimum(capped * advantage, capped.clamp(1-eps, 1+eps) * advantage)
    loss = pg + OPTIONS["beta"] * kl
    with torch.no_grad():
        values = torch.stack([entropy, torch.expm1(delta) - delta, kl, delta.abs(), ratio,
                              (ratio > OPTIONS["tis"]).float(), ((ratio-1).abs() > eps).float(), pg], 1)
        if not torch.isfinite(values).all() or not torch.isfinite(loss).all():
            raise FloatingPointError("Nonfinite policy ratio, k3 or objective")
        for r, vals in zip(records, values.tolist(), strict=True):
            row = bins[r["channel"]]
            row["n"] += 1
            for key, value in zip(FIELDS, vals, strict=True):
                row[key] += value
    return loss.sum()


class SupportLoss(FloatingPointError):
    def __init__(self, bad):
        self.bad = bad
        super().__init__(f"Sampled tokens outside replay or reference support: {bad[:5]}")


FIELDS = ("mean_entropy", "rollout_k3", "kl_to_ref", "mean_abs_diff", "mean_is_ratio",
          "tis_frac", "clip_frac", "policy_loss")


def bins():
    return {k: Counter() for k in CHANNELS}


def stats(rows):
    total = Counter()
    # Counter addition discards negative entries, including signed PG losses.
    for channel in CHANNELS:
        total.update(rows[channel])
    def avg(row):
        n = row["n"]
        return dict(token_count=n, sampled_missing=0,
                    **{k: row[k] / n if n else None for k in FIELDS})
    return dict(**avg(total), channels={k: avg(v) for k, v in rows.items()})


def diagnostics(episodes, rows):
    repeats = [e["repeated_chunk_rate"] for e in episodes if e["repeated_chunk_rate"] is not None]
    return dict(**stats(rows), turns=sum(e["turns"] for e in episodes), chunks=sum(e["chunks"] for e in episodes),
                mean_reward=statistics.mean(e["reward"] for e in episodes),
                binary_success=statistics.mean(float(e["terminal_success"]) for e in episodes),
                repeated_chunk_rate=statistics.mean(repeats) if repeats else None)


class Trainer:
    def __init__(self, sha):
        global torch, replay, canary_b, windows, dist, policy_io, ct
        setup(sha)
        import torch
        import replay
        import canary_b
        import windows
        import distribution as dist
        import canary_train as ct
        import policy as policy_io
        import adapters
        assert Path(policy_io.__file__).resolve() == HERE / "policy.py"
        assert Path(replay.__file__).resolve() == HERE.parent / "rl_native/replay.py"
        self.sha = sha
        self.model, self.policy, self.cfg = adapters.load_model("gdn_only")
        self.named = {k:v for k,v in self.model.named_parameters() if v.requires_grad}
        assert len(self.named) == 240 and sum(v.numel() for v in self.named.values()) == 14180352
        assert all(".linear_attn." in k and ".lora_" in k and v.dtype == torch.float32
                   for k,v in self.named.items())
        self.initial = self.export()
        self.kernel = dist.Kernel(self.policy.protocol, self.policy.terminal_b_id,
                                  self.policy.newline_token_id, self.policy.terminal_id)

    def close(self):
        self.policy.encoder.close()

    def export(self):
        return {k:p.detach().cpu().contiguous() for k,p in self.named.items()}

    def load(self, req):
        opt = torch.optim.AdamW(list(self.named.values()), lr=OPTIONS["lr"], weight_decay=OPTIONS["weight_decay"])
        behavior = None
        consecutive = dict(kl_to_ref=0, repeated_chunk_rate=0)
        state = self.initial
        if req.get("previous") is not None:
            prev = safe(req["previous"])
            info = json.loads(replay.checked(prev / "metrics.json"))
            assert info["stage"] == req["stage"] == "train" and info["arm"] == req["arm"]
            assert not info["should_stop"] and info["iteration"] + 1 == req["iteration"]
            assert info["options"] == OPTIONS and info["window_turns"] == req["window_turns"]
            behavior = info["adapter_sha256"]
            state = replay.load_turn(prev / "adapter.pt", behavior)
            opt.load_state_dict(replay.load_turn(prev / "optimizer.pt", info["optimizer_sha256"]))
            consecutive = dict(info["consecutive"])
            if req.get("resumed_pair"):
                # One completed optimizer step per arm. Re-evaluate only this
                # streak using the newly requested threshold. Keep KL intact.
                assert req["iteration"] == 2 and info["iteration"] == 1
                assert prev == P/"study1"/(req["arm"]+"-01")
                assert info["optimizer_step"] and info["repeated_chunk_rate"] is not None
                consecutive["repeated_chunk_rate"] = int(info["repeated_chunk_rate"] > REPEAT_LIMIT)
            else:
                assert info["repeat_limit"] == REPEAT_LIMIT
        else:
            assert req["iteration"] == (1 if req["stage"] == "train" else 0)
        assert state.keys() == self.named.keys()
        with torch.no_grad():
            for k, p in self.named.items():
                assert state[k].shape == p.shape and state[k].dtype == p.dtype and torch.isfinite(state[k]).all()
                p.copy_(state[k])
        opt.zero_grad(set_to_none=True)
        return opt, behavior, consecutive

    def forward(self, cursor, t, backward):
        # Keep every pre-checkpoint cursor immutable. The gradient of the
        # multiplicative decay remains in the graph within a BPTT window.
        branch = windows._fork(cursor)
        policy_io.scale_gdn(branch, t["gdn_scale"])
        pos = replay.validate_turn(t, branch, self.policy, self.kernel)
        hidden, after = windows._step(self.model, branch, t, pos, checkpoint=backward)
        return after, hidden

    def episode(self, ep, backward, weight, initial):
        from hf_session import HFSession
        p = self.policy
        s = HFSession(self.model, self.cfg, p.protocol, None, (p.terminal_id, p.terminal_b_id),
                      "branch-replay", ep["policy_seed"])
        asyncio.run(s.open())
        try:
            snap = safe(ep["snapshot"])
            assert ct.digest(snap) == ep["snapshot_sha256"]
            with torch.no_grad():
                meta = policy_io.restore(s, snap)
                assert meta["seed"] == ep["seed"]
            assert s.turn > 0
            ep["prefix_turns"] = s.turn
            self.current.update(stage="load_turns", prefix_turns=s.turn)
            turns = []
            for j, (name, digest) in enumerate(ep.pop("files")):
                guard(self.deadline)
                t = replay.load_turn(Path(ep["path"]) / name, digest)
                assert t["seed"] == ep["seed"] and t["policy_seed"] == ep["policy_seed"]
                assert t["turn"] == s.turn + j + 1
                assert 0 <= t["gdn_scale"] <= 1 and (self.arm != "A" or t["gdn_scale"] == 1.)
                t["canary_mode"] = "whole"
                turns.append(t)
            assert sum(t["kind"] == "action" for t in turns) == ep["chunks"]
            ep["scales"] = [[t["turn"], t["gdn_scale"]] for t in turns if t["gdn_scale"] != 1.]
            count = sum(sum(t["policy_token_mask"]) for t in turns)
            assert count > 0
            start = time.monotonic()
            self.current.update(stage="reference")
            ref = []
            with self.model.disable_adapter(), torch.no_grad():
                cursor = windows._fork(s)
                for t in turns:
                    self.current.update(turn=t["turn"])
                    guard(self.deadline)
                    cursor, hidden = self.forward(cursor, t, False)
                    ref.append(score(self.model, self.kernel, t, hidden, self.deadline)[1])
                    del hidden
                del cursor
            assert all(p.requires_grad for p in self.named.values())
            ep["reference_s"] = time.monotonic() - start
            self.current.update(stage="policy")
            rows = bins()
            cursor = windows._fork(s)
            n_back = 0
            start = time.monotonic()
            with torch.set_grad_enabled(backward):
                for j in range(0, len(turns), self.window):
                    objective = 0.
                    for k in range(j, min(j+self.window, len(turns))):
                        guard(self.deadline)
                        t = turns[k]
                        self.current.update(turn=t["turn"])
                        cursor, hidden = self.forward(cursor, t, backward)
                        recs, lp, ent = score(self.model, self.kernel, t, hidden, self.deadline)
                        term = token_terms(rows, recs, lp, ent, ref[k], ep["advantage"], initial)
                        objective = objective + term * (weight / count)
                        del term, hidden, lp, ent
                    if backward:
                        self.current.update(stage="backward")
                        guard(self.deadline)
                        objective.backward()
                        n_back += 1
                        self.current.update(stage="policy")
                    cursor = windows._fork(cursor, detach=True)
                    del objective
            ep.update(**stats(rows), joint_backward_calls=n_back, policy_s=time.monotonic()-start)
            assert ep["token_count"] == count
            return rows
        finally:
            asyncio.run(s.close())

    def run(self, request):
        self.arm, self.window = request["arm"], request["window_turns"]
        self.deadline = min(float(request["deadline"]), float(os.environ.get("PROBE_DEADLINE","inf")))
        assert self.arm in ("A", "B") and self.window in (2,4)
        assert 0 < self.deadline-time.time() <= 19800
        assert request["stage"] in ("gate", "train") and 0 <= request["iteration"] <= 12
        out = safe(request["out"], exists=False)
        guard(self.deadline)
        out.mkdir(parents=True)
        self.current = dict(stage="setup")
        self.stepped = False
        try:
            with patch.object(replay, "ROOT", P), patch.object(dist, "audit_turn", ct.audit_v2):
                return self.update(request, out)
        except Exception as exc:
            error = dict(sha=self.sha, gate_pass=False, error_type=type(exc).__name__,
                         error=str(exc)[:500], current=self.current, optimizer_step=self.stepped)
            if isinstance(exc, SupportLoss):
                error.update(sampled_missing=sum(not x[2] for x in exc.bad),
                             reference_missing=sum(not x[3] for x in exc.bad),
                             first_failing_turn=exc.bad, counts_scope="first failing turn only")
            if shutil.disk_usage(P).free >= 200 * GIB:
                ct.atomic(out/"error.json", error)
            raise

    def update(self, req, out):
        start = time.monotonic()
        train = req["stage"] == "train"
        opt, behavior, consecutive = self.load(req)
        groups = grouped(req["groups"], behavior, train)
        n_back = req.get("backward_groups", len(groups))
        assert 1 <= n_back <= len(groups) and (not train or n_back == 4)
        active = sum(int(e["active"]) for g in groups[:n_back] for e in g)
        rows, details = bins(), []
        for i, group in enumerate(groups):
            local = bins()
            begin = time.monotonic()
            self.current = dict(group=i, stage="group")
            with canary_b.monitor() as mem:
                for j, ep in enumerate(group):
                    self.current = dict(group=i, branch=j, seed=ep["seed"], policy_seed=ep["policy_seed"])
                    guard(self.deadline)
                    t0 = time.monotonic()
                    backward = i < n_back and ep["active"]
                    part = self.episode(ep, backward, 1./active if backward else 0., behavior is None)
                    ep["elapsed_s"] = time.monotonic()-t0
                    for c, v in part.items():
                        local[c].update(v)
                        rows[c].update(v)
                    print("BRANCH", req["iteration"], i, j, ep["seed"], ep["turns"],
                          ep["joint_backward_calls"], round(ep["elapsed_s"], 2), flush=True)
                norm = self.norm()
            entry = dict(index=i, seed=group[0]["seed"], episodes=group, grad_norm=norm,
                         cumulative_grad_norm=True, backward=bool(i < n_back and group[0]["active"]),
                         elapsed_s=time.monotonic()-begin, **mem, **diagnostics(group, local))
            details.append(entry)
            ct.atomic(out/f"group-{i:02d}.json", entry)
        all_eps = [e for g in groups for e in g]
        result = dict(stage=req["stage"], arm=self.arm, iteration=req["iteration"], sha=self.sha,
                      revision=replay.REVISION, options=OPTIONS, window_turns=self.window,
                      groups=details, active_episodes=active, grad_norm=self.norm(),
                      behavior_sha256=behavior, optimizer_step=False, adapter=None, adapter_sha256=None,
                      **diagnostics(all_eps, rows))
        for k in ("peak_allocated_gib", "peak_reserved_gib", "peak_gpu_gib"):
            result[k] = max(g[k] for g in details)
        timed = [g for g in details if g["backward"]]
        projection = 4 * statistics.mean(g["elapsed_s"] for g in timed) if timed else None
        result.update(projected_16_s=projection, projection_scope="4 x active G4 replay + joint backward",
                      zero_var_group_frac=1-active/(4*n_back))
        tests = {c: v["token_count"] > 0 and v["rollout_k3"] < .01 and v["sampled_missing"] == 0
                 for c, v in result["channels"].items()}
        tests.update(backward=bool(timed and result["grad_norm"] > 0),
                     memory=result["peak_gpu_gib"] < 55, timing=projection is not None and projection <= 720,
                     decay_replayed=any(e["scales"] for e in all_eps))
        reasons = []
        if train:
            result["repeat_limit"] = REPEAT_LIMIT
            for key, limit in (("kl_to_ref", .3), ("repeated_chunk_rate", REPEAT_LIMIT)):
                consecutive[key] = consecutive[key]+1 if (result[key] or 0.) > limit else 0
                if consecutive[key] >= 2:
                    reasons.append(key)
            guard(self.deadline)
            self.current = dict(stage="optimizer")
            if active and not reasons:
                torch.nn.utils.clip_grad_norm_(list(self.named.values()), OPTIONS["grad_clip"], error_if_nonfinite=True)
                opt.step()
                self.stepped = result["optimizer_step"] = True
                if not torch.stack([p.isfinite().all() for p in self.named.values()]).all():
                    raise FloatingPointError("Nonfinite adapter after AdamW")
            if not reasons:
                guard(self.deadline)
                ct.atomic(out/"adapter.pt", self.export(), tensor=True)
                ct.atomic(out/"optimizer.pt", opt.state_dict(), tensor=True)
                result.update(adapter=str(out/"adapter.pt"), adapter_sha256=ct.digest(out/"adapter.pt"),
                              optimizer_sha256=ct.digest(out/"optimizer.pt"))
        result.update(gate_pass=None if train else all(tests.values()), tests=tests, consecutive=consecutive,
                      stop_reasons=reasons, should_stop=bool(reasons), elapsed_s=time.monotonic()-start)
        opt.zero_grad(set_to_none=True)
        ct.atomic(out/"metrics.json", result)
        print("BRANCH_UPDATE", req["stage"], self.arm, req["iteration"], result["elapsed_s"],
              projection, result["gate_pass"], reasons, flush=True)
        return result

    def norm(self):
        values = [torch.linalg.vector_norm(p.grad) for p in self.named.values() if p.grad is not None]
        if not values:
            return 0.
        assert len(values) == len(self.named)
        n = float(torch.linalg.vector_norm(torch.stack(values)))
        if not math.isfinite(n):
            raise FloatingPointError("Nonfinite joint gradient")
        return n


if __name__ == "__main__":
    req = json.loads(safe(sys.argv[2]).read_bytes())
    guard(float(req["deadline"]))
    trainer = Trainer(sys.argv[1])
    try:
        trainer.run(req)
    finally:
        trainer.close()
