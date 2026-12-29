"""Six fixed v1 epoch-1 Dev retries per suite. Native Python --check-only or --gpu 5/6.

Default covers 2205 and 2200. --suite v1_mean_cohort adds the remaining
Relevant wins over Mean (2201, 2204) and a joint failure (2202).

The policy is never driven by swapped logits. At the first different choice,
intervene on private copies, holding the prefix of emitted tokens, observation,
guard, legal support and positions fixed. This identifies local sensitivity at
that choice, not a causal decomposition of the terminal success difference.
"""
from __future__ import annotations

import argparse
import asyncio
from copy import copy, deepcopy
import fcntl
import hashlib
import json
from multiprocessing.connection import Connection, Pipe
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np

from . import specificity_stress_test as st
from .cfg_probe import PairedDecode

arena, native, require = st.arena, st.native, st.require
MODULE = "research.lifelong_memory.wave4_mem.causal_divergence_probe"
SHA = "ee915dbe68b033716a9c5d3e2c091c21689fb4da"
SOURCE = st.ROOT / SHA / st.MODEL
FP = "3b26c0a5e9614170322762451b62fabf8b346240c65bf6927cb4171d07d614d2"
MEAN = "a68fe91872ac8e4ca2a88a39a661d074672d315dbcf079bf522d0edf0cf46928"
PLAN = {2205: ("Relevant", "Mean", "Rand-1", "Rand-3"), 2200: ("Relevant", "Rand-1")}
SUITES = {
    "default": PLAN,
    "v1_mean_cohort": {seed: ("Relevant", "Mean") for seed in (2201, 2204, 2202)},
}
ROOT = arena.ROOT / "causal_divergence"
TAG = "attempt2_divergence"  # neutral tag, one explicit latent prefill


def checked_plan(checks):
    """Both workers follow the declared order even if JSON keys were sorted."""
    plan = SUITES.get(checks.get("suite", "default"))
    require(plan is not None and checks.get("plan") == {str(s): list(a) for s, a in plan.items()},
            "Unknown suite or changed replay plan")
    return plan


def output_dir(sha, suite):
    base = ROOT / sha / st.MODEL
    return base if suite == "default" else base / suite


def check_history(actual, expected):
    for key in ("final_success", "first_action_tokens", "opening_think", "total_chunks"):
        require(actual[key] == expected[key], f"Historical drift: {key}")
    for key in ("closes", "arm_path_m"):
        require(actual["motion"][key] == expected["motion"][key], f"Historical drift: {key}")


def token_diff(a, b):
    for i, (x, y) in enumerate(zip(a["turns"], b["turns"])):
        for j, (l, r) in enumerate(zip(x["ids"], y["ids"])):
            if l != r:
                return dict(chunk=a["chunk"], turn_in_chunk=i, index=j, left=l, right=r,
                            left_kind=x["kind"], right_kind=y["kind"])
        require(x["ids"] == y["ids"] and x["kind"] == y["kind"], "Unmatched turn boundary")
    require(len(a["turns"]) == len(b["turns"]), "Unmatched turn count")
    return None


def compare_chunks(left, right):
    """Commands are five waypoints relative to one anchor, not five FSQ IDs in time order."""
    require(len(left) == len(right) > 0, "Unequal rollout lengths")
    token = fsq = physical = None
    checked = 0
    for i, (a, b) in enumerate(zip(left, right, strict=True), 1):
        require(a["chunk"] == b["chunk"] == i, "Missing chunk")
        if physical is None:
            require(a["images"] == b["images"] and len(a["images"]) == 3, "Camera drift")
            u, v = (np.asarray(z["state"], dtype="<f8") for z in (a, b))
            require(u.shape == v.shape == (20,) and np.isfinite(u).all()
                    and u.tobytes() == v.tobytes(), "Proprioception drift")
            checked = i
        if token is None:
            token = token_diff(a, b)
        if fsq is None:
            require(len(a["fsq"]) == len(b["fsq"]) == 5, "Missing FSQ")
            for j, (x, y) in enumerate(zip(a["fsq"], b["fsq"]), 1):
                if x != y:
                    fsq = dict(chunk=i, slot=j, left=x, right=y)
                    break
        if physical is None:
            delta = np.asarray(b["actions"]) - np.asarray(a["actions"])
            if np.any(delta):
                physical = dict(chunk=i, first_row=int(np.nonzero(delta)[0][0])+1,
                                other_minus_relevant=delta.tolist(),
                                peak_xyz_m=np.linalg.norm(delta.reshape(-1, 2, 10)[:, :, :3], axis=-1).max(0).tolist(),
                                peak_abs_grip=np.abs(delta.reshape(-1, 2, 10)[:, :, 9]).max(0).tolist())
    return dict(first_token=token, first_fsq=fsq, first_physical=physical,
                bitwise_equal_inputs_through=checked, max_abs_diff=0.0)


def layers(a, b):
    from transformers.cache_utils import DynamicLayer, LinearAttentionLayer

    require(len(a.layers) == len(b.layers) == 32, "Expected 32 layers")
    n, lengths = 0, set()
    for x, y in zip(a.layers, b.layers, strict=True):
        require(type(x) is type(y), "Cache layout mismatch")
        if type(x) is LinearAttentionLayer:
            require(x.has_previous_state == y.has_previous_state == {0: True}, "Uninitialized GDN")
            yield x, y, "gdn"
            n += 1
        else:
            require(type(x) is DynamicLayer, "Unexpected cache type")
            lengths.update((x.get_seq_length(), y.get_seq_length()))
            yield x, y, "kv"
    require(n == 24 and len(lengths) == 1 and min(lengths) > 0, "Expected 24 GDN + 8 aligned KV")


def mix_cache(gdn_cache, kv_cache):
    """No aliasing, including mutable state dictionaries and per-layer flags."""
    cache = copy(gdn_cache)
    cache.layers = [deepcopy(x if kind == "gdn" else y) for x, y, kind in layers(gdn_cache, kv_cache)]
    return cache


def state_metrics(relevant_cache, other_cache):
    import torch

    rows = []
    for i, (x, y, kind) in enumerate(layers(relevant_cache, other_cache)):
        row = dict(layer=i, kind=kind)
        for key in (("keys", "values") if kind == "kv" else ("conv_states", "recurrent_states")):
            u, v = getattr(x, key), getattr(y, key)
            if kind == "gdn":
                u, v = u[0], v[0]
            require(u.shape == v.shape, "Misaligned tensors")
            u, v = u.detach().double().flatten(), v.detach().double().flatten()
            a, b, dist, dot = torch.stack([u.norm(), v.norm(), (u-v).norm(), u @ v]).tolist()
            row[key] = dict(relevant_norm=a, other_norm=b, l2=dist,
                            relative_l2=dist/a if a else None,
                            relative_norm_delta=(b-a)/a if a else None,
                            cosine=dot/(a*b) if a*b else None)
        rows.append(row)
    return rows


def replay(hf, a, b, calls):
    """No eviction before the first divergent sample within a chunk.

    Earlier turns of this same chunk can only be retained reasoning. Inputs
    already contain absolute M-RoPE positions. Bypass all live session hooks.
    """
    from research.ora_sim.hf_session import HFSession

    temp = copy(hf)
    temp.cache = mix_cache(a, b)
    temp._kv = [layer for layer in temp.cache.layers if hasattr(layer, "keys")]
    logits = None
    for ids, pos, media in calls:
        logits = HFSession._forward(temp, ids, pos, **media)
    return temp.cache, logits


def intervene(hf, caches, calls, observed, sample, ids, rule, kwargs):
    """Replay at the chunk boundary and immediately before the deciding forward."""
    import torch

    def factorial(pair, inputs):
        cells = {}
        for i, j in ((0, 0), (1, 1), (0, 1), (1, 0)):
            _, logits = replay(hf, pair[i], pair[j], inputs)
            if i == j:
                require(torch.equal(logits, observed[i]), "Native logit replay drift")
            chosen, hit = sample(logits, ids, rule, **kwargs)
            scores = logits[list(tokens)].float().tolist()
            key = ("Relevant", "Other")
            cells[f"GDN_{key[i]}__KV_{key[j]}"] = dict(chosen=chosen, fired=hit,
                relevant_logit=scores[0], other_logit=scores[1], margin=scores[0]-scores[1])
        return cells

    picks = [sample(logits, ids, rule, **kwargs) for logits in observed]
    tokens = [choice[0] for choice in picks]
    before = [replay(hf, c, c, calls[:-1])[0] for c in caches] if len(calls) > 1 else caches
    return dict(relevant_token=tokens[0], other_token=tokens[1], guard=kwargs["guard"],
                guard_hits=[x[1] for x in picks], rule=list(rule), index=len(ids),
                n_forwards=len(calls), last_input_length=calls[-1][0].numel(),
                pre_chunk=state_metrics(*caches), pre_forward=state_metrics(*before),
                chunk_swap=factorial(caches, calls), single_step_swap=factorial(before, calls[-1:]),
                native_logits_exact=True)


class ForkProbe(PairedDecode):
    """Live comparator plus a Relevant shadow only while their histories agree."""

    def __init__(self, live, relevant):
        super().__init__(live, relevant, 0, contrast="rand")
        self.prefill = state_metrics(relevant.cache, live.cache)
        self.event = None
        self.calls = []
        self.snap = None

    def begin(self, chunk):
        if self.event is None:
            self.chunk, self.turn0 = chunk, self.mem.turn
            self.calls.clear()
            self.snap = [mix_cache(x.cache, x.cache) for x in (self.shadow, self.mem)]

    def _forward(self, ids, positions, **media):
        if self.event is not None:
            return self.forward(ids, positions, **media)
        self.calls.append((ids, positions, media))
        return super()._forward(ids, positions, **media)

    def _commit(self, consumed, next_position, evict):
        if self.event is not None:
            return self.commit(consumed, next_position, evict)
        super()._commit(consumed, next_position, evict)

    def _sample(self, logits, ids, rule, *, chat, guard):
        kw = dict(chat=chat, guard=guard)
        result = self.sample(logits, ids, rule, **kw)
        if self.event is None:
            require(tuple(rule) == (0., 1, 0., 1) and not chat, "Unexpected decode")
            shadow_pick = self.sample(self.shadow_logits, ids, rule, **kw)
            if shadow_pick != result:
                self.event = dict(chunk=self.chunk, turn_in_chunk=self.mem.turn-self.turn0,
                                  resident_tokens=self.mem.resident_tokens, next_position=self.mem.next_position,
                                  **intervene(self.mem, self.snap, self.calls, (self.shadow_logits, logits),
                                              self.sample, ids, rule, kw))
                native.log("first decision difference", self.chunk, len(ids), shadow_pick, result)
                self.snap = self.shadow_logits = None
                self.calls.clear()
        return result


class TracePolicy(st.mp.MeanPrefixPolicy):
    def __init__(self, ora, z, reference):
        super().__init__(ora, z)
        self.reference = reference
        self.shadow = self.probe = None
        self.chunks = []

    async def start(self, prompt, seed):
        from .wave4_1_1 import prefill_latent_memory
        opened = await super().start(prompt, seed)
        if self.reference is not None:
            self.shadow = await self.backend.open_session(self.stream.context)
            await self.shadow._open()
            info = prefill_latent_memory(self.backend.engine, self.backend.policy,
                                         self.shadow.session, self.reference, with_grad=False)
            require(info == self.info, "Shadow geometry")
            self.probe = ForkProbe(self.stream.session, self.shadow.session)
        return opened

    async def relay(self, text, frame):
        raise ValueError("Unexpected prompt change on sweep")

    async def step(self, images, state):
        hf = self.stream.session
        i, offset = len(self.chunks)+1, len(hf.trace)
        if self.probe and self.probe.event is None:
            self.probe.begin(i)
            with self.probe.attached():
                answer = await self.ora.step(images, state)
        else:
            answer = await self.ora.step(images, state)
        turns = []
        for tr in hf.trace[offset:]:
            turn = dict(kind=tr["kind"], ids=list(tr["ids"]), fired=bool(tr["fired"]))
            if tr["kind"] != "action":
                turn["text"] = self.backend.policy.tokenizer.decode(tr["ids"], skip_special_tokens=False)
            turns.append(turn)
        require(len(answer["token_ids"]) == 5 and turns[-1]["ids"] == answer["token_ids"]
                and np.shape(answer["actions"]) == (5, 20), "Unexpected FSQ/command geometry")
        self.chunks.append(dict(chunk=i, state=state, images=[hashlib.sha256(x).hexdigest() for x in images],
                                fsq=answer["token_ids"], actions=answer["actions"], turns=turns))
        if i == 1 or i % 64 == 0:
            native.log("chunk", i, "FSQ", answer["token_ids"])
        return answer

    async def close_episode(self):
        if self.probe:
            self.probe.calls.clear()
            self.probe.snap = None
        ended = await self.ora.close_episode()
        if self.shadow is not None:
            self.ora.stream = self.shadow
            await self.ora.close_episode()
            self.shadow = None
        return ended


def pack_path(seed):
    return arena.result_path(st.MODEL, "dev", seed).parent / "attempt1_fails" / f"seed-{seed}.pt"


def get_pack(seed, first):
    import torch
    path = pack_path(seed)
    require(path == Path(first["fail_pack_path"]), "Wrong failed attempt")
    pack = torch.load(path, map_location="cpu", weights_only=False)
    require((pack["task_id"], pack["seed"], pack["final_success"]) == (arena.TASK, seed, False)
            and set(pack["obs_by_chunk"]) == set(range(1, 161)), "Wrong pack/window")
    frame = pack["obs_by_chunk"][1]
    require(frame["state"] == first["initial_state"] and
            [hashlib.sha256(x).hexdigest() for x in frame["images"]] == first["initial_image_sha256"],
            "Pack reset drift")
    return pack


def expected(seed, arm, row, manifest):
    if arm in st.NEW:
        return st.read_result(SOURCE, seed, arm, row["attempt1"], manifest, FP)
    return st.baseline_attempts(row)[arm]


def preflight(suite="default"):
    import torch

    plan = SUITES[suite]
    rows, hashes = st.controls()
    manifest = st.read_manifest(SOURCE, FP)
    require(hashes == manifest["arena_sha256"] and manifest["mean"]["bf16_sha256"] ==
            st.digest(SOURCE / "mean.bf16") == MEAN, "Changed frozen controls")
    for f, sha in manifest["checkpoint_sha256"].items():
        require(st.digest(st.checkpoint() / f) == sha, f"Changed {f}")
    packs = {}
    for seed, arms in plan.items():
        row = rows[seed]
        get_pack(seed, row["attempt1"])
        packs[str(seed)] = st.digest(pack_path(seed))
        for arm in arms:
            ref = expected(seed, arm, row, manifest)
            require(ref["total_chunks"] == 768 and ref["mem_info"] == st.mp.PREFIX_INFO, "Incomplete control")
            if suite == "v1_mean_cohort":
                require(ref["final_success"] == (arm == "Relevant" and seed in (2201, 2204)),
                        "Changed historical cohort")
            if arm.startswith("Rand-"):
                st.load_rich(manifest["random_sources"][str(seed)][arm])
    require(not torch.cuda.is_initialized(), "CPU checks only")
    return dict(model=st.MODEL, split="dev", stress_sha=SHA, manifest_sha256=FP, mean_sha256=MEAN,
                suite=suite, plan=plan, pack_sha256=packs, checkpoint_sha256=manifest["checkpoint_sha256"])


async def policy(fd, out):
    import torch
    from peft import PeftModel
    from ..icl.cot_injector import FrozenOra
    from .wave4_1_1 import RichLatentMemoryFormer, extract_rich_experience

    manifest = st.read_manifest(SOURCE, FP)
    checks = native.read(out / "preflight.json")
    plan = checked_plan(checks)
    folder = st.checkpoint()
    with Connection(fd) as wire:
        ora = FrozenOra(native.MODEL)
        try:
            engine = PeftModel.from_pretrained(ora.backend.engine, str(folder), is_trainable=False).eval()
            ora.backend.engine = engine
            embed = engine.get_base_model().get_input_embeddings()
            device = embed.weight.device
            enc = RichLatentMemoryFormer(k_lat=32).to(device).eval().requires_grad_(False)
            enc.load_state_dict(torch.load(folder / "rich_encoder.pt", map_location=device, weights_only=True))
            data = bytearray((SOURCE / "mean.bf16").read_bytes())
            require(hashlib.sha256(data).hexdigest() == MEAN, "Mean drift")
            mean = torch.frombuffer(data, dtype=torch.bfloat16).reshape(1, 32, 4096).to(device)
            references = {}
            wire.send(FP)
            while msg := arena.infra.receive(wire, arena.HARD_TIMEOUT):
                spec = msg["spec"]
                seed, arm = spec["seed"], spec["condition"]
                require(arm in plan.get(seed, ()) and spec["split"] == "dev" and msg["attempt_tag"] == TAG,
                        "Unexpected request")
                with torch.no_grad():
                    if seed not in references:
                        require(st.digest(pack_path(seed)) == checks["pack_sha256"][str(seed)], "Pack drift")
                        row = native.read(arena.result_path(st.MODEL, "dev", seed))
                        pack = get_pack(seed, row["attempt1"])
                        rich = extract_rich_experience(engine, ora.backend.policy, pack)
                        references[seed] = enc(rich, embed)
                        del pack, rich
                    ref = references[seed]
                    z = ref if arm == "Relevant" else mean if arm == "Mean" else enc(
                        st.load_rich(manifest["random_sources"][str(seed)][arm]), embed)
                wrapped = TracePolicy(ora, z, None if arm == "Relevant" else ref)
                await arena.interact_arena(wrapped, None, arena.ARENA_MODELS[st.MODEL], [], wire, msg)
                fork = wrapped.probe
                wire.send(dict(spec=spec, mem_info=wrapped.info, chunks=wrapped.chunks,
                               latent_sha256=hashlib.sha256(z.bfloat16().contiguous().view(torch.uint8)
                                                           .cpu().numpy().tobytes()).hexdigest(),
                               prefill=fork.prefill if fork else None, decision=fork.event if fork else None))
                del wrapped, fork
        finally:
            ora.shutdown()


class CompletionTap:
    """Read completed metrics only after the trial. Never block the simulator lookahead."""
    def __init__(self, station):
        self.inner, self.pending = station, []

    def __getattr__(self, key):
        return getattr(self.inner, key)

    def submit(self, *args, **kwargs):
        job = self.inner.submit(*args, **kwargs)
        self.pending.append(job.done)
        return job

    def attach(self, chunks):
        for row, future in zip(chunks, self.pending, strict=True):
            fields = future.result()
            row["progress"] = {k: v for k, v in fields.items() if k.startswith("num_") or
                               k in ("success", "ever_success", "ever_failed", "reward", "staged_reward",
                                     "max_scraps_in_bin_so_far", "tools_grasped")}
            require("num_scraps_in_bin" in row["progress"], "Missing sweep telemetry")
        self.pending.clear()


def station(out):
    source = st.read_manifest(SOURCE, FP)
    checks = native.read(out / "preflight.json")
    plan = checked_plan(checks)
    parent, child = Pipe()
    proc = subprocess.Popen([str(native.NATIVE), "-Bu", "-m", MODULE, "_policy", str(child.fileno()),
                             str(out)], pass_fds=(child.fileno(),))
    child.close()
    signal.signal(signal.SIGALRM, st.timeout_attempt)
    world = None
    try:
        require(arena.infra.receive(parent, 1800) == FP, "Wrong policy")
        world = arena.ArenaStation()
        world.station = CompletionTap(world.station)
        require(world.suite.budget(arena.TASK) == 768, "Not the Arena budget")
        summary = {}
        for seed, arms in plan.items():
            path = arena.result_path(st.MODEL, "dev", seed)
            require(st.digest(path) == source["arena_sha256"][str(seed)], "Changed control")
            row = native.read(path)
            first = dict(row["attempt1"], fail_pack_path=None)
            for arm in arms:
                spec = dict(task_id=arena.TASK, model_name=st.MODEL, seed=seed, split="dev",
                            decoding="deterministic", condition=arm, sha=checks["sha"])
                target = out / f"seed-{seed}-{arm}.json"
                native.log("start", st.MODEL, seed, arm)
                signal.alarm(arena.EPISODE_TIMEOUT)
                try:
                    retry = world._run_one_attempt(parent, spec, TAG, first)
                    record = arena.infra.receive(parent, 180)
                finally:
                    signal.alarm(0)
                require(record["spec"] == spec and retry["mem_info"] is None, "Wire mismatch")
                retry["mem_info"] = record["mem_info"]
                record.update(retry=retry, manifest_sha256=FP, history_verified=False)
                chunks = record["chunks"]
                world.station.attach(chunks)
                native.write(target, record)
                st.check_attempt(retry, first, True)
                require(len(chunks) == 768, "Short rollout")
                check_history(retry, expected(seed, arm, row, source))
                if arm == "Relevant":
                    reference = chunks
                else:
                    diff = compare_chunks(reference, chunks)
                    event, token = record["decision"], diff["first_token"]
                    if event and event["relevant_token"] != event["other_token"]:
                        require(token is not None and all(token[k] == event[k] for k in
                                ("chunk", "turn_in_chunk", "index")) and
                                (token["left"], token["right"]) == (event["relevant_token"], event["other_token"]),
                                "Independent closed-loop decision mismatch")
                    else:
                        require(event or token is None, "Missing swap")
                    record["comparison"] = diff
                record["history_verified"] = True
                native.write(target, record)
                summary[target.name] = dict(success=retry["final_success"], sha256=st.digest(target),
                                            comparison=record.get("comparison"))
                native.log("done", seed, arm, "history matched", retry["final_success"])
        parent.send(None)
        native.write(out / "summary.json", summary)
    finally:
        if world:
            world.station.close()
        parent.close()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait()
    require(proc.returncode == 0, "Policy failure")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(SUITES), default="default")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gpu", type=int, choices=[5, 6])
    mode.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    info = preflight(args.suite)
    info["sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=native.REPO, text=True).strip()
    native.log(json.dumps(info))
    if args.check_only:
        return
    out = output_dir(info["sha"], args.suite)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not any(out.glob("seed-*.json")), "Refusing to overwrite a rollout")
        native.write(out / "preflight.json", info)
        env = dict(os.environ, ABC_SIM_CACHE_DIR=str(out / "cache"), ABC_PREFETCH="0", ABC_MJB_CACHE="0")
        env.pop("CUDA_VISIBLE_DEVICES", None)
        (out / "cache").mkdir(exist_ok=True)
        subprocess.run(["python3", "-u", "followup-01/run_card.py", str(args.gpu), str(native.STATION),
                        "-Bu", "-m", MODULE, "_station", str(out)], env=env, cwd=native.R, check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_policy"]:
        asyncio.run(policy(int(sys.argv[2]), Path(sys.argv[3])))
    elif sys.argv[1:2] == ["_station"]:
        station(Path(sys.argv[2]))
    else:
        main()
