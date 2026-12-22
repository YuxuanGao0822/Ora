"""Real-input prefix inventory and native HF cache replay, without sampling.

Missing images end a prefix. A separately rendered camera is admissible only
if its JPEG digest matches the camera actually sent to the frozen policy.
Text and action output IDs come from the archived run. They are consumed
one at a time, after reading the current frame's decision vector. A decision
never sees the upcoming action. Neither the LM head nor a station is invoked.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ora_features import (DEEP, LAYERS, P, REPO, REVISION, RT, finish, guard, load,
                          observation, prefill, room, sha256)

SIDES = ("top","left","right")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def frame_id(chunk):
    return f"{chunk:04d}-" + ("initial" if not chunk else "start")


def pick(choices, n):
    if len(choices) <= n:
        return choices
    if n == 1:
        return [choices[-1]]
    return [choices[round(i*(len(choices)-1)/(n-1))] for i in range(n)]


def episode(task, seed, subset, cap, per_seed):
    room()
    directory, = {Path(r["episode"]) for j,r in subset}
    assert directory.is_relative_to(DEEP/"attempts") and directory.resolve(strict=True)==directory
    summary = read(directory/"summary.json")
    opening = read(directory/"opening_input.json")
    assert opening["verified"] and not opening["privileged"] and not opening["prefill"]
    assert summary["arm"]=="base" and summary["seed"]==seed and summary["base_revision"]==REVISION
    assert not summary.get("prompt_updates")
    assert summary["task"] == dict(bar="reasoning_pnp_c_build_target_length",
                                   cube="reasoning_pnp_a_rotate_90")[task]
    actions, captures, texts = {}, {}, defaultdict(list)
    for entry in rows(directory/"episode_trace.jsonl"):
        if entry["turn_type"] == "action":
            k = entry["chunk_idx"]-1
            assert entry["frame_id"] == frame_id(k) and k not in actions
            actions[k] = entry
        if entry["turn_type"] == "capture" and entry["phase"] in ("initial","start"):
            k = entry["chunk_idx"]
            assert entry["frame_id"] == frame_id(k) and k not in captures
            captures[k] = entry
    assert len(actions)==summary["chunks"] and sorted(actions)==list(range(len(actions)))
    for text in rows(directory/"policy_text.jsonl"):
        assert text["generated"] and not text["chat"] and not text["privileged"]
        assert text["session_index"] == 0 and text["arm"]=="base" and text["seed"]==seed
        if text["kind"] != "done":
            texts[text["chunk"]].append(text)
    for j,r in subset:
        k = int(r["chunk"])
        assert r["state"] == captures[k]["state20"]
        assert [sha256(Path(p).read_bytes()) for p in r["images"]] == captures[k]["rgb_sha256"]
    # A different time can provide identical bytes. Lookup is component-wise,
    # never by appearance or time adjacency, and geometry always comes from k.
    known = {}
    for folder in (directory/"frames", P/"render"/task/str(seed)):
        if folder.exists():
            assert folder.resolve() == folder
            for p in folder.glob("*.jpg"):
                assert not p.is_symlink()
                known.setdefault(sha256(p.read_bytes()),str(p))
    for _, r in subset:
        known.update(zip(captures[r["chunk"]]["rgb_sha256"], r["images"], strict=True))
    prefix = []
    missing = None
    seq = 0
    for cap_row in rows(directory/"captures_public.jsonl"):
        k = int(cap_row["chunk"])
        if k not in actions:
            break
        assert len(prefix)==k and cap_row["state20"] == captures[k]["state20"]
        refs = cap_row["rgb_sha256"]
        assert refs == captures[k]["rgb_sha256"] and len(refs)==3
        absent = [side for side,h in zip(SIDES,refs) if h not in known]
        if absent:
            missing = dict(chunk=k, missing_sides=absent)
            break
        frames = [known[h] for h in refs]
        assert len(actions[k]["action_tokens"]) == 5
        for txt in texts[k]:
            assert txt["kind"] in ("text","truncated") and txt["observation_seq"] == seq
            assert txt["hf_turn"] == seq+1 and txt["rng_turn"] == seq
            seq += 1
        assert actions[k]["observation_seq"]==seq
        seq += 1
        prefix.append(dict(chunk=k, seed=seed, state=cap_row["state20"], images=frames, rgb_sha256=refs,
                           text=texts[k], action=actions[k]["action_tokens"]))
    usable = sorted((r["chunk"],j) for j,r in subset if 2<=r["chunk"]<len(prefix))
    selected = dict(pick([pair for pair in usable if pair[0] <= cap],per_seed))
    consumed = prefix[:max(selected,default=-1)+1]
    profile = dict(seed=seed, actions=len(actions), contiguous=len(prefix), first_gap=missing,
                   eligible_after_two_evictions=len(usable), selected_chunks=sorted(selected),
                   selected_indices=[selected[k] for k in sorted(selected)],
                   prefill_count=sum(1+len(row["text"]) for row in consumed),
                   text_tokens=sum(len(t["token_ids"]) for row in consumed for t in row["text"]))
    return profile, (consumed,opening,selected)


def inventory(args):
    manifest = P/"data"/f"{args.task}.jsonl"
    by_seed = defaultdict(list)
    raw = manifest.read_bytes()
    data = [json.loads(s) for s in raw.splitlines()]
    for i,r in enumerate(data):
        by_seed[r["seed"]].append((i,r))
    profiles, plans = [], []
    for seed, subset in sorted(by_seed.items()):
        profile, plan = episode(args.task, seed, subset, args.max_chunk, args.per_seed)
        profiles.append(profile)
        plans.append(plan)
        print("PREFIX",seed,profile["contiguous"],len(plan[-1]),profile["first_gap"],flush=True)
    info = dict(sha=args.sha, revision=REVISION, task=args.task, input_sha256=sha256(raw),
                per_seed=args.per_seed, max_chunk=args.max_chunk, prefix_profiles=profiles,
                count=sum(len(p[-1]) for p in plans), rows=len(data),
                required="strict archived JPEG SHA256 and native state20 at every prefix observation",
                target="n-1 immediately before the recorded action, >=2 prior action evictions",
                history="observed text and FSQ suffixes teacher-forced tokenwise, no new action selected",
                promptless="identical current tokens and pixels, fresh cache, zero position offset")
    out = P/f"history-inventory-{args.task}-{time.time_ns()}.json"
    with out.open("x") as f:
        print(json.dumps(info, allow_nan=False, indent=2),file=f)
    print("INVENTORY",out,info["count"],sum(x["text_tokens"] for x in profiles),flush=True)
    return info, plans


def consume(session, turn, token_ids, *, evict):
    import torch
    from replay import state_signature
    first = int(turn.position_ids.max()) + session.next_position + 1
    for i,token in enumerate(token_ids):
        if not i % 64:
            room()
        token_id = torch.tensor([[token]],device=session.device,dtype=torch.long)
        pos = torch.full((3,1,1),first+i,device=session.device,dtype=torch.long)
        output = session.engine.model(input_ids=token_id, position_ids=pos, past_key_values=session.cache,
                                      return_dict=True, use_cache=True)
        assert output.past_key_values is session.cache
    # All 8 full-attention layers must rewind. No recurrent state can be replaced or mutated.
    prior = state_signature(session,validate=True)
    session._commit(turn.input_ids.numel()+len(token_ids),first+len(token_ids),evict)
    assert prior == state_signature(session)
    session.turn += 1


def replay_prefix(plan, model, policy, cfg, arrays, samples):
    import numpy as np
    import torch
    from transformers.cache_utils import DynamicCache
    from hf_session import HFSession
    prefix, opening, selected = plan
    if not selected:
        return
    proto = policy.protocol
    seed = prefix[0]["seed"]
    session = HFSession(model,cfg,proto,None,(policy.terminal_id,policy.terminal_b_id),
                        f"history-{seed}",opening["effective_seed"])
    asyncio.run(session.open())
    try:
        for k,row in enumerate(prefix):
            room()
            assert k == row["chunk"]
            obs, rgb = observation(row, session.turn)
            for text in row["text"]:
                assert (session.turn,session.resident_tokens,session.next_position)==(
                    text["rng_turn"],text["resident_before"],text["position_before"])
                obs, _ = observation(row,session.turn)
                turn = policy.prepare_gpu(obs,opening["effective_prompt"] if session.turn==0 else None)
                if session.turn == 0:
                    assert opening["decoded_rgb_sha256"]==rgb
                    assert opening["input_ids"]==turn.input_ids.reshape(-1).tolist()
                    assert opening["image_grid_thw"]==turn.image_grid_thw.tolist()
                    pixels = turn.pixel_values.contiguous().view(torch.uint8).cpu().numpy()
                    assert opening["patches_sha256"]==sha256(pixels.tobytes())
                prefill(model,policy,turn,session.cache,session.next_position,last_only=True)
                tokens = text["token_ids"]
                assert tokens[0]==proto.think_token_id
                if text["kind"]=="text":
                    assert tokens[-1]==proto.stop_token_id
                    consumed = tokens+[cfg.newline_token_id]
                else:
                    consumed = tokens[:-1]
                consume(session,turn,consumed,evict=False)
                assert (session.resident_tokens,session.next_position)==(
                    text["resident_after_attempt"],text["position_after_attempt"])
            assert session.turn>0
            obs, _ = observation(row, session.turn)
            turn = policy.prepare_gpu(obs,None)
            values,_ = prefill(model,policy,turn,session.cache,session.next_position,last_only=True)
            if k in selected:
                j = selected[k]
                fresh = DynamicCache(config=model.config.get_text_config(decoder=True))
                blank,_ = prefill(model,policy,turn,fresh,0,last_only=True)
                for layer in LAYERS:
                    for key, source in (("history",values),("promptless",blank)):
                        vector = source[f"l{layer}_last"].half().cpu().numpy()
                        assert np.isfinite(vector).all()
                        arrays[f"l{layer}_{key}"][j] = vector
                samples.append(dict(row=j, seed=seed, chunk=k, prior_evictions=k, seq=session.turn,
                                    resident=session.resident_tokens, offset=session.next_position,
                                    n=turn.input_ids.numel(), decoded_sha256=rgb))
                del fresh,blank
            if k==len(prefix)-1:
                break
            action = row["action"]
            assert all(t in slot for t,slot in zip(action,proto.action_schedule,strict=True))
            consume(session,turn,action+[proto.stop_token_id,cfg.newline_token_id],evict=True)
            if k%20==0:
                print("HISTORY",seed,k,len(prefix),len(samples),flush=True)
    finally:
        asyncio.run(session.close())


def run(args, info, plans):
    import numpy as np
    import torch
    model, policy, cfg = load()
    try:
        os.chdir(P)
        dest = P/"features"/args.task
        dest.mkdir(parents=True,exist_ok=True)
        assert dest.resolve()==dest
        if (dest/"ora.json").exists():
            assert read(dest/"ora.json")["input_sha256"]==info["input_sha256"]
        tmp = dest/f"history-partial-{time.time_ns()}"
        tmp.mkdir()
        arrays, samples = {}, []
        for layer in LAYERS:
            for mode in ("history","promptless"):
                k = f"l{layer}_{mode}"
                assert not (dest/f"{k}.npy").exists()
                arrays[k] = np.lib.format.open_memmap(tmp/f"{k}.npy",mode="w+",dtype=np.float16,
                                                     shape=(info["rows"],policy.hidden_size))
                arrays[k][:] = np.nan
        with torch.inference_mode():
            for plan in plans:
                replay_prefix(plan,model,policy,cfg,arrays,samples)
        assert len(samples)==info["count"]==len({s["row"] for s in samples})
        info.update(samples=samples,missing="NaN rows indicate unavailable or unselected earlier observations")
        finish(tmp,arrays,dest,info,"history.json")
    finally:
        policy.encoder.close()
    print("HISTORY_DONE",len(info["samples"]),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    parser.add_argument("task",choices=("bar","cube"))
    parser.add_argument("--inventory",action="store_true")
    parser.add_argument("--max-chunk",type=int,default=180)
    parser.add_argument("--per-seed",type=int,default=20)
    args = parser.parse_args()
    assert __debug__ and sys.flags.isolated and os.geteuid() and Path.cwd()==RT
    assert REPO==P/"src" and P.resolve(strict=True)==P and args.max_chunk>=2 and args.per_seed>0
    if args.inventory:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==""
        git = ["git","--no-optional-locks","-C",REPO]
        assert subprocess.check_output([*git,"rev-parse","HEAD"],text=True).strip()==args.sha
        assert not subprocess.check_output([*git,"status","--porcelain"])
    else:
        guard(args.sha)
    info,plans = inventory(args)
    if not args.inventory and info["count"]>0:
        run(args,info,plans)
