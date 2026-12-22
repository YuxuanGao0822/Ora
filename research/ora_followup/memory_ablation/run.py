"""GPU 1 only. Native teacher forcing and within-snapshot hybrid-cache interventions."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from anchors import P,Q,of,plans,history

START=time.monotonic()
LAYERS=(8,16,28)


def log(*args):
    print(time.strftime("%F %T"),round(time.monotonic()-START,1),*args,flush=True)


def consume(s,turn,ids,evict,spawn=False):
    from replay import state_signature
    start,pos=positions(turn,s.next_position)
    assert start==s.next_position
    n=turn.input_ids.numel()+len(ids)
    seq=torch.tensor(ids,device=s.device,dtype=torch.long)
    ends=torch.arange(pos,pos+len(ids),device=s.device,dtype=torch.long)[:,None,None,None].expand(-1,3,1,1).contiguous()
    for j in range(len(ids)):
        if j%48==0:
            of.room()
        out=s.engine.model(input_ids=seq[j:j+1].view(1,1),position_ids=ends[j],
                           past_key_values=s.cache,return_dict=True,use_cache=True)
        assert out.past_key_values is s.cache
    end=pos+len(ids)
    if hasattr(s,"_monotone"):
        assert not evict and s._monotone[-1][2]==start
        s._monotone.append((start,pos,end,n))
    child=None
    if spawn:
        assert evict and len(ids)==7
        # Keep the actual final four action *turns*, not suffix tokens alone.
        # The earliest turn has exactly the native history up to its commit.
        child=private_session(s,s.resident_tokens+n,end)
        child._monotone.append((start,pos,end,n))
        child._actions=1
    prior=state_signature(s,validate=True)
    s._commit(n,end,evict)
    assert prior==state_signature(s)
    s.turn+=1
    return child


def play(model,policy,s,turn,ids):
    of.prefill(model,policy,turn,s.cache,s.next_position,last_only=True)
    consume(s,turn,ids,False)


def probe(model,policy,turn,cache,pos,task):
    tail={}
    def tap(module,inputs,output):
        tail["final_last"]=output[0,-1].clone()
    h=model.model.language_model.norm.register_forward_hook(tap)
    try:
        rec,shape=of.prefill(model,policy,turn,cache,pos)
    finally:
        h.remove()
    assert shape==[(14,19)]*3
    del rec["vit"],rec["vit_global"]
    frozen=route.capture(model,policy,{**rec,**tail}) if task=="bar" else {}
    return rec,frozen


def collect(model,policy,s,span,turn,slide,task,entry,arrays,dir_,n,i,logfile):
    of.room()
    snap=Snapshot(model,s,span)
    key={k:entry[k] for k in ("seed","chunk","row")}
    matrix=dict(**key,history_pos=snap.pos,history_kv=snap.res,span=span,arms={})
    def retain(arm,cache,offset,resident):
        rec,dist=probe(model,policy,turn,cache,offset,task)
        length(cache,resident+turn.input_ids.numel())
        if task=="bar":
            print(json.dumps(dict(**key,arm=arm,route=dist),allow_nan=False),file=logfile)
        of.store_row(arrays,{arm+"_"+k:v for k,v in rec.items()},i,n,dir_)
        matrix["arms"][arm]=[resident,offset]
    for arm in (("A2","A3","A4","A5","A5p","A6") if task=="bar" else ("A2","A3","A4","A5")):
        if arm=="A6":
            m=slide._monotone
            times=min(entry["chunk"],4)
            assert slide.turn==s.turn and slide._actions==times
            assert all(a<b<c for a,b,c,_ in m) and all(x[2]==y[0] for x,y in zip(m,m[1:]))
            assert m[-1][2]==slide.next_position==positions(turn,slide.next_position)[0]
            assert slide.resident_tokens==snap.res+times*(turn.input_ids.numel()+7)
            assert slide.next_position==snap.pos+times*(positions(turn,0)[1]+7)
            matrix.update(retained_actions=times,window_positions=m)
        with snap.intervene(arm,slide) as (cache,offset,res):
            retain(arm,cache,offset,res)
        del cache
    snap.verify()
    matrix.update(snap.checks)
    # Only the factual branch is allowed to flow into the next recorded turn.
    retain("A1",s.cache,s.next_position,s.resident_tokens)
    return matrix


def observe(row,seq,task):
    # In the bar inventory the extra reconstructed images are under Q. The
    # legacy observer checks resolved paths and per-camera SHA before decode.
    of.P=Q if task=="bar" else P
    try:
        return of.observation(row,seq)
    finally:
        of.P=P


def replay(model,policy,cfg,task,plan,chosen,output,arrays,samples,logfile,checks):
    from hf_session import HFSession
    seed,prefix,opening,selected=plan
    log("BEGIN",seed,len(prefix),len(samples))
    proto=policy.protocol
    s=HFSession(model,cfg,proto,None,(policy.terminal_id,policy.terminal_b_id),
                f"hybrid-{seed}",opening["effective_seed"])
    asyncio.run(s.open())
    slides={}
    ahead={k-min(4,k):k for k in selected} if task=="bar" else {}
    assert task!="bar" or min(selected)>=4
    span=None
    try:
        for k,row in enumerate(prefix):
            of.room()
            assert row["chunk"]==k
            for t in row["text"]:
                assert (s.turn,s.resident_tokens,s.next_position)==(
                    t["rng_turn"],t["resident_before"],t["position_before"])
                obs,rgb=observe(row,s.turn,task)
                turn=policy.prepare_gpu(obs,opening["effective_prompt"] if not s.turn else None)
                if s.turn==0:
                    assert opening["decoded_rgb_sha256"]==rgb
                    assert opening["input_ids"]==turn.input_ids.flatten().tolist()
                    assert opening["patches_sha256"]==of.sha256(turn.pixel_values.contiguous().view(torch.uint8).cpu().numpy().tobytes())
                    if task=="bar":
                        span=prompt_span(policy,opening,turn)
                        log("PROMPT",seed,span)
                ids=t["token_ids"]
                assert ids[0]==proto.think_token_id
                if t["kind"]=="text":
                    assert ids[-1]==proto.stop_token_id
                    ids=ids+[cfg.newline_token_id]
                else:
                    assert t["kind"]=="truncated"
                    ids=ids[:-1]
                play(model,policy,s,turn,ids)
                for slide in slides.values():
                    play(model,policy,slide,turn,ids)
                assert (s.resident_tokens,s.next_position)==(t["resident_after_attempt"],t["position_after_attempt"])
            assert s.turn>0
            obs,rgb=observe(row,s.turn,task)
            turn=policy.prepare_gpu(obs,None)
            if k in selected:
                j=selected[k]
                entry=chosen[j]
                if task=="bar":
                    assert [entry[x] for x in ("seq","resident","offset","n","decoded_sha256")]==[
                        s.turn,s.resident_tokens,s.next_position,turn.input_ids.numel(),rgb]
                sample=dict(seed=seed,chunk=k,row=j,seq=s.turn,resident=s.resident_tokens,offset=s.next_position,
                            n=turn.input_ids.numel(),decoded_sha256=rgb)
                d=collect(model,policy,s,span,turn,slides.pop(k,None),task,sample,arrays,output,
                          len(chosen),len(samples),logfile)
                samples.append(sample)
                print(json.dumps(d,allow_nan=False),file=checks,flush=True)
                logfile.flush()
                if len(samples)%5==0 or len(samples)==1:
                    log("ANCHOR",seed,k,len(samples),torch.cuda.max_memory_allocated()/2**30)
            else:
                of.prefill(model,policy,turn,s.cache,s.next_position,last_only=True)
            if k==len(prefix)-1:
                break
            ids=row["action"]
            assert all(x in slot for x,slot in zip(ids,proto.action_schedule,strict=True))
            ids=ids+[proto.stop_token_id,cfg.newline_token_id]
            for slide in slides.values():
                play(model,policy,slide,turn,ids)
                slide._actions+=1
            new=consume(s,turn,ids,True,k in ahead)
            if new is not None:
                slides[ahead[k]]=new
                del new
            if k%40==0:
                log("REPLAY",seed,k,len(prefix),len(samples))
        assert not slides
    finally:
        asyncio.run(s.close())
    log("END",seed,len(samples))


def run(sha,task):
    of.P=P
    of.guard(sha)
    episodes,chosen=plans(task)
    model,policy,cfg=of.load()
    try:
        os.chdir(P)
        dest=P/"features"/task
        assert not dest.exists() and dest.resolve()==dest
        out=dest.with_name(task+"-"+str(time.time_ns()))
        out.mkdir()
        log("OUTPUT",out)
        arrays,samples={},[]
        with torch.inference_mode(), (out/"routes.jsonl").open("x") as lf,(out/"checks.jsonl").open("x") as checks:
            for plan in episodes:
                replay(model,policy,cfg,task,plan,chosen,out,arrays,samples,lf,checks)
        assert len(samples)==len(chosen) and len(arrays)==(42 if task=="bar" else 30)
        assert [(r["seed"],r["chunk"],r["row"]) for r in samples]==[
            (r["seed"],r["chunk"],r["row"]) for r in chosen.values()]
        for a in arrays.values():
            of.room()
            a.flush()
        info=dict(sha=sha,samples=samples,task=task,revision=of.REVISION,
                  peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,elapsed=time.monotonic()-START)
        with (out/"index.json").open("x") as f:
            print(json.dumps(info,allow_nan=False),file=f)
        assert not dest.exists()
        out.rename(dest)
        log("COMPLETE",task,len(samples),info["peak_allocated_gib"])
    finally:
        policy.encoder.close()


if __name__=="__main__":
    import torch
    from forks import Snapshot,attention,length,positions,private_session,prompt_span
    import route
    run(*sys.argv[1:])
