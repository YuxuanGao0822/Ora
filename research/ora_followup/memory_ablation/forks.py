"""Counterfactual prefill caches. No state is written to the archived runs."""
from __future__ import annotations

import copy
from contextlib import contextmanager

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer


def attention(cache):
    layers = [x for x in cache.layers if type(x) is DynamicLayer]
    assert len(layers)==8
    return layers


def recurrent(cache):
    layers = [x for x in cache.layers if type(x) is LinearAttentionLayer]
    assert len(layers)==24
    return layers


def kv(cache):
    return [t for l in attention(cache) for t in (l.keys,l.values)]


def gdn(cache):
    return [t for l in recurrent(cache) for t in (l.conv_states[0],l.recurrent_states[0])]


def check_bytes(source, saved, objects=None):
    # Compare the raw bytes of every element, including signed zeros. Check storage too.
    assert len(source)==len(saved)
    diff = []
    for i,(a,b) in enumerate(zip(source,saved,strict=True)):
        if objects is not None:
            assert a is objects[i] and a.data_ptr()==objects[i].data_ptr()
        assert a.shape==b.shape and a.dtype==b.dtype and a.data_ptr()!=b.data_ptr()
        diff.append((a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).any())
    if torch.stack(diff).any().item():
        raise RuntimeError("Intervention corrupted a protected cache tensor")


def empty_gdn(cache):
    for l in recurrent(cache):
        assert l.conv_states=={0:None} and l.recurrent_states=={0:None}
        assert not l.is_conv_states_initialized[0] and not l.is_recurrent_states_initialized[0]
        assert not l.has_previous_state[0] and l.conv_kernel_size[0] is None
        assert l.device is None and l.dtype is None and not l.record_past


def length(cache,n):
    assert all(l.get_seq_length()==n for l in attention(cache))
    if not n:
        assert all(x is None for x in kv(cache))


def private_session(session, resident, pos):
    # Isolate all GDN storage and all attention tensors before the native crop.
    branch = copy.copy(session)
    branch.cache = copy.deepcopy(session.cache)
    branch._kv = attention(branch.cache)
    branch.turn = session.turn+1
    branch.resident_tokens = resident
    branch.next_position = pos
    branch._monotone = []
    length(branch.cache,resident)
    assert all(a.data_ptr()!=b.data_ptr() for a,b in zip(gdn(session.cache),gdn(branch.cache),strict=True))
    return branch


def prompt_span(policy, opening, turn):
    ids = turn.input_ids.flatten().tolist()
    tok = lambda s: policy.tokenizer.encode(s,add_special_tokens=False)
    head = tok("<|im_start|>user\n")
    tail = tok("<|im_end|>\n<|im_start|>assistant\n")
    # The robot renders one user message. There is no separate system message.
    assert ids[:len(head)]==head and ids[-len(tail):]==tail
    prompt = tok(opening["effective_prompt"].rstrip())
    end = len(ids)-len(tail)
    start = end-len(prompt)
    assert start>max(i for i,v in enumerate(ids) if v==policy.image_token_id)
    assert len(prompt)==opening["user_tokens"] and ids[start:end]==prompt
    return start,end


def positions(turn, offset):
    """Check the text cursor and the union of the three visual axes, not raster lexicography."""
    p = turn.position_ids.reshape(3,-1)
    assert p.device.type=="cpu" and int(p.min())==0 and offset>=0
    assert (p[:,0]==0).all() and (p[:,-1]==p.max()).all()
    # Each vision patch repeats t and raster x resets every row; literal strict
    # per-token monotonicity on all 3 axes would destroy native M-RoPE.
    width = int(p.max())+1
    assert torch.equal(torch.unique(p),torch.arange(width,dtype=p.dtype))
    return offset,offset+width


class Snapshot:
    """Branch from a single, pre-observation trajectory state.

    For A5 borrow the *same* GDN tensors, not just values at new addresses.
    Restore them in-place even on failure. KV appends allocate new storage.
    The factual continuation is computed last and never sees a changed state.
    """
    def __init__(self,model,session,span):
        self.config = model.config.get_text_config(decoder=True)
        self.cache = session.cache
        self.span = span
        self.pos = session.next_position
        self.res = session.resident_tokens
        length(self.cache,self.res)
        self.gs = gdn(self.cache)
        self.keys = kv(self.cache)
        assert len(self.gs)==48 and len(self.keys)==16
        self.saved_g = [x.clone() for x in self.gs]
        self.saved_k = [x.clone() for x in self.keys]
        self.checks = {}

    @contextmanager
    def intervene(self,arm,slide=None):
        branch = DynamicCache(config=self.config)
        offset = 0 if arm=="A2" else self.pos
        n = 0
        if arm=="A4":
            for i,k in enumerate(self.cache.layers):
                if type(k) is DynamicLayer:
                    branch.layers[i] = copy.copy(k)
            n = self.res
            check_bytes(kv(branch),self.saved_k,self.keys)
            self.checks.update(A4_identical_KV_tensors=16,A4_fresh_GDN_layers=24)
        elif arm=="A5p":
            lo,hi = self.span
            n = hi-lo
            for i,k in enumerate(self.cache.layers):
                if type(k) is DynamicLayer:
                    layer = branch.layers[i] = copy.copy(k)
                    layer.keys = k.keys[...,lo:hi,:].clone()
                    layer.values = k.values[...,lo:hi,:].clone()
            check_bytes(kv(branch),[t[...,lo:hi,:] for t in self.saved_k])
        elif arm=="A6":
            assert slide and slide.next_position>self.pos and slide.resident_tokens>self.res
            n = slide.resident_tokens
            offset = slide.next_position
            for i,k in enumerate(slide.cache.layers):
                if type(k) is DynamicLayer:
                    branch.layers[i] = copy.copy(k)
        else:
            assert arm in ("A2","A3","A5")
        borrow = arm in ("A5","A5p","A6")
        if borrow:
            for i,k in enumerate(self.cache.layers):
                if type(k) is LinearAttentionLayer:
                    branch.layers[i] = k
            check_bytes(gdn(branch),self.saved_g,self.gs)
            if arm=="A5":
                self.checks.update(A5_empty_attention_layers=8,A5_identical_GDN_tensors=48)
        else:
            empty_gdn(branch)
        length(branch,n)
        try:
            yield branch,offset,n
        finally:
            if borrow:
                for x,y in zip(self.gs,self.saved_g,strict=True):
                    x.copy_(y)
                check_bytes(gdn(self.cache),self.saved_g,self.gs)
            length(self.cache,self.res)

    def verify(self):
        check_bytes(kv(self.cache),self.saved_k,self.keys)
        check_bytes(gdn(self.cache),self.saved_g,self.gs)
        assert len(self.checks)==4
