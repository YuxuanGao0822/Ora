"""Optional truncated BPTT for the Phase 1N whole-turn replay shape.

Call after the GPU lock and environment checks, with the wrapped model in
eval mode, gradients enabled and the adapters active. No optimizer or launch
path lives here. A caller can accumulate gradients over several windows:

    for w in train_windows(model, policy, cfg, episode_dir, loss_fn,
                           window_turns=2, checkpoint=True):
        w.loss.backward()

loss_fn(turn, aligned_hidden, kernel) runs once per turn, outside checkpoint
recomputation. Return a scalar or a dict of scalar contributions keyed by
think/action/done. Window losses are sums. Supply any token, trajectory or
group normalization in the callback. Treat its inputs as read-only. Finish
backward before advancing and keep the same parameters for the entire replay.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class Window:
    first_turn: int
    last_turn: int
    resident_tokens: int
    next_position: int
    token_counts: dict[str, int]
    loss: Tensor
    channels: dict[str, Tensor]


def _branch(value, detach):
    """Own all mutable metadata. Shared tensor storage is read-only."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach() if detach else value
    if isinstance(value, dict):
        return {k: _branch(v, detach) for k, v in value.items()}
    if isinstance(value, list):
        return [_branch(v, detach) for v in value]
    return value


def _fork(source, *, detach=False):
    """Snapshot the HFSession cursor and its 5.19 dynamic, non-offloaded cache.

    DynamicLayer.update concatenates KV, and crop replaces the layer's tensor
    references. No KV writes target the source. Each GDN layer has its own
    state and initialization dictionaries. Its native copy_ destinations
    are redirected by _private_writes before every subsequent update.
    """
    from transformers.cache_utils import DynamicLayer, LinearAttentionLayer
    target = copy(source)
    target.tokens = source.tokens.copy()
    target.cache = copy(source.cache)
    target.cache.layers = []
    target._kv = []
    assert not getattr(source.cache, "offloading", False)
    for layer in source.cache.layers:
        assert type(layer) in (DynamicLayer, LinearAttentionLayer)
        branch = copy(layer)
        for k, v in vars(layer).items():
            setattr(branch, k, _branch(v, detach))
        target.cache.layers.append(branch)
        if type(branch) is DynamicLayer:
            target._kv.append(branch)
    assert len(target._kv) == 8 and len(target.cache.layers) == 32
    return target


def _conv(self, conv_states, state_idx=0, conv_kernel_size=None, **kwargs):
    # The stock implementation reads the preceding convolution tail, appends
    # this turn's QKV and writes back a new tail. The clone carries gradients
    # from the previous turn without overwriting the snapshot on recompute.
    if self.is_conv_states_initialized[state_idx]:
        self.conv_states[state_idx] = self.conv_states[state_idx].clone()
    return type(self).update_conv_state(self, conv_states, state_idx=state_idx,
                                        conv_kernel_size=conv_kernel_size, **kwargs)


def _recurrent(self, recurrent_states, state_idx=0, **kwargs):
    import torch
    # FLA already read the old tensor as initial_state and may need it again
    # in backward. Its output replaces the entire recurrent state. Let native
    # copy_ preserve the original cache dtype, writing to fresh storage only.
    if self.is_recurrent_states_initialized[state_idx]:
        self.recurrent_states[state_idx] = torch.empty_like(self.recurrent_states[state_idx])
    return type(self).update_recurrent_state(self, recurrent_states, state_idx=state_idx, **kwargs)


@contextmanager
def _private_writes(cursor):
    from transformers.cache_utils import LinearAttentionLayer
    patched = []
    try:
        for layer in cursor.cache.layers:
            if type(layer) is LinearAttentionLayer:
                assert not {"update_conv_state", "update_recurrent_state"}.intersection(vars(layer))
                layer.update_conv_state = MethodType(_conv, layer)
                layer.update_recurrent_state = MethodType(_recurrent, layer)
                patched.append(layer)
        assert len(patched) == 24
        yield
    finally:
        # Non-reentrant checkpoint may terminate the recomputation early.
        for layer in patched:
            del layer.update_conv_state, layer.update_recurrent_state


def _step(model, source, turn, next_position, checkpoint):
    """Each call, including backward recomputation, gets a fresh private cursor."""
    import torch
    from replay import forward_turn

    def run(_device_anchor):
        branch = _fork(source)
        with _private_writes(branch):
            hidden = forward_turn(model, branch, turn, next_position, tokenwise=False)
        # Return the new cursor as an ordinary Python object. Non-reentrant
        # checkpoint records the graph, including differentiable cache tensors.
        # Clone the small tail to avoid keeping observation-length storage.
        return hidden.clone(), branch

    if not checkpoint:
        return run(None)
    from torch.utils.checkpoint import checkpoint as recompute
    # The archive is on CPU. Provide a CUDA input for device/RNG inference.
    marker = torch.empty(0, device=source.device)
    return recompute(run, marker, use_reentrant=False, preserve_rng_state=True)


def _window(model, policy, kernel, source, turns, loss_fn, checkpoint):
    import torch
    from replay import CHANNELS, validate_turn
    cursor = source
    terms, counts = {}, Counter()
    by_channel = None
    for turn in turns:
        position = validate_turn(turn, cursor, policy, kernel)
        hidden, cursor = _step(model, cursor, turn, position, checkpoint)
        counts.update(r["channel"] for r in turn["steps"] if r["mask"])
        result = loss_fn(turn, hidden, kernel)
        if by_channel is None:
            by_channel = isinstance(result, dict)
        if by_channel != isinstance(result, dict):
            raise TypeError("Use the same loss return type for every turn")
        if by_channel and (not result or not set(result).issubset(CHANNELS)):
            raise ValueError("Expected one or more of think, action, done")
        for key, term in (result if by_channel else {"total": result}).items():
            if not isinstance(term, torch.Tensor) or term.ndim != 0 or not term.is_floating_point():
                raise TypeError("Each contribution must be a floating scalar tensor")
            terms[key] = terms[key] + term if key in terms else term
    loss = sum(terms.values())
    if not loss.requires_grad:
        raise RuntimeError("Window loss has no gradient path")
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite loss at turn {cursor.turn}")
    receipt = Window(source.turn + 1, cursor.turn, cursor.resident_tokens, cursor.next_position,
                     {c: counts[c] for c in CHANNELS}, loss, terms if by_channel else {})
    # Detach only at a window boundary. Never rewind recurrent state at an
    # action turn, and never carry a graph into the next independent window.
    return receipt, _fork(cursor, detach=True)


def train_windows(model, policy, cfg, episode_dir, loss_fn, *, window_turns=2, checkpoint=True):
    """Yield graph-bearing window losses. Does not call backward or update weights."""
    import torch
    from distribution import Kernel
    from hf_session import HFSession
    from replay import episode_info, load_turn
    if type(window_turns) is not int or window_turns < 1:
        raise ValueError("window_turns must be a positive integer")
    if model.training or not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise RuntimeError("Use eval mode with autograd enabled")
    episode = Path(episode_dir)
    summary, files, shas, _ = episode_info(episode)
    kernel = Kernel(policy.protocol, policy.terminal_b_id, policy.newline_token_id, policy.terminal_id)
    template = HFSession(model, cfg, policy.protocol, None, (policy.terminal_id, policy.terminal_b_id),
                         "windowed-replay", summary["policy_seed"])
    asyncio.run(template.open())
    try:
        cursor = _fork(template)
        for i in range(0, len(files), window_turns):
            turns = [load_turn(episode / name, shas[name]) for name in files[i:i+window_turns]]
            assert all(t["seed"] == summary["seed"] and t["policy_seed"] == template.seed for t in turns)
            receipt, cursor = _window(model, policy, kernel, cursor, turns, loss_fn, checkpoint)
            yield receipt
            del receipt, turns
        assert cursor.turn == summary["turns"]
    finally:
        asyncio.run(template.close())
