"""Frozen Ora in a single resident, card-locked rollout worker.

Only prefill is instrumented. The native session owns routing, token sampling,
GDN state, action-KV eviction and its position cursor. No executed residual,
expert value or simulator label is ever supplied to this session.
"""
from __future__ import annotations

import asyncio
import json
import os
from contextlib import ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2]
RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
REVISION = "88b958391af7f29bcbbd166727d104d45391b713"
sys.path[:0] = [str(SRC), str(SRC/"research/ora_sim")]
from hf_session import HFSession
from research.ora_followup.probe3d.ora_features import VIEWS, grid_layout, pool


class _ObservedSession(HFSession):
    """One-turn capture. HFSession._generate runs in the inference thread."""

    @torch.inference_mode()
    def _generate(self, prepared, rule, force, chat, guard, prefill, base, evict):
        assert not (chat or prefill or evict) and base is None
        self.grid = self.h = self.first_logits = None
        self.n_input = prepared.input_ids.numel()
        self.seen_prefill = False
        if self.hooks:
            # Same M-RoPE row/column and camera-order checks as followup-07.
            ix, layout = grid_layout(prepared, self.policy)
            assert layout == [(14, 19)] * 3
            self.ix, self.layout = ix.to(self.device), layout
        before = self.resident_tokens, self.next_position
        kind, ids, fired = super()._generate(prepared, rule, force, chat, guard, prefill, base, evict)
        assert self.seen_prefill and (not self.audit or self.first_logits is not None)
        if kind == "action":
            assert len(ids) == 5 and before == (self.resident_tokens, self.next_position)
            if self.hooks:
                assert self.grid.shape == (48, 4096) and self.h.shape == (4096,)
                assert self.grid.dtype == self.h.dtype == torch.bfloat16
                if not (torch.isfinite(self.grid).all() & torch.isfinite(self.h).all()).item():
                    raise FloatingPointError("Non-finite frozen observation features")
        self.kind, self.ids, self.fired = kind, ids, fired
        self.temperature = float(rule[2])
        return kind, ids, fired

    def _tap(self, layer):
        def collect(module, args, out):
            y = out[0] if isinstance(out, tuple) else out
            assert y.shape == (1, self.n_input, 4096) and not y.requires_grad
            if layer == 16:
                assert self.grid is None
                # FP32 adaptive pooling, then BF16 storage in camera/y/x order.
                visual = y[0].index_select(0, self.ix)
                self.grid = pool(visual, self.layout).reshape(48, 4096).to(torch.bfloat16)
            else:
                assert layer == 28 and self.h is None
                # Independent storage, so one row does not pin the whole prompt.
                self.h = y[0, -1].to(dtype=torch.bfloat16, copy=True)
        return collect

    def _forward(self, ids, positions, **media):
        if self.seen_prefill:
            assert ids.numel() == 1 and not media
            return super()._forward(ids, positions)
        assert ids.numel() == self.n_input and media.get("pixel_values") is not None
        self.seen_prefill = True
        with ExitStack() as scope:
            if self.hooks:
                layers = self.engine.model.language_model.layers
                for i in (16, 28):
                    handle = layers[i-1].register_forward_hook(self._tap(i))
                    scope.callback(handle.remove)
            logits = super()._forward(ids, positions, **media)
        if self.audit:
            # Inspect all raw logits before masking, sampling or repeat guard.
            self.first_logits = logits.clone()
        return logits


class Backbone:
    def __init__(self):
        from research.ora_followup.rl_native.adapters import load_model

        gpu = os.environ["CUDA_VISIBLE_DEVICES"]
        assert gpu in ("3", "4", "5", "6") and os.environ["MUJOCO_EGL_DEVICE_ID"] == gpu
        assert Path.cwd() == RT and os.environ["HF_HUB_OFFLINE"] == "1"
        assert torch.cuda.device_count() == 1
        _, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(23 * (1 << 30) / total, 0)
        manifest = json.loads((SRC/"research/ora_baseline/model.json").read_bytes())
        assert manifest["model"] == "Amazon-FAR/Ora-BF16" and manifest["revision"] == REVISION
        # Reads and hashes the pinned local files, loads BF16 SDPA without PEFT.
        self.model, self.policy, self.cfg = load_model(None)
        from ora.playground.presets import SIM
        from serving.sglang.serve import CAMERAS

        assert tuple(CAMERAS) == VIEWS and list(SIM) == [0., 10, .05, 25]
        assert self.policy.model_cfg.emitted_action_horizon == 5
        assert len(self.policy.protocol.action_schedule) == 5 and self.policy.hidden_size == 4096
        assert not self.model.training and all(not p.requires_grad for p in self.model.parameters())
        assert len(self.model.model.language_model.layers) == 32
        self.backend = SimpleNamespace(
            engine=self.model, policy=self.policy, session_cfg=self.cfg, processor=None,
            prevent_repeats=True, adaptive_action_temperature=True, action_temperature_max=1.,
            force_opening_reasoning=True, default_sampling=list(SIM), fsq=self)
        self.runner = asyncio.Runner()
        self.session = self.first_logits = None

    def start(self, seed: int, prompt: str):
        from serving.sglang.serve import SglangSession

        assert self.session is None and isinstance(prompt, str) and prompt
        # In ABC Crank only the physical scene uses the scenario seed. The
        # original policy uses the protocol default (None -> 0) in every arm.
        ctx = SimpleNamespace(prompt=prompt, seed=None, session_id=f"tray-{seed}", debug_fields=False)
        self.session = s = SglangSession(self.backend, ctx)
        p = self.policy
        s.session = b = _ObservedSession(self.model, self.cfg, p.protocol, None,
                                         (p.terminal_id, p.terminal_b_id), s.session.session_id, 0)
        b.policy = p
        self.runner.run(s._open())
        assert b.turn == b.resident_tokens == b.next_position == 0
        assert len(b._kv) == 8 and len(b.cache.layers) == 32
        self.first_logits = None

    async def decode(self, ids):
        with torch.inference_mode():
            actions = self.policy.decoder.decode(ids)
        assert actions.shape == (5, 20) and actions.dtype == np.float32 and np.isfinite(actions).all()
        return actions

    async def _infer(self, images, state, hooks, audit):
        from ora.inference.streaming.backend import BackendActionResult, BackendTaskDoneEvent, StreamingObservation
        from ora.robot.protocol import decode_jpeg_rgb

        s = self.session
        b = s.session
        b.hooks, b.audit = hooks, audit
        rgb = tuple(decode_jpeg_rgb(x, (450, 600, 3)) if isinstance(x, bytes) else x for x in images)
        q = np.asarray(state, dtype=np.float32)
        assert q.shape == (20,) and np.isfinite(q).all()
        assert len(rgb) == 3 and all(x.shape == (450, 600, 3) for x in rgb)
        start = b.turn
        think_tokens = 0
        while True:
            obs = StreamingObservation(observation_seq=b.turn, capture_time_ns=0, deadline_budget_ms=2000.,
                                       images=rgb, state=q)
            actions, done = None, False
            async for event in s.infer(obs):
                if isinstance(event, BackendActionResult):
                    actions = event.actions
                    assert list(event.token_ids) == b.ids
                elif isinstance(event, BackendTaskDoneEvent):
                    done = True
            assert b.turn == s.turns
            if actions is None and not done:
                assert b.kind in ("text", "truncated")
                think_tokens += len(b.ids)
                continue  # Native reasoning consumed no physical action block.
            assert b.kind == ("done" if done else "action")
            assert done or s.prev_action == b.ids
            self.first_logits = None if done else b.first_logits
            meta = dict(fsq=[] if done else b.ids, kind=b.kind, turn=b.turn, think_turns=b.turn-start-1,
                        think_tokens=think_tokens, guard_fired=b.fired, resident_tokens=b.resident_tokens,
                        next_position=b.next_position, temperature=b.temperature,
                        effective_seed=b.seed, opening_reasoning=start == 0)
            return actions, None if done else b.grid, None if done else b.h, meta

    def step(self, images, state, hooks=True, audit=False):
        self.first_logits = None
        return self.runner.run(self._infer(images, state, hooks, audit))

    def end(self):
        if self.session is not None:
            self.runner.run(self.session.close())
            self.session = None
            self.first_logits = None

    def close(self):
        self.end()
        self.runner.close()
        self.policy.encoder.close()
