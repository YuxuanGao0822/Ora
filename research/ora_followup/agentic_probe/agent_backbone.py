"""Frozen Ora-BF16 backbone with suppress_done, non-privileged <fold> summary and verified session reset."""
from __future__ import annotations

import asyncio
import gc
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import weakref

import numpy as np
import torch
from transformers.cache_utils import LinearAttentionLayer

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2]
RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
REVISION = "88b958391af7f29bcbbd166727d104d45391b713"
GPUS = ("1", "3", "4", "5", "6")
DONE_TOKEN_ID = 252173

sys.path[:0] = [str(SRC), str(SRC / "research/ora_sim")]
from hf_session import HFSession


FOLD_PROMPT = (
    "Stop and inspect the current tabletop camera views carefully. "
    "In 2-3 concise sentences, summarize: (1) what is already placed correctly, "
    "(2) what is still missing or misplaced relative to the task instructions, "
    "and (3) which exact cube should be moved next."
)


class _AgentSession(HFSession):
    """Native HFSession with optional done-token masking (for NoDone and <fold> summary turns)."""

    suppress_done: bool = False

    def _sample(self, logits, ids, rule, *, chat, guard):
        if self.suppress_done:
            # Mask done token in both slot-0 routing and text generation.
            if len(ids) == 0:
                saved = self._route
                self._route = saved[saved != self.protocol.done_token_id]
                try:
                    return super()._sample(logits, ids, rule, chat=True, guard=guard)
                finally:
                    self._route = saved
            return super()._sample(logits, ids, rule, chat=True, guard=guard)
        return super()._sample(logits, ids, rule, chat=chat, guard=guard)

    @torch.inference_mode()
    def _generate(self, prepared, rule, force, chat, guard, prefill, base, evict):
        kind, ids, fired = super()._generate(prepared, rule, force, chat, guard, prefill, base, evict)
        self.kind, self.ids, self.fired = kind, list(ids), bool(fired)
        self.temperature = float(rule[2])
        if self.suppress_done:
            assert kind != "done" and DONE_TOKEN_ID not in self.ids, (kind, self.ids[:10])
        return kind, ids, fired


def _cache_empty(session: HFSession) -> bool:
    layers = session.cache.layers
    linear = [x for x in layers if type(x) is LinearAttentionLayer]
    if len(session._kv) != 8 or len(linear) != 24:
        return False
    if any(int(l.get_seq_length()) != 0 for l in session._kv):
        return False
    for layer in linear:
        if any(layer.is_conv_states_initialized.values()) or any(layer.is_recurrent_states_initialized.values()):
            return False
    return session.turn == session.resident_tokens == session.next_position == 0


def _clean_text(raw: str) -> str:
    txt = re.sub(r"</?think>", " ", raw)
    txt = re.sub(r"<\|[^|]+\|>", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:420]


class AgentBackbone:
    def __init__(self):
        from research.ora_followup.rl_native.adapters import load_model
        from ora.playground.presets import SIM

        gpu = os.environ["CUDA_VISIBLE_DEVICES"]
        assert gpu in GPUS and os.environ["MUJOCO_EGL_DEVICE_ID"] == gpu
        assert Path.cwd() == RT and os.environ["HF_HUB_OFFLINE"] == "1"
        assert torch.cuda.device_count() == 1
        _, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(23 * (1 << 30) / total, 0)
        manifest = json.loads((SRC / "research/ora_baseline/model.json").read_bytes())
        assert manifest["model"] == "Amazon-FAR/Ora-BF16" and manifest["revision"] == REVISION

        self.model, self.policy, self.cfg = load_model(None)
        assert list(SIM) == [0.0, 10, 0.05, 25]
        assert self.policy.protocol.done_token_id == DONE_TOKEN_ID
        assert not self.model.training and all(not p.requires_grad for p in self.model.parameters())

        self.backend = SimpleNamespace(
            engine=self.model,
            policy=self.policy,
            session_cfg=self.cfg,
            processor=None,
            prevent_repeats=True,
            adaptive_action_temperature=True,
            action_temperature_max=1.0,
            force_opening_reasoning=True,
            default_sampling=list(SIM),
            fsq=self,
        )
        self.runner = asyncio.Runner()
        self.session = None
        self.leg = 0

    async def decode(self, ids):
        with torch.inference_mode():
            actions = self.policy.decoder.decode(ids)
        assert actions.shape == (5, 20) and actions.dtype == np.float32 and np.isfinite(actions).all()
        return actions

    def start(self, seed: int, prompt: str, *, suppress_done: bool = False):
        from serving.sglang.serve import SglangSession

        assert self.session is None and isinstance(prompt, str) and prompt
        pol_seed = 10000 + int(seed)
        ctx = SimpleNamespace(prompt=prompt, seed=pol_seed, session_id=f"v1-{seed}-leg{self.leg}", debug_fields=False)
        self.session = s = SglangSession(self.backend, ctx)
        p = self.policy
        s.session = b = _AgentSession(
            self.model,
            self.cfg,
            p.protocol,
            None,
            (p.terminal_id, p.terminal_b_id),
            s.session.session_id,
            pol_seed,
        )
        b.suppress_done = bool(suppress_done)
        self.runner.run(s._open())
        assert _cache_empty(b), "New HF session must start with empty GDN and KV"

    def end(self) -> bool:
        """Close session and verify all 24 GDN + 8 KV cache objects are released."""
        if self.session is None:
            return True
        b = self.session.session
        refs = [weakref.ref(x) for x in (b, b.cache, *b.cache.layers)]
        self.runner.run(self.session.close())
        self.session = None
        del b
        if any(r() is not None for r in refs):
            gc.collect()
        released = all(r() is None for r in refs)
        assert released, "Old session or GDN/KV layers still reachable after close"
        return released

    def reset_with_note(self, seed: int, original_prompt: str, note: str, *, suppress_done: bool = False) -> None:
        self.end()
        self.leg += 1
        combined = original_prompt if not note else f"{original_prompt}\n{note}"
        self.start(seed, combined, suppress_done=suppress_done)

    async def _infer_step(self, images, state):
        from ora.inference.streaming.backend import BackendActionResult, BackendTaskDoneEvent, StreamingObservation
        from ora.robot.protocol import decode_jpeg_rgb

        s = self.session
        b = s.session
        rgb = tuple(decode_jpeg_rgb(x, (450, 600, 3)) if isinstance(x, bytes) else x for x in images)
        q = np.asarray(state, dtype=np.float32)
        start_turn = b.turn
        think_tokens = 0
        while True:
            obs = StreamingObservation(
                observation_seq=b.turn, capture_time_ns=0, deadline_budget_ms=2000.0, images=rgb, state=q
            )
            actions, done = None, False
            async for event in s.infer(obs):
                if isinstance(event, BackendActionResult):
                    actions = event.actions
                elif isinstance(event, BackendTaskDoneEvent):
                    done = True
            if actions is None and not done:
                assert b.kind in ("text", "truncated")
                think_tokens += len(b.ids)
                continue
            meta = dict(
                kind="done" if done else "action",
                turn=b.turn,
                think_turns=b.turn - start_turn - 1,
                think_tokens=think_tokens,
                guard_fired=b.fired,
                resident_tokens=b.resident_tokens,
                next_position=b.next_position,
                leg=self.leg,
            )
            return actions, done, meta

    def step(self, images, state):
        return self.runner.run(self._infer_step(images, state))

    async def _fold_summary(self, seed: int, original_prompt: str, images, state, prior_notes: list[str]) -> str:
        from ora.inference.streaming.backend import StreamingObservation
        from ora.robot.protocol import decode_jpeg_rgb

        # Run visual self-check/fold summary on a clean empty session (no unclosed
        # done-turn prefix and no stale GDN occlusion).
        rgb = tuple(decode_jpeg_rgb(x, (450, 600, 3)) if isinstance(x, bytes) else x for x in images)
        q = np.asarray(state, dtype=np.float32)
        obs = StreamingObservation(observation_seq=0, capture_time_ns=0, deadline_budget_ms=2000.0, images=rgb, state=q)
        prior = ("\nPrior fold notes: " + " | ".join(prior_notes)) if prior_notes else ""
        prompt = f"{original_prompt}{prior}\n{FOLD_PROMPT}"
        prepared = self.policy.prepare_gpu(obs, prompt)

        p = self.policy
        tmp = _AgentSession(
            self.model,
            self.cfg,
            p.protocol,
            None,
            (p.terminal_id, p.terminal_b_id),
            f"fold-{seed}-{self.leg}",
            10000 + int(seed),
        )
        tmp.suppress_done = True
        saved_max = self.cfg.max_text_tokens
        self.cfg.max_text_tokens = min(saved_max, 180)
        try:
            await tmp.open()
            _, ids, _ = await tmp.generate(
                prepared,
                [0.0, 1, 0.05, 25],
                force=p.protocol.think_token_id,
                chat=True,
                guard=None,
                prefill=False,
                base=None,
                evict=False,
            )
        finally:
            self.cfg.max_text_tokens = saved_max
            await tmp.close()
            del tmp
            gc.collect()
        raw = p.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        cleaned = _clean_text(raw)
        return cleaned or "Check all cubes against the task rules and finish any remaining placements."

    def fold_summary(self, seed: int, original_prompt: str, images, state, prior_notes: list[str]) -> str:
        return self.runner.run(self._fold_summary(seed, original_prompt, images, state, prior_notes))

    def close(self) -> None:
        self.end()
        self.runner.close()
        self.policy.encoder.close()
