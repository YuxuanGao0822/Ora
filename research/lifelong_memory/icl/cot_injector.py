"""Inject once, without closing the assistant's opening reasoning turn."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ora.inference.streaming.backend import StreamingChat, StreamingObservation
from ora.playground.presets import PRESETS, SIM
from ora.rl.rollout.sglang_session import Qwen35SglangSessionCfg
from ora.robot.protocol import decode_jpeg_rgb
from research.ora_sim.hf_session import HFSession
from serving.sglang.serve import EMBODIMENT, Policy, SglangSession
from ..policy import FreshOra

PRESET = PRESETS["abc-sim"]
SHAPES = tuple((*map(int, s.split("x")), 3) for s in PRESET["camera_shapes"])


def extend_opening(prepared, think_id, prefix_ids):
    """Use native M-RoPE positions for <think> and the literal experience text.

    HFSession consumes one forced first token before sampling text. Leave the
    final prefix token for that operation, so the next token is freely sampled
    in this same turn, with no new observation, role boundary or closing tag.
    """
    if not prefix_ids:
        raise ValueError("extend_opening requires a nonempty prefix; use the native route for P0")
    suffix = [think_id, *prefix_ids[:-1]]
    start = int(prepared.position_ids.max()) + 1
    tail = torch.arange(start, start + len(suffix)).expand(3, -1)
    return replace(prepared,
                   input_ids=torch.cat([prepared.input_ids.reshape(-1), torch.tensor(suffix)]),
                   position_ids=torch.cat([prepared.position_ids.reshape(3, -1), tail], 1))


class OpeningSession(HFSession):
    def _forward(self, ids, positions, **media):
        if self.turn or ids.numel() == 1:
            return super()._forward(ids, positions, **media)
        torch.cuda.synchronize()
        start = perf_counter()
        output = super()._forward(ids, positions, **media)
        torch.cuda.synchronize()
        self.prefill_ms = (perf_counter() - start) * 1000
        return output

    async def generate(self, prepared, sampling_rule, **kwargs):
        inject = self.turn == 0 and self.prefix_ids
        if inject:
            prepared = extend_opening(prepared, self.protocol.think_token_id, self.prefix_ids)
            kwargs["force"] = self.prefix_ids[-1]
        kind, ids, fired = await super().generate(prepared, sampling_rule, **kwargs)
        if inject:
            # Show the native route and only new text in the transcript.
            # The forced content is logged separately, never attributed to the model.
            ids = [self.protocol.think_token_id, *ids[1:]]
        self.trace.append(dict(kind=kind, ids=ids, fired=fired,
                               prepared_input_tokens=int(prepared.input_ids.numel()),
                               forced_token=kwargs.get("force"), chat=kwargs.get("chat", False),
                               prefill=kwargs.get("prefill", False)))
        return kind, ids, fired


class Backend:
    force_opening_reasoning = prevent_repeats = True
    action_temperature_max = 1.
    processor = None
    station_id = "pg8893"

    def __init__(self, checkpoint):
        from transformers import Qwen3_5ForConditionalGeneration

        torch.manual_seed(42)
        serving = PRESET["serving"]
        self.policy = p = Policy(checkpoint, max_input_tokens=serving["context"])
        self.session_cfg = Qwen35SglangSessionCfg(
            protocol=p.protocol, temperature=1., max_context_tokens=serving["context"],
            max_text_tokens=serving["max_text_tokens"], newline_token_id=p.newline_token_id,
            image_token_id=p.image_token_id, hidden_size=p.hidden_size, capture_visual_features=False)
        self.engine = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(checkpoint), local_files_only=True, token=False, trust_remote_code=False,
            use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa",
            use_kernels=False).requires_grad_(False).eval().to("cuda:0")
        self.fsq = self

    async def open_session(self, context):
        stream = SglangSession(self, context)
        p = self.policy
        stream.session = hf = OpeningSession(self.engine, self.session_cfg, p.protocol, None,
                                            (p.terminal_id, p.terminal_b_id), stream.session.session_id,
                                            context.seed)
        hf.prefix_ids, hf.trace, hf.prefill_ms = [], [], 0.
        return stream

    async def decode(self, ids):
        with torch.inference_mode():
            return self.policy.decoder.decode(ids)


class FrozenOra(FreshOra):
    """One frozen resident. FreshOra.start/close_episode verify all recurrent and KV state."""

    def __init__(self, checkpoint):
        self.stream = None
        self.native = SimpleNamespace(SHAPES=SHAPES, SIM=SIM, EMBODIMENT=EMBODIMENT, torch=torch,
                                      np=np, GIB=1 << 30, StreamingObservation=StreamingObservation)
        self.backend = Backend(checkpoint)

    async def open_motor(self, prompt, prefix, slot):
        initial = await self.start(prefix + prompt if slot == "user" else prompt, 0)
        if prefix and slot == "think":
            tok = self.backend.policy.tokenizer
            ids = tok.encode(prefix, add_special_tokens=False)
            if len(ids) > 260 or set(ids).intersection(tok.all_special_ids):
                raise ValueError("Experience prefill must be bounded plain text")
            self.stream.session.prefix_ids = ids
        return initial

    async def relay(self, text, frame):
        """Preserve Suite.trial prompt changes, including multi-drawer search."""
        images = tuple(decode_jpeg_rgb(im, shape) for im, shape in zip(frame["images"], SHAPES, strict=True))
        obs = StreamingObservation(self.stream.turns, 0, 2000., images, np.array(frame["state"], np.float32))
        async for _ in self.stream.infer_chat(StreamingChat(text, obs)):
            pass
